use pokka_core::mimi::MimiEncoder;
use pokka_core::{
    default_chunk_max_steps, filter_silence_stop, pause_samples, short_chunk_silence_samples,
    vad_pack_voice, GenParams, PokkaFrontend, PokkaModel, SilenceStopMonitor, StreamSilenceTrimmer,
};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs;
use std::path::{Path, PathBuf};

pub type PokkaAudioCallback =
    Option<extern "C" fn(pcm: *const f32, n_samples: usize, user_data: *mut c_void) -> bool>;

pub struct PokkaHandle {
    model_dir: PathBuf,
    model: PokkaModel,
    frontend: PokkaFrontend,
    last_error: CString,
    has_mimi: bool,
}

static VERSION_CSTR: &[u8] = b"1.2.0\0";

fn cstr_to_str<'a>(ptr: *const c_char) -> &'a str {
    if ptr.is_null() {
        return "";
    }
    unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("")
}

fn write_err_out(err_out: *mut *mut c_char, msg: &str) {
    if !err_out.is_null() {
        let safe = msg.replace('\0', " ");
        if let Ok(cs) = CString::new(safe) {
            unsafe {
                *err_out = cs.into_raw();
            }
        }
    }
}

fn set_last_error(handle: &mut PokkaHandle, msg: &str) {
    let safe = msg.replace('\0', " ");
    handle.last_error = CString::new(safe).unwrap_or_else(|_| CString::new("error").unwrap());
}

fn to_raw_cstring(s: String) -> *mut c_char {
    let safe = s.replace('\0', "");
    CString::new(safe)
        .map(|c| c.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

/// Encodes a pre-resolved Japanese accented katakana reading string (from Google Mecari or
/// chibi-yomi, using `'`/`↓` for pitch accent downstep and `/`/`_` for phrase boundaries)
/// into Pokka v5 `<|lang:ja|>` + `<ja:...>` token IDs, preserving punctuation and ASCII via BPE.
fn encode_japanese_reading(frontend: &PokkaFrontend, reading: &str) -> Vec<u32> {
    let tok = &frontend.tokenizer;
    let mut ids = Vec::with_capacity(reading.chars().count() + 4);
    if let Some(lid) = tok.token_to_id("<|lang:ja|>") {
        ids.push(lid);
    }

    let mut lit_buf = String::new();
    let flush_lit = |buf: &mut String, out: &mut Vec<u32>| {
        if !buf.is_empty() {
            out.extend(tok.encode_literal(buf));
            buf.clear();
        }
    };

    for ch in reading.chars() {
        match ch {
            '\'' | '↓' => {
                flush_lit(&mut lit_buf, &mut ids);
                if let Some(id) = tok.token_to_id("<ja:↓>") {
                    ids.push(id);
                }
            }
            '/' | '_' => {
                flush_lit(&mut lit_buf, &mut ids);
                if let Some(id) = tok.token_to_id("<ja:/>") {
                    ids.push(id);
                }
            }
            // Hiragana -> Katakana -> <ja:カタカナ>
            '\u{3041}'..='\u{3096}' => {
                flush_lit(&mut lit_buf, &mut ids);
                let kata = char::from_u32(ch as u32 + 0x60).unwrap_or(ch);
                if let Some(id) = tok.token_to_id(&format!("<ja:{kata}>")) {
                    ids.push(id);
                } else {
                    ids.extend(tok.encode_literal(&kata.to_string()));
                }
            }
            // Katakana & prolonged sound mark -> <ja:カタカナ>
            '\u{30A1}'..='\u{30FA}' | '\u{30FC}'..='\u{30FE}' => {
                flush_lit(&mut lit_buf, &mut ids);
                if let Some(id) = tok.token_to_id(&format!("<ja:{ch}>")) {
                    ids.push(id);
                } else {
                    ids.extend(tok.encode_literal(&ch.to_string()));
                }
            }
            other => {
                lit_buf.push(other);
            }
        }
    }
    flush_lit(&mut lit_buf, &mut ids);
    ids
}

/// Minimal RIFF WAV reader supporting PCM16, PCM24, PCM32, and IEEE Float32, mono or multi-channel.
fn load_wav_mono_24k(path: &Path) -> Result<Vec<f32>, String> {
    let data = fs::read(path).map_err(|e| format!("Failed to read WAV '{}': {e}", path.display()))?;
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("Unsupported or corrupted WAV header".into());
    }

    let mut pos = 12usize;
    let mut audio_fmt = 1u16;
    let mut channels = 1u16;
    let mut sample_rate = 24_000u32;
    let mut bits_per_sample = 16u16;
    let mut pcm_bytes: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let chunk_len = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let end = (pos + chunk_len).min(data.len());
        let payload = &data[pos..end];
        if id == b"fmt " && payload.len() >= 16 {
            audio_fmt = u16::from_le_bytes(payload[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(payload[2..4].try_into().unwrap()).max(1);
            sample_rate = u32::from_le_bytes(payload[4..8].try_into().unwrap()).max(8000);
            bits_per_sample = u16::from_le_bytes(payload[14..16].try_into().unwrap());
        } else if id == b"data" {
            pcm_bytes = Some(payload);
            break;
        }
        pos = end + (chunk_len & 1);
    }

    let bytes = pcm_bytes.ok_or_else(|| "WAV file missing data chunk".to_string())?;
    let bytes_per_sample = (bits_per_sample as usize / 8).max(1);
    let frame_stride = bytes_per_sample * channels as usize;
    if frame_stride == 0 || bytes.len() < frame_stride {
        return Err("WAV data chunk is empty".into());
    }

    let n_frames = bytes.len() / frame_stride;
    let mut mono = Vec::with_capacity(n_frames);
    let ch_count = channels as usize;

    for f in 0..n_frames {
        let mut sum = 0.0f32;
        for c in 0..ch_count {
            let off = f * frame_stride + c * bytes_per_sample;
            let sample = match (audio_fmt, bits_per_sample) {
                (1, 16) => i16::from_le_bytes([bytes[off], bytes[off + 1]]) as f32 / 32768.0,
                (1, 24) => {
                    let b0 = bytes[off] as i32;
                    let b1 = (bytes[off + 1] as i32) << 8;
                    let b2 = ((bytes[off + 2] as i8) as i32) << 16;
                    (b0 | b1 | b2) as f32 / 8_388_608.0
                }
                (1, 32) => i32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]) as f32
                    / 2_147_483_648.0,
                (3, 32) => f32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]),
                _ => {
                    return Err(format!(
                        "Unsupported WAV format={audio_fmt}, bits={bits_per_sample}"
                    ))
                }
            };
            sum += sample;
        }
        mono.push((sum / ch_count as f32).clamp(-1.0, 1.0));
    }

    // Linear resample to 24 kHz if needed
    let resampled = if sample_rate == 24_000 {
        mono
    } else {
        let dst_len = ((mono.len() as u64 * 24_000) / sample_rate as u64).max(1) as usize;
        let ratio = sample_rate as f64 / 24_000.0;
        let mut out = Vec::with_capacity(dst_len);
        let last = mono.len() - 1;
        for i in 0..dst_len {
            let src_pos = i as f64 * ratio;
            let idx = (src_pos as usize).min(last);
            let frac = (src_pos - idx as f64) as f32;
            let s0 = mono[idx];
            let s1 = mono[(idx + 1).min(last)];
            out.push(s0 + (s1 - s0) * frac);
        }
        out
    };

    // Pack up to 10 seconds (240,000 samples @ 24 kHz) of active speech via Pokka 1.1+ VAD
    let max_samples = 24_000 * 10;
    Ok(vad_pack_voice(&resampled, max_samples))
}

/// Writes a valid safetensors file containing a single F32 `[frames, 32]` tensor named `voice_latents`.
fn write_voice_safetensors(path: &Path, latents: &[f32]) -> Result<Vec<u8>, String> {
    if latents.is_empty() || latents.len() % 32 != 0 {
        return Err(format!("Unexpected Mimi latent length: {}", latents.len()));
    }
    let frames = latents.len() / 32;
    let byte_len = latents.len() * 4;
    let header_json = format!(
        r#"{{"voice_latents":{{"dtype":"F32","shape":[{},32],"data_offsets":[0,{}]}}}}"#,
        frames, byte_len
    );
    let header_bytes = header_json.as_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + byte_len);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    for &v in latents {
        out.extend_from_slice(&v.to_le_bytes());
    }
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(path, &out)
        .map_err(|e| format!("Failed to write voice safetensors '{}': {e}", path.display()))?;
    Ok(out)
}

#[no_mangle]
pub extern "C" fn pokka_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn pokka_new(
    model_dir: *const c_char,
    cpu_threads: c_int,
    err_out: *mut *mut c_char,
) -> *mut PokkaHandle {
    let dir_str = cstr_to_str(model_dir);
    if dir_str.is_empty() {
        write_err_out(err_out, "model_dir is empty");
        return std::ptr::null_mut();
    }
    if cpu_threads > 0 {
        std::env::set_var("RAYON_NUM_THREADS", cpu_threads.clamp(1, 16).to_string());
    }

    let dir = PathBuf::from(dir_str);
    let model = match PokkaModel::from_dir(&dir, true) {
        Ok(m) => m,
        Err(e) => {
            write_err_out(err_out, &format!("PokkaModel::from_dir failed: {e}"));
            return std::ptr::null_mut();
        }
    };
    let frontend = match PokkaFrontend::from_bundle_dir(&dir) {
        Ok(f) => f,
        Err(e) => {
            write_err_out(err_out, &format!("PokkaFrontend::from_bundle_dir failed: {e}"));
            return std::ptr::null_mut();
        }
    };

    // Detect Mimi encoder availability from config.json (pokka-mini-q8 / pokka-q8 have it; pokka-mini-web does not)
    let has_mimi = fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map(|v| {
            let web_bundle = v.get("web_bundle").and_then(|b| b.as_bool()).unwrap_or(false);
            let explicit_has = v.get("has_mimi").and_then(|b| b.as_bool());
            explicit_has.unwrap_or(!web_bundle)
        })
        .unwrap_or(true);

    let handle = Box::new(PokkaHandle {
        model_dir: dir,
        model,
        frontend,
        last_error: CString::new("").unwrap(),
        has_mimi,
    });
    Box::into_raw(handle)
}

#[no_mangle]
pub extern "C" fn pokka_free(handle: *mut PokkaHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[no_mangle]
pub extern "C" fn pokka_free_string(str_ptr: *mut c_char) {
    if !str_ptr.is_null() {
        unsafe {
            drop(CString::from_raw(str_ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pokka_last_error(handle: *const PokkaHandle) -> *const c_char {
    if handle.is_null() {
        return b"null handle\0".as_ptr() as *const c_char;
    }
    unsafe { (*handle).last_error.as_ptr() }
}

#[no_mangle]
pub extern "C" fn pokka_sample_rate(handle: *const PokkaHandle) -> c_int {
    if handle.is_null() {
        return 24_000;
    }
    let h = unsafe { &*handle };
    h.model.config.defaults.sample_rate.max(8_000) as c_int
}

#[no_mangle]
pub extern "C" fn pokka_model_version(handle: *const PokkaHandle) -> *mut c_char {
    if handle.is_null() {
        return to_raw_cstring(String::new());
    }
    let h = unsafe { &*handle };
    let v = h
        .model
        .config
        .version
        .clone()
        .unwrap_or_else(|| "pokka-1.0".to_string());
    to_raw_cstring(v)
}

#[no_mangle]
pub extern "C" fn pokka_has_mimi_encoder(handle: *const PokkaHandle) -> bool {
    if handle.is_null() {
        return false;
    }
    unsafe { (*handle).has_mimi }
}

#[no_mangle]
pub extern "C" fn pokka_voices_json(handle: *const PokkaHandle) -> *mut c_char {
    if handle.is_null() {
        return to_raw_cstring("[]".to_string());
    }
    let h = unsafe { &*handle };
    let mut ids: Vec<&String> = h.model.preset_voices.keys().collect();
    ids.sort();
    let json = serde_json::to_string(&ids).unwrap_or_else(|_| "[]".to_string());
    to_raw_cstring(json)
}

#[no_mangle]
pub extern "C" fn pokka_add_voice_safetensors(
    handle: *mut PokkaHandle,
    voice_id: *const c_char,
    safetensors_path: *const c_char,
) -> bool {
    if handle.is_null() {
        return false;
    }
    let h = unsafe { &mut *handle };
    let id = cstr_to_str(voice_id).trim();
    let path = cstr_to_str(safetensors_path).trim();
    if id.is_empty() || path.is_empty() {
        set_last_error(h, "voice_id or safetensors_path is empty");
        return false;
    }
    match fs::read(path).map_err(|e| format!("Failed to read voice file '{path}': {e}")).and_then(|bytes| {
        h.model.add_voice_safetensors(id, &bytes)
    }) {
        Ok(()) => true,
        Err(e) => {
            set_last_error(h, &e);
            false
        }
    }
}

#[no_mangle]
pub extern "C" fn pokka_encode_voice_wav(
    handle: *mut PokkaHandle,
    voice_id: *const c_char,
    wav_path: *const c_char,
    out_safetensors_path: *const c_char,
) -> bool {
    if handle.is_null() {
        return false;
    }
    let h = unsafe { &mut *handle };
    let id = cstr_to_str(voice_id).trim();
    let wav_p = cstr_to_str(wav_path).trim();
    let out_p = cstr_to_str(out_safetensors_path).trim();
    if id.is_empty() || wav_p.is_empty() || out_p.is_empty() {
        set_last_error(h, "voice_id, wav_path, or out_safetensors_path is empty");
        return false;
    }
    if !h.has_mimi {
        set_last_error(
            h,
            "This Pokka bundle does not include the Mimi encoder (use pokka-mini-q8 or pokka-q8)",
        );
        return false;
    }

    let result = (|| -> Result<(), String> {
        let samples = load_wav_mono_24k(Path::new(wav_p))?;
        let encoder = MimiEncoder::from_file(h.model_dir.join("model.safetensors"))?;
        let latents = encoder.encode(&samples)?;
        let st_bytes = write_voice_safetensors(Path::new(out_p), &latents)?;
        h.model.add_voice_safetensors(id, &st_bytes)?;
        Ok(())
    })();

    match result {
        Ok(()) => true,
        Err(e) => {
            set_last_error(h, &e);
            false
        }
    }
}

#[no_mangle]
pub extern "C" fn pokka_speak_stream(
    handle: *mut PokkaHandle,
    text: *const c_char,
    ja_reading: *const c_char,
    lang: *const c_char,
    variety: *const c_char,
    voice_id: *const c_char,
    temp: f32,
    chunk_frames: c_int,
    seed: u64,
    cb: PokkaAudioCallback,
    user_data: *mut c_void,
) -> bool {
    if handle.is_null() {
        return false;
    }
    let h = unsafe { &mut *handle };
    let Some(callback) = cb else {
        set_last_error(h, "Audio callback is null");
        return false;
    };

    let text_str = cstr_to_str(text).trim();
    let ja_reading_str = cstr_to_str(ja_reading).trim();
    if text_str.is_empty() && ja_reading_str.is_empty() {
        return true;
    }

    let raw_lang = cstr_to_str(lang).trim();
    let eff_lang = if raw_lang.is_empty() || raw_lang.eq_ignore_ascii_case("auto") {
        pokka_core::frontend::detect_language(text_str)
    } else {
        raw_lang
    };

    let raw_var = cstr_to_str(variety).trim();
    let eff_var = if !raw_var.is_empty() {
        Some(raw_var)
    } else if eff_lang == "en" {
        Some("en-US")
    } else {
        None
    };

    let raw_voice = cstr_to_str(voice_id).trim();
    let voice_key = if raw_voice.is_empty() || raw_voice.eq_ignore_ascii_case("default") {
        eff_lang
    } else {
        raw_voice
    };

    let (v_frames, v_lat) = match h.model.resolve_voice(voice_key, eff_var) {
        Ok(v) => v,
        Err(_) => match h.model.resolve_voice(eff_lang, eff_var) {
            Ok(v) => v,
            Err(e) => {
                set_last_error(h, &format!("Voice resolution failed ({voice_key}): {e}"));
                return false;
            }
        },
    };

    // Build chunk token sequences (retaining chunk text for Pokka 1.1+ single-clause silence stop)
    let chunk_tokens: Vec<(String, Vec<u32>, bool)> = if eff_lang == "ja" && !ja_reading_str.is_empty() {
        // Split pre-resolved Japanese reading cleanly at sentence boundaries (merge_after_0 in 1.1+)
        let max_tok = pokka_core::chunking::default_max_tokens("ja");
        let parts = pokka_core::chunking::split(ja_reading_str, max_tok, true, 16, |s| {
            Ok::<_, std::convert::Infallible>(encode_japanese_reading(&h.frontend, s).len())
        })
        .unwrap_or_else(|_| vec![(ja_reading_str.to_string(), false)]);
        parts
            .into_iter()
            .map(|(part, is_para)| {
                let ids = encode_japanese_reading(&h.frontend, &part);
                (part, ids, is_para)
            })
            .filter(|(_, ids, _)| !ids.is_empty())
            .collect()
    } else {
        let max_tok = pokka_core::chunking::default_max_tokens(eff_lang);
        let plan = h
            .frontend
            .split_text_for_tts(text_str, eff_lang, eff_var, max_tok);
        plan.into_iter()
            .map(|(chunk_text, is_para)| {
                let ids = h.frontend.encode(eff_lang, &chunk_text, eff_var);
                (chunk_text, ids, is_para)
            })
            .filter(|(_, ids, _)| !ids.is_empty())
            .collect()
    };

    if chunk_tokens.is_empty() {
        return true;
    }

    let d = &h.model.config.defaults;
    let eff_temp = if temp.is_finite() && temp >= 0.0 {
        temp.clamp(0.0, 2.0)
    } else {
        d.temp
    };
    let eff_chunk_frames = if chunk_frames > 0 {
        (chunk_frames as usize).clamp(1, 16)
    } else {
        d.mimi_chunk_frames.max(1)
    };
    let base_seed = if seed == 0 { 470u64 } else { seed };
    let sent_gap = vec![0.0f32; pause_samples(false)];
    let para_gap = vec![0.0f32; pause_samples(true)];

    let mut aborted = false;
    for (ci, (chunk_text, tokens, is_para_end)) in chunk_tokens.iter().enumerate() {
        if aborted {
            break;
        }
        let params = GenParams {
            temp: eff_temp,
            eos_threshold: d.eos_threshold,
            steps_after_eos: d.steps_after_eos,
            min_steps_before_eos: d.min_steps_before_eos,
            max_steps: default_chunk_max_steps(tokens.len()),
            chunk_frames: eff_chunk_frames,
            seed: base_seed.wrapping_add(ci as u64),
        };

        let mut silence_mon = short_chunk_silence_samples(chunk_text, tokens.len())
            .map(SilenceStopMonitor::new);
        let mut trimmer = StreamSilenceTrimmer::new(120);
        h.model
            .stream_until(tokens, v_lat, v_frames, &params, None, |raw_pcm| {
                let (kept, keep_going) = filter_silence_stop(&mut silence_mon, raw_pcm);
                if !kept.is_empty() {
                    if let Some(trimmed) = trimmer.push(kept) {
                        if !trimmed.is_empty() {
                            let cont = callback(trimmed.as_ptr(), trimmed.len(), user_data);
                            if !cont {
                                aborted = true;
                                return false;
                            }
                        }
                    }
                }
                keep_going
            });

        if !aborted {
            if let Some(tail) = trimmer.finish() {
                if !tail.is_empty() {
                    if !callback(tail.as_ptr(), tail.len(), user_data) {
                        aborted = true;
                    }
                }
            }
        }

        if !aborted && ci + 1 < chunk_tokens.len() {
            let gap = if *is_para_end { &para_gap } else { &sent_gap };
            if !callback(gap.as_ptr(), gap.len(), user_data) {
                aborted = true;
            }
        }
    }

    true
}
