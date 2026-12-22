use std::ffi::{CStr, CString, c_char};
use std::fs;
use std::sync::Mutex;

/// Holds native `chibi-tts` and `chibi-yomi` models along with their backing GGUF byte buffers.
///
/// SAFETY: Rust drops struct fields in declaration order. `tts_model` and `yomi_model` are
/// declared BEFORE `_tts_bytes` and `_yomi_bytes`, so models borrowing `'static` slices into
/// the heap-pinned `Box<[u8]>` buffers are always dropped before those buffers are freed.
struct NativeChibiState {
    tts_model: chibi_tts::model::Model<'static>,
    yomi_model: chibi_yomi::model::Model<'static>,
    words: chibi_yomi::words::Words,
    _tts_bytes: Box<[u8]>,
    _yomi_bytes: Box<[u8]>,
}

unsafe impl Send for NativeChibiState {}

type HandleBox = Mutex<NativeChibiState>;

fn cstr_to_str<'a>(ptr: *const c_char) -> Result<&'a str, String> {
    if ptr.is_null() {
        return Ok("");
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| format!("Invalid UTF-8 string: {e}"))
}

fn write_err(err_out: *mut *mut c_char, msg: &str) {
    if !err_out.is_null() {
        let safe = msg.replace('\0', " ");
        if let Ok(cs) = CString::new(safe) {
            unsafe {
                *err_out = cs.into_raw();
            }
        }
    }
}

fn to_c_string(s: String) -> *mut c_char {
    let safe = s.replace('\0', "");
    CString::new(safe).map(|cs| cs.into_raw()).unwrap_or(std::ptr::null_mut())
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_str_array(out: &mut String, items: &[String]) {
    out.push('[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(out, item);
    }
    out.push(']');
}

fn float32_to_pcm16_le(samples: &[f32]) -> Vec<u8> {
    const PEAK: f32 = 0.99;
    let mut loudest = 0.0f32;
    for &s in samples {
        let a = s.abs();
        if a > loudest {
            loudest = a;
        }
    }
    let scale = if loudest > PEAK { PEAK / loudest } else { 1.0 };
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let v = (s * scale).clamp(-1.0, 1.0);
        let q = if v < 0.0 {
            (v * 32768.0).round()
        } else {
            (v * 32767.0).round()
        };
        let clamped = (q as i32).clamp(-32768, 32767) as i16;
        pcm.extend_from_slice(&clamped.to_le_bytes());
    }
    pcm
}

#[unsafe(no_mangle)]
pub extern "C" fn chibi_free_str(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            drop(CString::from_raw(ptr));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chibi_free_bytes(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        unsafe {
            drop(Vec::from_raw_parts(ptr, len, len));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chibi_create(
    tts_path: *const c_char,
    yomi_path: *const c_char,
    words_path: *const c_char,
    err_out: *mut *mut c_char,
) -> i64 {
    let result = (|| -> Result<i64, String> {
        let tts_p = cstr_to_str(tts_path)?;
        let yomi_p = cstr_to_str(yomi_path)?;
        let words_p = cstr_to_str(words_path)?;

        let tts_bytes: Box<[u8]> = fs::read(tts_p)
            .map_err(|e| format!("Failed to read TTS GGUF '{tts_p}': {e}"))?
            .into_boxed_slice();
        let yomi_bytes: Box<[u8]> = fs::read(yomi_p)
            .map_err(|e| format!("Failed to read Yomi GGUF '{yomi_p}': {e}"))?
            .into_boxed_slice();

        let tts_slice: &'static [u8] =
            unsafe { std::slice::from_raw_parts(tts_bytes.as_ptr(), tts_bytes.len()) };
        let yomi_slice: &'static [u8] =
            unsafe { std::slice::from_raw_parts(yomi_bytes.as_ptr(), yomi_bytes.len()) };

        let tts_gguf = chibi_core::gguf::read(tts_slice)?;
        let tts_model = chibi_tts::model::Model::new(&tts_gguf)?;

        let yomi_gguf = chibi_core::gguf::read(yomi_slice)?;
        let yomi_model = chibi_yomi::model::Model::new(&yomi_gguf)?;

        let mut words = chibi_yomi::words::Words::default();
        if !words_p.trim().is_empty() {
            let tsv = fs::read_to_string(words_p)
                .map_err(|e| format!("Failed to read words TSV '{words_p}': {e}"))?;
            let tsv_clean = tsv.strip_prefix('\u{feff}').unwrap_or(&tsv);
            if !tsv_clean.is_empty() {
                words.load(tsv_clean)?;
            }
        }

        let state = NativeChibiState {
            tts_model,
            yomi_model,
            words,
            _tts_bytes: tts_bytes,
            _yomi_bytes: yomi_bytes,
        };
        let boxed: Box<HandleBox> = Box::new(Mutex::new(state));
        Ok(Box::into_raw(boxed) as i64)
    })();

    match result {
        Ok(h) => h,
        Err(msg) => {
            write_err(err_out, &msg);
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chibi_get_meta_json(handle: i64, err_out: *mut *mut c_char) -> *mut c_char {
    if handle == 0 {
        write_err(err_out, "Invalid native Chibi handle (0)");
        return std::ptr::null_mut();
    }
    let state_mutex = unsafe { &*(handle as *const HandleBox) };
    let guard = match state_mutex.lock() {
        Ok(g) => g,
        Err(_) => {
            write_err(err_out, "Native Chibi mutex poisoned");
            return std::ptr::null_mut();
        }
    };
    let cfg = &guard.tts_model.config;
    let model_mb = ((guard._tts_bytes.len() + guard._yomi_bytes.len()) as f64) / 1_000_000.0;
    let mut out = String::with_capacity(512);
    out.push_str("{\"voices\":");
    push_json_str_array(&mut out, &cfg.voices);
    out.push_str(&format!(
        ",\"sampleRate\":{},\"maxTokens\":{},\"pitchValues\":{},\"modelBytesMb\":{:.2},\"symbols\":",
        cfg.sample_rate, cfg.max_tokens, cfg.pitch_values, model_mb
    ));
    push_json_str_array(&mut out, &cfg.symbols);
    out.push('}');
    to_c_string(out)
}

#[unsafe(no_mangle)]
pub extern "C" fn chibi_read_layer1_json(
    handle: i64,
    text: *const c_char,
    err_out: *mut *mut c_char,
) -> *mut c_char {
    if handle == 0 {
        write_err(err_out, "Invalid native Chibi handle (0)");
        return std::ptr::null_mut();
    }
    let input = match cstr_to_str(text) {
        Ok(s) => s,
        Err(msg) => {
            write_err(err_out, &msg);
            return std::ptr::null_mut();
        }
    };
    let state_mutex = unsafe { &*(handle as *const HandleBox) };
    let guard = match state_mutex.lock() {
        Ok(g) => g,
        Err(_) => {
            write_err(err_out, "Native Chibi mutex poisoned");
            return std::ptr::null_mut();
        }
    };

    let substituted = guard.words.substitute(input);
    let (tokens, layer) = match guard.yomi_model.read(&substituted) {
        Ok(out) => {
            let l = chibi_yomi::layer1::layer1(&substituted, &out.tokens, &out.long);
            (out.tokens, l)
        }
        Err(e) => (String::new(), Err(e)),
    };

    let mut out = String::with_capacity(512);
    out.push_str("{\"layout\":");
    push_json_str(&mut out, chibi_yomi::layout::LAYER1);
    match layer {
        Ok(l) => {
            out.push_str(",\"symbols\":");
            push_json_str_array(&mut out, &l.symbols);
            out.push_str(",\"pitch\":[");
            for (i, p) in l.pitch.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&p.to_string());
            }
            out.push_str("],\"tokens\":");
            push_json_str(&mut out, &tokens);
            out.push('}');
        }
        Err(e) => {
            out.push_str(",\"symbols\":[],\"pitch\":[],\"tokens\":");
            push_json_str(&mut out, &tokens);
            out.push_str(",\"error\":");
            push_json_str(&mut out, &e);
            out.push('}');
        }
    }
    to_c_string(out)
}

#[unsafe(no_mangle)]
pub extern "C" fn chibi_synthesize_pcm16(
    handle: i64,
    ids_ptr: *const i32,
    ids_len: usize,
    stress_ptr: *const i32,
    stress_len: usize,
    voice_index: i32,
    speed: f32,
    out_len: *mut usize,
    err_out: *mut *mut c_char,
) -> *mut u8 {
    if !out_len.is_null() {
        unsafe {
            *out_len = 0;
        }
    }
    if handle == 0 {
        write_err(err_out, "Invalid native Chibi handle (0)");
        return std::ptr::null_mut();
    }
    let result = (|| -> Result<Vec<u8>, String> {
        let ids_raw = if ids_ptr.is_null() || ids_len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(ids_ptr, ids_len) }
        };
        let stress_raw = if stress_ptr.is_null() || stress_len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(stress_ptr, stress_len) }
        };
        let ids: Vec<usize> = ids_raw.iter().map(|&v| v.max(0) as usize).collect();
        let stress: Vec<usize> = stress_raw.iter().map(|&v| v.max(0) as usize).collect();

        let state_mutex = unsafe { &*(handle as *const HandleBox) };
        let guard = state_mutex
            .lock()
            .map_err(|_| "Native Chibi mutex poisoned".to_string())?;
        let clamped_speed = if speed.is_finite() {
            speed.clamp(0.4, 2.0)
        } else {
            1.0
        };
        let options = chibi_tts::model::Options {
            voice: voice_index.max(0) as usize,
            speed: clamped_speed,
            pitch_shift: 0.0,
            pitch_range: 1.0,
            seed: 0,
        };
        let out = guard
            .tts_model
            .synthesize(&ids, &stress, &options, None, None)?;
        Ok(float32_to_pcm16_le(&out.audio))
    })();

    match result {
        Ok(mut pcm) => {
            pcm.shrink_to_fit();
            let len = pcm.len();
            let ptr = pcm.as_mut_ptr();
            std::mem::forget(pcm);
            if !out_len.is_null() {
                unsafe {
                    *out_len = len;
                }
            }
            ptr
        }
        Err(msg) => {
            write_err(err_out, &msg);
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chibi_destroy(handle: i64) {
    if handle != 0 {
        unsafe {
            drop(Box::from_raw(handle as *mut HandleBox));
        }
    }
}
