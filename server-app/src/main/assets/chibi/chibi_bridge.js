// Bridge script executed inside Android androidx.javascriptengine JavaScriptIsolate (V8).
// Provides minimal Web API polyfills (TextDecoder, TextEncoder, performance, setTimeout, crypto)
// and drives official chibi-runtime (chibi-tts, chibi-yomi) and Google Mecari Wasm modules.
(function (globalThis) {
  'use strict';

  if (typeof globalThis.self === 'undefined') {
    globalThis.self = globalThis;
  }
  if (typeof globalThis.console === 'undefined') {
    globalThis.console = { log() {}, warn() {}, error() {}, info() {}, debug() {} };
  }
  if (typeof globalThis.performance === 'undefined') {
    globalThis.performance = { now: () => Date.now() };
  }
  if (typeof globalThis.setTimeout === 'undefined') {
    globalThis.setTimeout = function (fn) {
      Promise.resolve().then(() => {
        if (typeof fn === 'function') fn();
      });
      return 0;
    };
  }
  if (typeof globalThis.clearTimeout === 'undefined') {
    globalThis.clearTimeout = function () {};
  }
  if (typeof globalThis.crypto === 'undefined') {
    globalThis.crypto = {
      getRandomValues(arr) {
        for (let i = 0; i < arr.length; i++) {
          arr[i] = (Math.random() * 256) | 0;
        }
        return arr;
      },
    };
  }

  // Standards-compliant UTF-8 TextDecoder polyfill for bare V8 JavaScriptIsolate
  if (typeof globalThis.TextDecoder === 'undefined') {
    globalThis.TextDecoder = class TextDecoder {
      constructor(encoding, options) {
        this.encoding = (encoding || 'utf-8').toLowerCase();
        this.ignoreBOM = Boolean(options && options.ignoreBOM);
      }
      decode(input) {
        if (!input) return '';
        let bytes;
        if (input instanceof Uint8Array) {
          bytes = input;
        } else if (ArrayBuffer.isView(input)) {
          bytes = new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
        } else if (input instanceof ArrayBuffer) {
          bytes = new Uint8Array(input);
        } else {
          return '';
        }
        const len = bytes.length;
        if (len === 0) return '';
        if (this.encoding === 'utf-16le' || this.encoding === 'utf16le') {
          let out16 = '';
          const chunks16 = [];
          for (let j = 0; j + 1 < len; j += 2) {
            out16 += String.fromCharCode(bytes[j] | (bytes[j + 1] << 8));
            if (out16.length >= 8192) {
              chunks16.push(out16);
              out16 = '';
            }
          }
          if (out16.length > 0) chunks16.push(out16);
          return chunks16.length === 1 ? chunks16[0] : chunks16.join('');
        }
        let i = 0;
        if (!this.ignoreBOM && len >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) {
          i = 3;
        }
        const chunks = [];
        let out = '';
        while (i < len) {
          const b0 = bytes[i++];
          if (b0 < 0x80) {
            out += String.fromCharCode(b0);
          } else if ((b0 & 0xe0) === 0xc0 && i < len) {
            const b1 = bytes[i++];
            out += String.fromCharCode(((b0 & 0x1f) << 6) | (b1 & 0x3f));
          } else if ((b0 & 0xf0) === 0xe0 && i + 1 < len) {
            const b1 = bytes[i++];
            const b2 = bytes[i++];
            out += String.fromCharCode(((b0 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f));
          } else if ((b0 & 0xf8) === 0xf0 && i + 2 < len) {
            const b1 = bytes[i++];
            const b2 = bytes[i++];
            const b3 = bytes[i++];
            let cp = ((b0 & 0x07) << 18) | ((b1 & 0x3f) << 12) | ((b2 & 0x3f) << 6) | (b3 & 0x3f);
            cp -= 0x10000;
            out += String.fromCharCode(0xd800 + (cp >> 10), 0xdc00 + (cp & 0x3ff));
          } else {
            out += '\ufffd';
          }
          if (out.length >= 8192) {
            chunks.push(out);
            out = '';
          }
        }
        if (out.length > 0) chunks.push(out);
        return chunks.length === 1 ? chunks[0] : chunks.join('');
      }
    };
  }

  // Standards-compliant UTF-8 TextEncoder polyfill for bare V8 JavaScriptIsolate
  if (typeof globalThis.TextEncoder === 'undefined') {
    globalThis.TextEncoder = class TextEncoder {
      encode(str) {
        const s = String(str ?? '');
        const bytes = [];
        for (let i = 0; i < s.length; i++) {
          let cp = s.charCodeAt(i);
          if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < s.length) {
            const low = s.charCodeAt(i + 1);
            if (low >= 0xdc00 && low <= 0xdfff) {
              cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
              i++;
            }
          }
          if (cp < 0x80) {
            bytes.push(cp);
          } else if (cp < 0x800) {
            bytes.push(0xc0 | (cp >> 6), 0x80 | (cp & 0x3f));
          } else if (cp < 0x10000) {
            bytes.push(0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
          } else {
            bytes.push(
              0xf0 | (cp >> 18),
              0x80 | ((cp >> 12) & 0x3f),
              0x80 | ((cp >> 6) & 0x3f),
              0x80 | (cp & 0x3f),
            );
          }
        }
        return new Uint8Array(bytes);
      }
      encodeInto(str, view) {
        const s = String(str ?? '');
        let read = 0;
        let written = 0;
        const max = view.length;
        for (let i = 0; i < s.length; i++) {
          let cp = s.charCodeAt(i);
          let units = 1;
          if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < s.length) {
            const low = s.charCodeAt(i + 1);
            if (low >= 0xdc00 && low <= 0xdfff) {
              cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
              units = 2;
            }
          }
          if (cp < 0x80) {
            if (written + 1 > max) break;
            view[written++] = cp;
          } else if (cp < 0x800) {
            if (written + 2 > max) break;
            view[written++] = 0xc0 | (cp >> 6);
            view[written++] = 0x80 | (cp & 0x3f);
          } else if (cp < 0x10000) {
            if (written + 3 > max) break;
            view[written++] = 0xe0 | (cp >> 12);
            view[written++] = 0x80 | ((cp >> 6) & 0x3f);
            view[written++] = 0x80 | (cp & 0x3f);
          } else {
            if (written + 4 > max) break;
            view[written++] = 0xf0 | (cp >> 18);
            view[written++] = 0x80 | ((cp >> 12) & 0x3f);
            view[written++] = 0x80 | ((cp >> 6) & 0x3f);
            view[written++] = 0x80 | (cp & 0x3f);
          }
          read += units;
          if (units === 2) i++;
        }
        return { read, written };
      }
    };
  }

  // Base64 encoder for PCM16LE transfer back to Kotlin (no btoa in bare V8)
  const B64_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  function bytesToBase64(bytes) {
    const len = bytes.length;
    const chunks = [];
    let out = '';
    let i = 0;
    while (i < len) {
      const a = bytes[i++];
      const hasB = i < len;
      const b = hasB ? bytes[i++] : 0;
      const hasC = i < len;
      const c = hasC ? bytes[i++] : 0;
      const triplet = (a << 16) | (b << 8) | c;
      out +=
        B64_CHARS[(triplet >> 18) & 63] +
        B64_CHARS[(triplet >> 12) & 63] +
        (hasB ? B64_CHARS[(triplet >> 6) & 63] : '=') +
        (hasC ? B64_CHARS[triplet & 63] : '=');
      if (out.length >= 16384) {
        chunks.push(out);
        out = '';
      }
    }
    if (out.length > 0) chunks.push(out);
    return chunks.length === 1 ? chunks[0] : chunks.join('');
  }

  function float32ToPcm16LeBytes(samples) {
    const PEAK = 0.99;
    let loudest = 0;
    for (let i = 0; i < samples.length; i++) {
      const a = Math.abs(samples[i]);
      if (a > loudest) loudest = a;
    }
    const scale = loudest > PEAK ? PEAK / loudest : 1.0;
    const pcm = new Uint8Array(samples.length * 2);
    for (let i = 0; i < samples.length; i++) {
      let v = samples[i] * scale;
      if (v > 1.0) v = 1.0;
      else if (v < -1.0) v = -1.0;
      const s = v < 0 ? Math.round(v * 32768) : Math.round(v * 32767);
      const clamped = s < -32768 ? -32768 : s > 32767 ? 32767 : s;
      pcm[i * 2] = clamped & 0xff;
      pcm[i * 2 + 1] = (clamped >> 8) & 0xff;
    }
    return pcm;
  }

  // Exact relaxed SIMD probe from chibi-runtime/js/load.mjs
  globalThis.__chibiDetectRelaxedSimd = function () {
    try {
      const ok = WebAssembly.validate(
        new Uint8Array([
          0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 15, 1, 13, 0,
          65, 1, 253, 15, 65, 2, 253, 15, 253, 128, 2, 11,
        ]),
      );
      return ok ? 'true' : 'false';
    } catch (_) {
      return 'false';
    }
  };

  const PITCH_NAMES = ['', 'L', 'H', 'F'];
  const EMPTY_F32 = new Float32Array(0);
  const MECARI_MODEL_ID = 'mecari_prons_pitch';
  const lengthens = (kana) => /[^んンっッー']/.test(kana) || /[んン][ー']*$/.test(kana);

  let ttsSynthesizer = null;
  let ttsVoices = [];
  let ttsSampleRate = 24000;
  let ttsMaxTokens = 512;
  let ttsPitchValues = 4;
  let ttsFrontend = null;

  let activeReaderMode = '';
  let yomiReader = null;
  let mecariWasm = null;
  let mecariEngine = null;
  let mecariAnalyzeFn = null;
  let activeReader = null;

  function placeBytes(mod, bytes) {
    const pointer = mod.reserve(bytes.length);
    new Uint8Array(mod.wasm_memory().buffer, pointer, bytes.length).set(bytes);
  }

  function memoryMb(mod) {
    return Number((mod.wasm_memory().buffer.byteLength / 1e6).toFixed(2));
  }

  function checkedLayer1(layer) {
    const { symbols, pitch } = layer;
    if (!Array.isArray(symbols) || !Array.isArray(pitch) || symbols.length !== pitch.length) {
      throw new Error(
        `Invalid layer1: symbols=${symbols?.length}, pitch=${pitch?.length}`,
      );
    }
    if (symbols[0] !== '<bos>' || symbols[symbols.length - 1] !== '<eos>') {
      throw new Error('Invalid layer1: must start with <bos> and end with <eos>');
    }
    return layer;
  }

  // Exact reading() adapter from chibi-runtime/mecari/index.mjs
  function mecariTokensToReading(tokens) {
    const phrases = [];
    let open = false;
    for (const part of tokens.flatMap((token) => token.parts)) {
      if (part.pause || part.silent) {
        if (part.pause && phrases.length) {
          phrases[phrases.length - 1].pause = true;
          open = false;
        }
        continue;
      }
      const before = part.starts || !open ? '' : phrases[phrases.length - 1].kana;
      const moras = [];
      let falls = part.falls;
      part.moras.forEach((mora, j) => {
        if (mora !== 'ー' || lengthens(before + moras.join(''))) moras.push(mora);
        else if (j < part.falls) falls -= 1;
      });
      if (!moras.length) {
        if (part.starts) open = false;
        continue;
      }
      if (part.starts || !open) {
        phrases.push({ kana: '', fallen: false, pause: false });
        open = true;
      }
      const phrase = phrases[phrases.length - 1];
      if (falls > 0 && !phrase.fallen) {
        phrase.kana += `${moras.slice(0, falls).join('')}'${moras.slice(falls).join('')}`;
        phrase.fallen = true;
      } else {
        phrase.kana += moras.join('');
      }
    }
    return phrases
      .map((phrase, i) => phrase.kana + (i + 1 === phrases.length ? '' : phrase.pause ? '_' : '/'))
      .join('');
  }

  globalThis.__chibiInitTts = async function (wasmNamedKey, modelNamedKey) {
    const wasmBuf = await android.consumeNamedDataAsArrayBuffer(wasmNamedKey);
    const modelBuf = await android.consumeNamedDataAsArrayBuffer(modelNamedKey);
    await globalThis.__chibiTtsMod.default({ module_or_path: wasmBuf });
    if (ttsSynthesizer) {
      try { ttsSynthesizer.free(); } catch (_) {}
      ttsSynthesizer = null;
    }
    placeBytes(globalThis.__chibiTtsMod, new Uint8Array(modelBuf));
    ttsSynthesizer = globalThis.__chibiTtsMod.Synthesizer.from_reserved();
    ttsVoices = Array.from(ttsSynthesizer.voices());
    ttsSampleRate = ttsSynthesizer.sample_rate();
    ttsMaxTokens = ttsSynthesizer.max_tokens();
    ttsPitchValues = ttsSynthesizer.pitch_values();
    ttsFrontend = globalThis.__chibiFrontend.reader(ttsSynthesizer.symbols());
    return JSON.stringify({
      voices: ttsVoices,
      sampleRate: ttsSampleRate,
      maxTokens: ttsMaxTokens,
      pitchValues: ttsPitchValues,
      wasmMemoryMb: memoryMb(globalThis.__chibiTtsMod),
    });
  };

  globalThis.__chibiInitYomi = async function (wasmNamedKey, modelNamedKey, wordsNamedKey) {
    const wasmBuf = await android.consumeNamedDataAsArrayBuffer(wasmNamedKey);
    const modelBuf = await android.consumeNamedDataAsArrayBuffer(modelNamedKey);
    let wordsText = '';
    if (wordsNamedKey) {
      const wordsBuf = await android.consumeNamedDataAsArrayBuffer(wordsNamedKey);
      wordsText = new TextDecoder('utf-8', { ignoreBOM: true }).decode(new Uint8Array(wordsBuf));
    }
    await globalThis.__chibiYomiMod.default({ module_or_path: wasmBuf });
    if (yomiReader) {
      try { yomiReader.free(); } catch (_) {}
      yomiReader = null;
    }
    placeBytes(globalThis.__chibiYomiMod, new Uint8Array(modelBuf));
    yomiReader = globalThis.__chibiYomiMod.Reader.from_reserved();
    let wordsCount = 0;
    if (wordsText.length > 0) {
      wordsCount = yomiReader.set_dictionary(wordsText);
    }
    activeReaderMode = 'chibi-yomi';
    activeReader = {
      readLayer1(sentence) {
        const raw = yomiReader.read_layer1(sentence);
        const parsed = typeof raw === 'string' ? JSON.parse(raw) : raw;
        return {
          symbols: parsed.symbols || [],
          pitch: parsed.pitch || [],
          reading: parsed.tokens || '',
        };
      },
    };
    return JSON.stringify({
      readerMode: activeReaderMode,
      wordsCount,
      wasmMemoryMb: memoryMb(globalThis.__chibiYomiMod),
    });
  };

  globalThis.__chibiInitMecari = async function (wasmNamedKey, modelChunkKeysJson) {
    const wasmBuf = await android.consumeNamedDataAsArrayBuffer(wasmNamedKey);
    const chunkKeys = JSON.parse(modelChunkKeysJson);
    const start = globalThis.__createLoadMecariWasm();
    mecariWasm = await new Promise((resolve, reject) => {
      start({
        instantiateWasm(imports, done) {
          WebAssembly.instantiate(wasmBuf, imports).then(
            ({ instance, module }) => done(instance, module),
            reject,
          );
        },
      }).then(resolve, reject);
    });
    if (mecariEngine) {
      try { mecariEngine.delete(); } catch (_) {}
      mecariEngine = null;
    }
    const engine = new mecariWasm.MecariWebDemoEngine();
    const check = (status, what) => {
      try {
        if (!status.ok) throw new Error(`Mecari ${what}: ${status.message}`);
      } finally {
        status.delete();
      }
    };
    const decompressor = new mecariWasm.StreamingXzDecompressor();
    try {
      const sliceSize = 1 << 20;
      for (const key of chunkKeys) {
        const chunkBuf = await android.consumeNamedDataAsArrayBuffer(key);
        const chunkBytes = new Uint8Array(chunkBuf);
        for (let at = 0; at < chunkBytes.length; at += sliceSize) {
          const piece = chunkBytes.subarray(at, Math.min(at + sliceSize, chunkBytes.length));
          const ptr = mecariWasm.AllocBuffer(piece.length);
          if (!ptr) throw new Error('Mecari is out of memory while decompressing model');
          try {
            mecariWasm.HEAPU8.set(piece, ptr);
            check(decompressor.feedChunkPtr(ptr, piece.length), 'decompressing model');
          } finally {
            mecariWasm.FreeBuffer(ptr);
          }
        }
      }
      check(engine.loadModelFromDecompressor(MECARI_MODEL_ID, decompressor), 'loading model');
    } finally {
      decompressor.delete();
    }
    mecariEngine = engine;

    const splitMoras = (pronunciation) => {
      const vector = mecariWasm.MecariWebDemoEngine.splitIntoMorasForRuby(pronunciation);
      try {
        return Array.from({ length: vector.size() }, (_, i) => vector.get(i));
      } finally {
        vector.delete();
      }
    };

    function analyze(sentence) {
      const result = mecariEngine.analyze(MECARI_MODEL_ID, sentence);
      try {
        if (!result.ok) check(result.status, `reading ${sentence}`);
        const value = result.value;
        const vector = value.tokens;
        try {
          const tokens = [];
          for (let i = 0; i < vector.size(); i++) {
            const token = vector.get(i);
            const raw = token.pronParts;
            const parts = [];
            for (let j = 0; j < raw.size(); j++) {
              const part = raw.get(j);
              const pronunciation = part.pronunciation;
              const special = Boolean(
                mecariWasm.MecariWebDemoEngine.isSpecialPronunciation(pronunciation),
              );
              parts.push({
                pronunciation,
                moras: special ? [] : splitMoras(pronunciation),
                falls: part.hasAccent ? part.accentType : 0,
                starts: Boolean(part.phraseStart),
                pause: special && pronunciation.startsWith('sil'),
                silent: special && !pronunciation.startsWith('sil'),
              });
            }
            raw.delete();
            tokens.push({ surface: token.surface, parts });
            token.delete();
          }
          return tokens;
        } finally {
          vector.delete();
          value.delete();
        }
      } finally {
        result.delete();
      }
    }

    mecariAnalyzeFn = analyze;
    activeReaderMode = 'mecari';
    activeReader = {
      readLayer1(sentence) {
        const kana = mecariTokensToReading(analyze(sentence));
        if (!kana) return { symbols: [], pitch: [], reading: '' };
        const l1 = globalThis.__chibiLayer1.layer1(kana, { sentence });
        return { symbols: l1.symbols, pitch: l1.pitch, reading: kana };
      },
    };
    const heapMb = mecariWasm.HEAPU8 ? Number((mecariWasm.HEAPU8.byteLength / 1e6).toFixed(2)) : 0;
    return JSON.stringify({
      readerMode: activeReaderMode,
      wasmMemoryMb: heapMb,
    });
  };

  globalThis.__chibiSplitSentences = function (text) {
    const finished = globalThis.__chibiFrontend.finished(String(text ?? ''));
    const list = globalThis.__chibiFrontend.sentences(finished);
    return JSON.stringify(list);
  };

  function resolveUtterances(sentence) {
    const normalized = sentence.normalize('NFKC').trim();
    if (!normalized) return [];
    const layer = activeReader.readLayer1(normalized);
    const result =
      layer.symbols && layer.symbols.length
        ? ttsFrontend.fromLayer1(checkedLayer1(layer).symbols, layer.pitch, ttsPitchValues)
        : null;
    if (!result) return [];
    if (result.ids.length <= ttsMaxTokens - 12) {
      return [
        {
          ids: result.ids,
          stress: result.stress,
          reading: layer.reading || '',
          phonemes: result.symbols.map((s, i) => s + PITCH_NAMES[result.stress[i]]).join(' '),
        },
      ];
    }
    return globalThis.__chibiFrontend.shorter(sentence).flatMap((part) => resolveUtterances(part));
  }

  globalThis.__chibiSynthesizeSentence = function (sentence, voiceNameOrIndex, speed) {
    if (!ttsSynthesizer || !activeReader) {
      throw new Error('ChibiTTS runtime is not initialized');
    }
    let voiceIndex = 0;
    if (typeof voiceNameOrIndex === 'number') {
      voiceIndex = voiceNameOrIndex;
    } else if (typeof voiceNameOrIndex === 'string' && voiceNameOrIndex.length > 0) {
      const idx = ttsVoices.indexOf(voiceNameOrIndex);
      if (idx >= 0) voiceIndex = idx;
    }
    const clampedSpeed = Number.isFinite(speed) ? Math.min(2.0, Math.max(0.4, speed)) : 1.0;

    const t0 = performance.now();
    const utterances = resolveUtterances(String(sentence ?? ''));
    const t1 = performance.now();
    if (utterances.length === 0) {
      return JSON.stringify({
        sampleRate: ttsSampleRate,
        numSamples: 0,
        pcmBase64: '',
        reading: '',
        phonemes: '',
        readerMs: Number((t1 - t0).toFixed(2)),
        ttsMs: 0,
      });
    }

    const chunks = [];
    let totalSamples = 0;
    for (const u of utterances) {
      const audio = ttsSynthesizer.synthesize(
        Uint32Array.from(u.ids),
        Uint32Array.from(u.stress),
        voiceIndex,
        clampedSpeed,
        0,
        1,
        0,
        EMPTY_F32,
        EMPTY_F32,
      );
      chunks.push(audio);
      totalSamples += audio.length;
    }
    const t2 = performance.now();

    let merged;
    if (chunks.length === 1) {
      merged = chunks[0];
    } else {
      merged = new Float32Array(totalSamples);
      let offset = 0;
      for (const c of chunks) {
        merged.set(c, offset);
        offset += c.length;
      }
    }
    const pcmBytes = float32ToPcm16LeBytes(merged);
    return JSON.stringify({
      sampleRate: ttsSampleRate,
      numSamples: totalSamples,
      pcmBase64: bytesToBase64(pcmBytes),
      reading: utterances.map((u) => u.reading).filter(Boolean).join(' '),
      phonemes: utterances.map((u) => u.phonemes).filter(Boolean).join(' | '),
      readerMs: Number((t1 - t0).toFixed(2)),
      ttsMs: Number((t2 - t1).toFixed(2)),
    });
  };

  globalThis.__chibiReadTokens = function (sentence) {
    if (!activeReader) {
      throw new Error('Chibi reader runtime is not initialized');
    }
    const normalized = String(sentence ?? '').normalize('NFKC').trim();
    if (!normalized) {
      return JSON.stringify({ mode: activeReaderMode, tokens: [], reading: '', readerMs: 0 });
    }
    const t0 = performance.now();
    if (activeReaderMode === 'mecari' && typeof mecariAnalyzeFn === 'function') {
      const analyzed = mecariAnalyzeFn(normalized);
      const outTokens = analyzed.map((t) => {
        let kana = '';
        let pause = false;
        for (const p of t.parts) {
          if (p.pause) pause = true;
          if (p.moras && p.moras.length > 0) {
            kana += p.moras.join('');
          }
        }
        return { surface: t.surface, kana, pause };
      });
      const reading = mecariTokensToReading(analyzed);
      const t1 = performance.now();
      return JSON.stringify({
        mode: 'mecari',
        tokens: outTokens,
        reading: reading || '',
        readerMs: Number((t1 - t0).toFixed(2)),
      });
    }
    const layer = activeReader.readLayer1(normalized);
    const t1 = performance.now();
    return JSON.stringify({
      mode: activeReaderMode || 'chibi-yomi',
      tokens: [],
      reading: layer && layer.reading ? layer.reading : '',
      readerMs: Number((t1 - t0).toFixed(2)),
    });
  };

  globalThis.__chibiRelease = function () {
    if (ttsSynthesizer) {
      try { ttsSynthesizer.free(); } catch (_) {}
      ttsSynthesizer = null;
    }
    if (yomiReader) {
      try { yomiReader.free(); } catch (_) {}
      yomiReader = null;
    }
    if (mecariEngine) {
      try { mecariEngine.delete(); } catch (_) {}
      mecariEngine = null;
    }
    mecariAnalyzeFn = null;
    activeReader = null;
    activeReaderMode = '';
    return 'ok';
  };
})(globalThis);
