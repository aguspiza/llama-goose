// Reverb-TTS (a pruned OmniVoice): the backbone, a non-causal qwen3, fills a
// grid of masked codec frames, 8 codebooks of the Higgs Audio v2 codec at 25
// frames a second. The take's length is estimated from the text at the
// voice's pace; 8 passes commit codebooks 0-1 (the most confident codes, with
// gumbel noise, some doubted ones masked again), two more decide 2-3 and 4-7
// (the second with a guidance against the first). Each pass: the frames'
// codes through the mmproj's code tables into rows after the prompt (the
// text and the voice's frames), the hidden states through its heads. The
// codes through the codec's RVQ and decoder (a snake VAE), in tiles with
// context, into 24 kHz samples. Not yet: a speaker clip (the codec's
// encoder and HuBERT, reverb.cpp's spkenc).
// port-of: tools/mtmd/models/reverb.cpp (reverb_gen: not the speaker encoder)
// port-of: tools/mtmd/models/snake-vae.cpp
// port-of: tools/mtmd/mtmd-helper-gen.cpp (reverb_gen_audio_pipeline, a voice: not a speaker clip)
import std;
import math;
import ggml from "../ggml";
import ggml.gguf;
import llama from "../llama";
import llama.vocab;
import llama.model;
import llama.context;
import llama.sampler;
import .gen_audio;
import .helper_gen;
import .kokoro;
namespace mtmd;

// mtmd_graph_reverb_gen's constants
let RVB_N_CB = 8;
let RVB_N_CODES = 1025;          // 1024 codes and the mask
let RVB_MASK = 1024;
let RVB_HOP = 960;               // samples a frame
let RVB_N_ROWS_MAX = 512;        // rows a LATENT_IN / LATENT_OUT graph
let RVB_SAMPLE_RATE = 24000;
// the pipeline's (SamplerConfig of the reference)
let RVB_N_STEPS = 8;
let RVB_REMASK: f32 = 0.25;
let RVB_T_SHIFT: f64 = 0.1;
let RVB_CB_PENALTY: f32 = 5.0;
let RVB_POS_TEMP: f32 = 5.0;
let RVB_GUIDANCE: f32 = 0.5;
let RVB_N_CODE = 1024;
let RVB_FRAME_RATE: f32 = 25.0;
let RVB_LONGEST = 750;           // a longer text is cut in pieces of about 375 frames
let RVB_PIECE = 375;
let RVB_END_CUT: f32 = 0.2;      // seconds: the codec can leave a noise burst at the end
let RVB_SILENCE_DB: f32 = -50.0;
let RVB_WAV_CORE = 64;           // frames a GEN_WAV tile, with 16 of context on each side
let RVB_WAV_CTX = 16;

// Whether the mmproj generates Reverb-TTS's audio.
fn is_reverb(path: const u8[:]) -> bool {
    let meta = gguf::init_from_file(path);
    guard meta.p != 0 else { return false; }
    var proj: u8[>..] = [];
    let pid = gguf::find_key(meta, "clip.gen.audio.projector_type");
    if pid >= 0 { gguf::get_val_str(meta, pid, proj); }
    gguf::free(meta);
    return proj == "reverb_gen";
}

//
// the graphs (mtmd_graph_reverb_gen, mtmd_graph_snake_vae)
//

// rows [n, 8, n_rows] summed over the codebooks: [n, n_rows]
fn rvb_sum_codebooks(gg: GG&, x_in: ggml::Tensor, n_rows: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    var x = ggml::reshape_3d(ctx, x_in, ggml::ne(x_in, 0), RVB_N_CB, n_rows);
    x = ggml::cont(ctx, ggml::permute(ctx, x, 1, 0, 2, 3));
    x = ggml::sum_rows(ctx, x);
    return ggml::reshape_2d(ctx, x, ggml::ne(x, 1), n_rows);
}

// the codes of n frames (frame after frame) as rows of a table of n_entry
// entries a codebook (inp_codes)
fn rvb_set_codes(t: ggml::Tensor, codes: const i32[:], n_entry: i32) {
    var ids: i32[>..] = [];
    for c0, i in codes {
        let c = (i % RVB_N_CB) as i32;
        ids.push(c * n_entry + max(0, min(c0, n_entry - 1)));
    }
    ggml::backend_set_i32(t, ids);
}

// LATENT_IN: the frames' codes into backbone rows, the sum of their embeddings
fn rvb_latent_in(k: NamedGen&, codes: const i32[:], out: f32[>..]&) {
    let n_rows = codes.len / RVB_N_CB;
    var gg = gen_graph_new();
    let ctx = gg.ctx;
    let ids = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, RVB_N_CB * n_rows);
    ggml::set_name(ids, "inp_codes");
    ggml::set_input(ids);
    let embd = kt(k, "a.gen.code.embd.weight");
    let table = ggml::reshape_2d(ctx, embd, ggml::ne(embd, 0), RVB_N_CB * RVB_N_CODES);
    let cur = rvb_sum_codebooks(gg, ggml::get_rows(ctx, table, ids), n_rows);
    ggml::set_output(cur);
    ggml::build_forward_expand(gg.gf, cur);
    kokoro_alloc(k, gg);
    rvb_set_codes(ids, codes, RVB_N_CODES as i32);
    kokoro_compute(k, gg);
    var v: f32[>..] = [];
    kokoro_get(cur, v);
    out.append(v);
    ggml::free(gg.ctx);
}

// LATENT_OUT: hidden states into the heads' logits, [n_rows, 8, 1025]
fn rvb_latent_out(k: NamedGen&, hidden: const f32[:], out: f32[>..]&) {
    let head = kt(k, "a.gen.code.head.weight");
    let n_embd = ggml::ne(head, 0);
    let n_rows = hidden.len / n_embd;
    var gg = gen_graph_new();
    let ctx = gg.ctx;
    let inp = ggml::new_tensor_2d(ctx, ggml::TYPE_F32, n_embd, n_rows);
    ggml::set_name(inp, "inp_feats");
    ggml::set_input(inp);
    let cur = ggml::mul_mat(ctx, ggml::reshape_2d(ctx, head, n_embd, RVB_N_CB * RVB_N_CODES), inp);
    ggml::set_output(cur);
    ggml::build_forward_expand(gg.gf, cur);
    kokoro_alloc(k, gg);
    ggml::backend_set_f32(inp, hidden);
    kokoro_compute(k, gg);
    var v: f32[>..] = [];
    kokoro_get(cur, v);
    out.append(v);
    ggml::free(gg.ctx);
}

// SnakeBeta, alpha and beta folded at conversion: x + beta * sin(alpha * x)^2; x [T, C]
fn rvb_snake(k: NamedGen&, gg: GG&, x: ggml::Tensor, p: const u8[:]) -> ggml::Tensor {
    let ctx = gg.ctx;
    let alpha = kt(k, str(p, ".alpha"));
    let beta = kt(k, str(p, ".beta"));
    let a = ggml::reshape_2d(ctx, alpha, 1, ggml::ne(alpha, 0));
    let b = ggml::reshape_2d(ctx, beta, 1, ggml::ne(beta, 0));
    // the reshapes first, so that the rest lands as consecutive nodes the backends fuse
    ggml::build_forward_expand(gg.gf, a);
    ggml::build_forward_expand(gg.gf, b);
    let y = ggml::sqr(ctx, ggml::sin(ctx, ggml::mul(ctx, x, a)));
    return ggml::add(ctx, x, ggml::mul(ctx, y, b));
}

// a convolution of stride 1 and the same length, x [T, IC], w [K, IC, OC]:
// [T, OC], its im2col in F32 (the reference's decoders run in FP32)
fn rvb_conv1d(gg: GG&, x: ggml::Tensor, w: ggml::Tensor, b: ggml::Tensor, dilation: i64) -> ggml::Tensor {
    let ctx = gg.ctx;
    let padding = (ggml::ne(w, 0) - 1) / 2 * dilation;
    let col = ggml::im2col(ctx, w, x, 1, 0, padding as i32, 0, dilation as i32, 0, false, ggml::TYPE_F32);
    var y = ggml::mul_mat(ctx, ggml::reshape_2d(ctx, col, ggml::ne(col, 0), ggml::ne(col, 1) * ggml::ne(col, 2)),
                          ggml::reshape_2d(ctx, w, ggml::ne(w, 0) * ggml::ne(w, 1), ggml::ne(w, 2)));
    if b.p != 0 { y = ggml::add(ctx, y, ggml::reshape_2d(ctx, b, 1, ggml::ne(b, 0))); }
    return y;
}

// build_snake_vae: the DAC decoder, x [T, n_latent] -> [T * hop, 1]; a
// transposed convolution of odd stride crops one sample less on the right
// (output_padding, Higgs Audio v2's)
fn rvb_snake_vae(k: NamedGen&, gg: GG&, x_in: ggml::Tensor) -> ggml::Tensor {
    let ctx = gg.ctx;
    let dilations: i64[3] = [1, 3, 9];
    var x = x_in;
    if kt_has(k, "a.gen.vae.in_proj.weight") {
        let b = if kt_has(k, "a.gen.vae.in_proj.bias") { kt(k, "a.gen.vae.in_proj.bias") } else { ggml::NONE };
        x = rvb_conv1d(gg, x, kt(k, "a.gen.vae.in_proj.weight"), b, 1);
    }
    x = rvb_conv1d(gg, x, kt(k, "a.gen.vae.conv_in.weight"), kt(k, "a.gen.vae.conv_in.bias"), 1);
    var ib = 0;
    while kt_has(k, str("a.gen.vae.blk.", ib, ".up.weight")) {
        let p = str("a.gen.vae.blk.", ib);
        let up_w = kt(k, str(p, ".up.weight"));
        let kk = ggml::ne(up_w, 0);
        let oc = ggml::ne(up_w, 1);
        let stride = kk / 2;
        let padding = (stride + 1) / 2;
        x = rvb_snake(k, gg, x, str(p, ".snake"));
        // ConvTranspose1d as a product and col2im; up_w [K, OC, IC]
        let w2 = ggml::cont(ctx, ggml::transpose(ctx, ggml::reshape_2d(ctx, up_w, kk * oc, ggml::ne(up_w, 2))));
        let col = ggml::mul_mat(ctx, w2, ggml::cont(ctx, ggml::transpose(ctx, x)));
        if stride % 2 == 1 {
            let t = ggml::ne(x, 0);
            x = ggml::col2im_1d(ctx, col, stride as i32, oc as i32, 0);
            x = ggml::cont(ctx, ggml::view_2d(ctx, x, t * stride, oc, ggml::nb(x, 1), padding * ggml::nb(x, 0)));
        } else {
            x = ggml::col2im_1d(ctx, col, stride as i32, oc as i32, padding as i32);
        }
        let up_b = kt(k, str(p, ".up.bias"));
        x = ggml::add(ctx, x, ggml::reshape_2d(ctx, up_b, 1, ggml::ne(up_b, 0)));
        for ir in 3 {
            let q = str(p, ".res.", ir);
            var h = rvb_snake(k, gg, x, str(q, ".snake1"));
            h = rvb_conv1d(gg, h, kt(k, str(q, ".conv1.weight")), kt(k, str(q, ".conv1.bias")), dilations[ir]);
            h = rvb_snake(k, gg, h, str(q, ".snake2"));
            h = rvb_conv1d(gg, h, kt(k, str(q, ".conv2.weight")), kt(k, str(q, ".conv2.bias")), 1);
            x = ggml::add(ctx, x, h);
        }
        ib++;
    }
    x = rvb_snake(k, gg, x, "a.gen.vae.post_snake");
    let ob = if kt_has(k, "a.gen.vae.conv_out.bias") { kt(k, "a.gen.vae.conv_out.bias") } else { ggml::NONE };
    return rvb_conv1d(gg, x, kt(k, "a.gen.vae.conv_out.weight"), ob, 1);
}

// GEN_WAV: at most 96 frames of codes through the RVQ (its out_proj and fc2
// folded into rvq_w) and the decoder, their samples into out
fn rvb_gen_wav(k: NamedGen&, codes: const i32[:], out: f32[>..]&) {
    let n_rows = codes.len / RVB_N_CB;
    var gg = gen_graph_new();
    let ctx = gg.ctx;
    let ids = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, RVB_N_CB * n_rows);
    ggml::set_name(ids, "inp_codes");
    ggml::set_input(ids);
    var x = rvb_sum_codebooks(gg, ggml::get_rows(ctx, kt(k, "a.gen.rvq.weight"), ids), n_rows);
    x = ggml::add(ctx, x, kt(k, "a.gen.rvq.bias"));
    x = ggml::cont(ctx, ggml::transpose(ctx, x));
    x = rvb_snake_vae(k, gg, x);
    x = ggml::reshape_1d(ctx, x, ggml::nelements(x));
    ggml::set_output(x);
    ggml::build_forward_expand(gg.gf, x);
    kokoro_alloc(k, gg);
    // only the code tables have a mask entry
    rvb_set_codes(ids, codes, RVB_MASK as i32);
    kokoro_compute(k, gg);
    kokoro_get(x, out);
    ggml::free(gg.ctx);
}

//
// the pipeline (reverb_gen_audio_pipeline)
//

// The generation's state.
var rvb_seq: i64 = 0;
var rvb_n_steps: i64 = 8;                  // the main passes (flow_steps)
var rvb_seed: u32 = 0;
var rvb_rng = sampler::Mt19937 { mt: [0; 624], index: 624 };
var rvb_ids: i32[>..] = [];               // the pieces' prompt text, one after another
var rvb_id_ends: i64[>..] = [];
var rvb_frames: i64[>..] = [];            // each piece's frames
var rvb_codes: i32[>..] = [];             // the pieces' codes [n_frames, 8], one after another
var rvb_ref_rows: f32[>..] = [];          // the backbone rows of the voice's frames
var rvb_n_ref: i64 = 0;
var rvb_i_piece: i64 = 0;
var rvb_i_pass: i64 = 0;                  // 0 the prompt, then the main passes, then the two polish ones
var rvb_tokens: i32[>..] = [];            // [n_frames, 8], the piece being sampled
var rvb_polish_first: f32[>..] = [];      // the log-probs of the first polish pass
var rvb_pcm: f32[>..] = [];

fn rvb_piece_ids(i: i64) -> const i32[:] {
    let s = if i == 0 { 0 } else { rvb_id_ends[i - 1] };
    return rvb_ids[s..rvb_id_ends[i]];
}

fn rvb_tokenize(text: const u8[:], special: bool = false) -> i32[>..] {
    var ids: i32[>..] = [];
    vocab::tokenize(text, false, special, ids);
    return ids;
}

fn rvb_detokenize(ids: const i32[:]) -> u8[>..] {
    var out: u8[>..] = [];
    var piece: u8[>..] = [];
    for id in ids {
        piece.clear();
        vocab::token_to_piece(id, piece, 0, true);
        out.append(piece);
    }
    return out;
}

fn rvb_is_space(c: u8) -> bool { c == ' ' || (c >= 9 && c <= 13) }

// clean_text: prepare_text() without the verbalizer: no brackets, single spaces
fn rvb_clean_text(text: const u8[:]) -> u8[>..] {
    var out: u8[>..] = [];
    for c in text {
        if c == '(' || c == ')' || c == '[' || c == ']' || c == '{' || c == '}' { continue; }
        let space = rvb_is_space(c);
        if space && (out.len == 0 || out[out.len - 1] == ' ') { continue; }
        out.push(if space { ' ' } else { c });
    }
    while out.len > 0 && out[out.len - 1] == ' ' { out.pop(); }
    return out;
}

fn rvb_is_punct_ascii(c: u32) -> bool { (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126) }

// text_weight: the spoken weight by unicode category (estimate_frames() of
// the reference), the categories approximated for its 7 languages
fn rvb_text_weight(text: const u8[:]) -> f32 {
    var w: f32 = 0.0;
    var i = 0;
    while i < text.len {
        let c0 = text[i] as u32;
        let n = if c0 < 0x80 { 1 } else if c0 < 0xE0 { 2 } else if c0 < 0xF0 { 3 } else { 4 };
        var cp: u32 = if n == 1 { c0 } else { c0 & (0xFF >> (n + 1)) };
        var j = 1;
        while j < n && i + j < text.len {
            cp = (cp << 6) | ((text[i + j] as u32) & 0x3F);
            j++;
        }
        i += n;
        let sep = cp == 0x20 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
                  cp == 0x202F || cp == 0x205F || cp == 0x3000;
        let mark = (cp >= 0x300 && cp <= 0x36F) || (cp >= 0x1AB0 && cp <= 0x1AFF) || (cp >= 0x1DC0 && cp <= 0x1DFF) ||
                   (cp >= 0x20D0 && cp <= 0x20FF) || (cp >= 0xFE20 && cp <= 0xFE2F);
        let digit = (cp >= '0' && cp <= '9') || cp == 0xB2 || cp == 0xB3 || cp == 0xB9 || (cp >= 0xBC && cp <= 0xBE) ||
                    (cp >= 0x2070 && cp <= 0x2089) || (cp >= 0x2150 && cp <= 0x218B) || (cp >= 0x2460 && cp <= 0x24FF);
        let punct = (cp < 0x80 && rvb_is_punct_ascii(cp)) ||
                    (cp >= 0xA1 && cp <= 0xBF && cp != 0xAA && cp != 0xAD && cp != 0xB5 && cp != 0xBA && !digit) ||
                    cp == 0xD7 || cp == 0xF7 || (cp >= 0x2010 && cp <= 0x2027) || (cp >= 0x2030 && cp <= 0x205E) ||
                    (cp >= 0x20A0 && cp <= 0x20CF) || (cp >= 0x2190 && cp <= 0x23FF);
        w += if sep { 0.2 } else if mark { 0.0 } else if digit { 3.5 } else if punct { 0.5 } else { 1.0 };
    }
    return w;
}

// estimate_frames: the text's weight at the voice's speaking rate
fn rvb_estimate_frames(text: const u8[:], ref_text: const u8[:], ref_frames: i64) -> i64 {
    let rate: f32 = rvb_text_weight(ref_text) / ref_frames as f32;
    var frames: f64 = (rvb_text_weight(text) / rate) as f64;
    if frames < 50.0 { frames = 50.0 * cbrt(frames / 50.0); }
    return max(1, frames as i64);
}

// split_text: the whole text, or pieces of about 375 frames cut at sentence
// ends (a long sentence stays whole); appended to out, ends[] after each
fn rvb_split_text(text: const u8[:], ref_text: const u8[:], ref_frames: i64, longest: i64, piece: i64, out: u8[>..]&, ends: i64[>..]&) {
    if rvb_estimate_frames(text, ref_text, ref_frames) <= longest {
        out.append(text);
        ends.push(out.len);
        return;
    }
    var sentences: u8[>..] = [];
    var sent_ends: i64[>..] = [];
    var start = 0;
    for ch, i in text {
        if (ch == '.' || ch == '!' || ch == '?') && i + 1 < text.len && text[i + 1] == ' ' {
            sentences.append(text[start..i + 1]);
            sent_ends.push(sentences.len);
            start = i + 2;
        }
    }
    sentences.append(text[start..]);
    sent_ends.push(sentences.len);
    var last: u8[>..] = [];
    for e, i in sent_ends {
        let s = sentences[(if i == 0 { 0 } else { sent_ends[i - 1] })..e];
        if ends.len > 0 {
            let p0 = if ends.len == 1 { 0 } else { ends[ends.len - 2] };
            last.clear();
            last.append(out[p0..]);
            last.push(' ');
            last.append(s);
            if rvb_estimate_frames(last, ref_text, ref_frames) <= piece {
                out.push(' ');
                out.append(s);
                ends[ends.len - 1] = out.len;
                continue;
            }
        }
        out.append(s);
        ends.push(out.len);
    }
}

// the languages it speaks (set_input), a name of --tts-lang's given as its code
fn rvb_lang_code(lang_in: const u8[:]) -> const u8[:] {
    let codes = ["zh", "en", "de", "it", "pt", "es", "ja", "ko", "fr", "ru"];
    let names = ["chinese", "english", "german", "italian", "portuguese", "spanish", "japanese", "korean", "french", "russian"];
    let lang = if lang_in.len > 0 { lang_in } else { "en" };
    for name, i in names { if name == lang { return codes[i]; } }
    return lang;
}

// set_input: the voice's frames, transcript and speaking time; the text
// cleaned and cut in pieces, each with its prompt and its frames estimated;
// speed divides them, steps < 1 keeps the 8 main passes. False (with
// llama.cpp's message) if it cannot be spoken.
fn rvb_set_input(k: NamedGen&, c: context::Context&, m: model::Model&, text_in: const u8[:], voice: const u8[:], lang_in: const u8[:],
                 seed: u32, speed: f32, seq: i64 = 0, steps: i64 = 0) -> bool {
    rvb_seq = seq;
    rvb_n_steps = if steps > 0 { steps } else { RVB_N_STEPS };
    rvb_seed = sampler::rng_seed(seed);
    rvb_ids.clear();
    rvb_id_ends.clear();
    rvb_frames.clear();
    rvb_codes.clear();
    rvb_pcm.clear();
    rvb_i_piece = 0;
    rvb_i_pass = 0;
    let lang = rvb_lang_code(lang_in);
    let langs = ["de", "en", "es", "fr", "it", "pl", "pt"];
    var known = false;
    for l in langs { if l == lang { known = true; } }
    if !known {
        write_stderr(str("mtmd_helper_gen_audio: reverb speaks de, en, es, fr, it, pl and pt, \"", lang, "\" gives unpredictable output\n"));
    }
    // the voice: its frames' rows, its transcript's ids and its speaking time in frames
    guard voice.len > 0 else {
        write_stderr("mtmd_helper_gen_audio: reverb needs a voice or a speaker clip with its transcript\n");
        return false;
    }
    let idsf = kokoro_read_any(k, str("voice.", voice, ".text"));
    let speech = kokoro_read_any(k, str("voice.", voice, ".speech"));
    if idsf.len == 0 || speech.len != 1 {
        write_stderr(str("mtmd_helper_gen_audio: incomplete voice \"", voice, "\"\n"));
        return false;
    }
    let n_vocab = vocab::n_tokens();
    var ref_ids: i32[>..] = [];
    for id in idsf {
        if !(id >= 0.0 && id < n_vocab as f32) {
            write_stderr(str("mtmd_helper_gen_audio: invalid transcript of voice \"", voice, "\"\n"));
            return false;
        }
        ref_ids.push(id as i32);
    }
    let sp = speech[0];
    let n_speech = if sp == sp && sp - sp == 0.0 { sp as i64 } else { 0 };
    rvb_ref_rows = kokoro_read_any(k, str("voice.", voice));
    let n_embd = m.hp.n_embd as i64;
    rvb_n_ref = rvb_ref_rows.len / n_embd;
    if rvb_n_ref == 0 || ref_ids.len == 0 {
        write_stderr("mtmd_helper_gen_audio: empty reference\n");
        return false;
    }
    let pace = max(1, min(if n_speech > 0 { n_speech } else { rvb_n_ref }, rvb_n_ref));
    // non-causal: the prompt and the target each fit in one ubatch
    let n_max = min(c.n_ubatch, c.n_ctx_seq / 2);
    let head_ids = rvb_tokenize(str("<|denoise|><|lang_start|>", lang, "<|lang_end|><|instruct_start|>None<|instruct_end|><|text_start|>"), true);
    let text_end = find_special_token("<|text_end|>");
    let ref_text = rvb_detokenize(ref_ids);
    let text = rvb_clean_text(text_in);
    if text.len == 0 {
        write_stderr("mtmd_helper_gen_audio: empty prompt\n");
        return false;
    }
    let longest = min(RVB_LONGEST, n_max);
    let shortest = min(RVB_PIECE, n_max);
    var parts: u8[>..] = [];
    var part_ends: i64[>..] = [];
    rvb_split_text(text, ref_text, pace, longest, shortest, parts, part_ends);
    for e, i in part_ends {
        let part = parts[(if i == 0 { 0 } else { part_ends[i - 1] })..e];
        let n0 = rvb_ids.len;
        rvb_ids.append(head_ids);
        rvb_ids.append(ref_ids);
        rvb_ids.append(rvb_tokenize(str(" ", part)));
        rvb_ids.push(text_end);
        rvb_id_ends.push(rvb_ids.len);
        let est = rvb_estimate_frames(part, ref_text, pace) as f32 / speed;
        var n_frames = max(1, rvb_rint(est) as i64);
        if n_frames > n_max {
            write_stderr(str("mtmd_helper_gen_audio: a sentence needs ", n_frames, " frames, cut to ", n_max, " (n_ubatch)\n"));
            n_frames = n_max;
        }
        let n_rows = rvb_ids.len - n0 + rvb_n_ref;
        if n_rows > n_max {
            write_stderr(str("mtmd_helper_gen_audio: the prompt (", n_rows, " rows) does not fit in n_ubatch (", n_max,
                             "), use a shorter reference or a larger -ub\n"));
            return false;
        }
        rvb_frames.push(n_frames);
    }
    return true;
}

// nearbyint of a float: to the nearest, ties to even
fn rvb_rint(x: f32) -> f32 {
    let f = floor(x);
    let d = x - f;
    if d > 0.5 || (d == 0.5 && f - 2.0 * floor(f / 2.0) != 0.0) { return f + 1.0; }
    return f;
}

fn rvb_argmax(x: const f32[:]) -> i64 {
    var best = 0;
    for v, i in x { if v > x[best] { best = i; } }
    return best;
}

// decode_prompt: the sequence cleared, the piece's text and the voice's frames
fn rvb_decode_prompt(c: context::Context&, m: model::Model&, ids: const i32[:], logits: f32[>..]&) {
    context::seq_rm(c, rvb_seq, 0, -1);
    let n_embd = m.hp.n_embd as i64;
    let n = ids.len + rvb_n_ref;
    var toks: i32[>..] = [];
    var rows: f32[>..] = [];
    var is_embd: bool[>..] = [];
    var pos: i64[>..] = [];
    rows.resize(ids.len * n_embd, 0.0);
    for t, i in ids {
        toks.push(t);
        is_embd.push(false);
        pos.push(i);
    }
    rows.append(rvb_ref_rows);
    for i in rvb_n_ref {
        toks.push(0);
        is_embd.push(true);
        pos.push(ids.len + i);
    }
    context::decode_mixed(c, m, toks, rows, is_embd, pos, rvb_seq, logits, false);
    guard n == pos.len else { abort("reverb: prompt rows"); }
}

// run_pass: one pass over the piece's frames: their rows after the prompt,
// the hidden states through the heads; log-probs [n_frames, 8, 1024]
fn rvb_run_pass(k: NamedGen&, c: context::Context&, m: model::Model&, n_ids: i64, n: i64, lp: f32[>..]&, logits: f32[>..]&) {
    let n_embd = m.hp.n_embd as i64;
    var rows: f32[>..] = [];
    var at = 0;
    while at < n {
        let e = min(at + RVB_N_ROWS_MAX, n);
        rvb_latent_in(k, rvb_tokens[at * RVB_N_CB..e * RVB_N_CB], rows);
        at = e;
    }
    let pos0 = n_ids + rvb_n_ref;
    var pos: i64[>..] = [];
    for i in n { pos.push(pos0 + i); }
    var toks: i32[>..] = [];
    var all_embd: bool[>..] = [];
    toks.resize(n, 0);
    all_embd.resize(n, true);
    context::decode_mixed(c, m, toks, rows, all_embd, pos, rvb_seq, logits, false, true);
    var hidden: f32[>..] = [];
    hidden.append(context::embd_out[context::embd_out.len - n * n_embd..]);
    // the target's cells dropped: the next pass sees the prompt only
    context::seq_rm(c, rvb_seq, pos0, -1);
    var x: f32[>..] = [];
    at = 0;
    while at < n {
        let e = min(at + RVB_N_ROWS_MAX, n);
        rvb_latent_out(k, hidden[at * n_embd..e * n_embd], x);
        at = e;
    }
    // log_softmax over the 1025 entries, the mask never a prediction
    lp.clear();
    lp.resize(n * RVB_N_CB * RVB_N_CODE, 0.0);
    for r in n * RVB_N_CB {
        let row = x[r * RVB_N_CODES..(r + 1) * RVB_N_CODES];
        var mx = row[0];
        for v in row { if v > mx { mx = v; } }
        var sum: f64 = 0.0;
        for v in row { sum += exp((v - mx) as f64); }
        let lse = mx + log(sum) as f32;
        for kk in RVB_N_CODE { lp[r * RVB_N_CODE + kk] = row[kk] - lse; }
    }
}

// main_pass: the most confident codes of codebooks 0-1 committed (with
// gumbel noise), the doubted ones masked again
fn rvb_main_pass(k: NamedGen&, c: context::Context&, m: model::Model&, n_ids: i64, n: i64, step: i64, logits: f32[>..]&) {
    var lp: f32[>..] = [];
    rvb_run_pass(k, c, m, n_ids, n, lp, logits);
    let last = step == rvb_n_steps - 1;
    fn t_at(i: i64) -> f64 {
        let u = i as f64 / rvb_n_steps as f64;
        return RVB_T_SHIFT * u / (1.0 - (1.0 - RVB_T_SHIFT) * u);
    }
    // the slots codebook-major, as the reference's: s = c * n + f
    var pred: i32[>..] = [];
    var conf: f32[>..] = [];
    var masked: i64[>..] = [];
    var revealed: i64[>..] = [];
    pred.resize(2 * n, 0);
    conf.resize(2 * n, 0.0);
    for cb in 2 {
        for f in n {
            let off = (f * RVB_N_CB + cb) * RVB_N_CODE;
            let s = cb * n + f;
            let a = rvb_argmax(lp[off..off + RVB_N_CODE]);
            pred[s] = a as i32;
            conf[s] = lp[off + a];
            if rvb_tokens[f * RVB_N_CB + cb] == RVB_MASK { masked.push(s); } else { revealed.push(s); }
        }
    }
    let left = masked.len;
    let quota = ceil(2.0 * n as f64 * (t_at(step + 1) - t_at(step))) as i64;
    let kk = if last { left } else { min(left, quota) };
    // noise for every slot, in the reference's order
    var score: f32[>..] = [];
    for s in 2 * n {
        let g = -log(-log(sampler::uniform_f32(rvb_rng) as f64 + 1e-10) + 1e-10);
        let sc: f32 = (conf[s] - RVB_CB_PENALTY * (s / n) as f32) / RVB_POS_TEMP;
        score.push((sc as f64 + g) as f32);
    }
    var order: i64[>..] = [];
    order.append(masked);
    stable_sort(order) { a, b => score[a] > score[b] };
    var updated: i32[>..] = [];
    for s in 2 * n { updated.push(rvb_tokens[(s % n) * RVB_N_CB + s / n]); }
    for i in kk { updated[order[i]] = pred[order[i]]; }
    if !last {
        // the least likely held codes masked again, a quarter of the new commits
        let count = min(rvb_rint(RVB_REMASK * kk as f32) as i64, revealed.len);
        var doubt: i64[>..] = [];
        doubt.append(revealed);
        fn likely(s: i64) -> f32 {
            let t = rvb_tokens[(s % n) * RVB_N_CB + s / n];
            return lp[((s % n) * RVB_N_CB + s / n) * RVB_N_CODE + min(t, (RVB_N_CODE - 1) as i32)];
        }
        stable_sort(doubt) { a, b => likely(a) < likely(b) };
        for i in count { updated[doubt[i]] = RVB_MASK as i32; }
    }
    for s in 2 * n { rvb_tokens[(s % n) * RVB_N_CB + s / n] = updated[s]; }
}

// step_prompt: one unit of the work, the prompt of a piece or a pass over
// it; the units left.
fn rvb_step_prompt(k: NamedGen&, c: context::Context&, m: model::Model&, logits: f32[>..]&) -> i64 {
    let n_units = rvb_n_steps + 3;      // the prompt, the main passes, two polish passes
    let n_pieces = rvb_frames.len;
    guard rvb_i_piece < n_pieces else { return 0; }
    let ids = rvb_piece_ids(rvb_i_piece);
    let n = rvb_frames[rvb_i_piece];
    if rvb_i_pass == 0 {
        rvb_decode_prompt(c, m, ids, logits);
        rvb_tokens.clear();
        rvb_tokens.resize(n * RVB_N_CB, RVB_MASK as i32);
        sampler::mt_seed(rvb_rng, ((rvb_seed as u64 + rvb_i_piece as u64) & 0xFFFFFFFF) as! u32);
    } else if rvb_i_pass <= rvb_n_steps {
        rvb_main_pass(k, c, m, ids.len, n, rvb_i_pass - 1, logits);
    } else if rvb_i_pass == rvb_n_steps + 1 {
        // codebooks 2-3, the log-probs of 4-7 kept for the guidance
        rvb_run_pass(k, c, m, ids.len, n, rvb_polish_first, logits);
        for f in n {
            for cb in 2..4 {
                let off = (f * RVB_N_CB + cb) * RVB_N_CODE;
                rvb_tokens[f * RVB_N_CB + cb] = rvb_argmax(rvb_polish_first[off..off + RVB_N_CODE]) as i32;
            }
        }
    } else {
        // codebooks 4-7: second + guidance * (second - first)
        var second: f32[>..] = [];
        rvb_run_pass(k, c, m, ids.len, n, second, logits);
        var x: f32[>..] = [];
        x.resize(RVB_N_CODE, 0.0);
        for f in n {
            for cb in 4..RVB_N_CB {
                let off = (f * RVB_N_CB + cb) * RVB_N_CODE;
                for kk in RVB_N_CODE { x[kk] = second[off + kk] + RVB_GUIDANCE * (second[off + kk] - rvb_polish_first[off + kk]); }
                rvb_tokens[f * RVB_N_CB + cb] = rvb_argmax(x) as i32;
            }
        }
        rvb_codes.append(rvb_tokens);
        rvb_polish_first.clear();
    }
    rvb_i_pass++;
    if rvb_i_pass == n_units {
        rvb_i_pass = 0;
        rvb_i_piece++;
    }
    return (n_pieces - rvb_i_piece) * n_units - rvb_i_pass;
}

// levels: the dBFS of each window of x
fn rvb_levels(x: const f32[:], window: i64, scl: f64 = 1.0) -> f32[>..] {
    var out: f32[>..] = [];
    for w in x.len / window {
        var sum: f64 = 0.0;
        for i in window {
            let v = x[w * window + i] as f64 * scl;
            sum += v * v;
        }
        out.push((20.0 * log10(sqrt(sum / window as f64) + 1e-10)) as f32);
    }
    return out;
}

// trim_silence: 0.1 s of the silent edges kept; a lone sound of 120 ms or
// less at an edge is a codec burst
fn rvb_trim_silence(x: const f32[:], out: f32[>..]&) {
    let window = RVB_SAMPLE_RATE / 100;
    let level = rvb_levels(x, window);
    // the [first, last] loud windows of each sound, split by more than 200 ms of silence
    var firsts: i64[>..] = [];
    var lasts: i64[>..] = [];
    for lv, w in level {
        if lv < RVB_SILENCE_DB { continue; }
        if lasts.len > 0 && w - lasts[lasts.len - 1] <= 20 {
            lasts[lasts.len - 1] = w;
        } else {
            firsts.push(w);
            lasts.push(w);
        }
    }
    if firsts.len == 0 {
        out.append(x);
        return;
    }
    fn loud_windows(i: i64) -> i64 {
        var n = 0;
        for w in firsts[i]..lasts[i] + 1 { if level[w] >= RVB_SILENCE_DB { n++; } }
        return n;
    }
    var lo = 0;
    var hi = firsts.len - 1;
    if hi > lo && loud_windows(lo) <= 12 { lo++; }
    if hi > lo && loud_windows(hi) <= 12 { hi--; }
    let a = max(firsts[lo] - 10, 0) * window;
    let b = min(lasts[hi] + 1 + 10, level.len) * window;
    out.append(x[a..b]);
}

// decode_audio: each piece in tiles with context, its end cut and its silences trimmed
fn rvb_decode_audio(k: NamedGen&) {
    let hop = RVB_HOP;
    var at = 0;
    for n in rvb_frames {
        let codes = rvb_codes[at * RVB_N_CB..(at + n) * RVB_N_CB];
        var take: f32[>..] = [];
        var a = 0;
        while a < n {
            let lo = max(0, a - RVB_WAV_CTX);
            let hi = min(n, a + RVB_WAV_CORE + RVB_WAV_CTX);
            let n_core = min(RVB_WAV_CORE, n - a);
            var audio: f32[>..] = [];
            rvb_gen_wav(k, codes[lo * RVB_N_CB..hi * RVB_N_CB], audio);
            guard audio.len == (hi - lo) * hop else { abort("mtmd_helper_gen_audio: reverb codec decode failed"); }
            let off = (a - lo) * hop;
            take.append(audio[off..off + n_core * hop]);
            a += RVB_WAV_CORE;
        }
        let cut = min(take.len, (RVB_END_CUT * RVB_SAMPLE_RATE as f32) as i64);
        take.resize(take.len - cut, 0.0);
        rvb_trim_silence(take, rvb_pcm);
        at += n;
    }
}
