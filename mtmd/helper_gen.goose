// Speech from a text model and its mmproj's generator, as mtmd-helper's
// audio generation does it: so far LFM3-Audio's text to speech. The prompt
// (from the model's "tts" template) through the text model; then, frame
// after frame, a MaskGIT pass of the depthformer over the 12 codebooks from
// the text model's hidden state, the codes' embedding fed back to it, and
// the codes through the codec decoder into samples, until the end-of-audio
// code. The text model's context computes embeddings (every token output).
// port-of: tools/mtmd/mtmd-helper-gen.cpp (the WAV writer, lfm3a_gen_audio_pipeline's text to speech)
import std;
import math;
import llama from "../llama";
import llama.vocab;
import llama.model;
import llama.context;
import llama.sampler;
import .gen_audio;
namespace mtmd;

// checked by the converter
let LFM3A_N_CB = 12;
let LFM3A_SCHEDULE = [4, 4, 4];          // codebooks revealed per depthformer pass

// The pipeline's state for one generation (lfm3a_gen_audio_pipeline).
var gen_seq_id: i64 = 0;
var gen_pos: i64 = 0;
var gen_prompt_tokens: i32[>..] = [];
var gen_prompt_pos: i64 = 0;
var gen_temp: f32 = 0.0;
var gen_top_k: i64 = 0;
var gen_rep_penalty: f32 = 1.0;
var gen_rep_window: i64 = 0;
var gen_rng = sampler::Mt19937 { .. };
var gen_hist: i32[>..] = [];             // the frames' codes so far, frame after frame
var gen_pcm: f32[>..] = [];
var gen_pending_tail = false;            // the ISTFT holds back the overlap of the last frame
var gen_h_state: f32[>..] = [];          // the text model's last hidden state

// find_special_token: the first token whose text is piece.
fn find_special_token(piece: const u8[:]) -> i32 {
    for t in vocab::n_tokens() {
        if vocab::token_text(t) == piece { return t as i32; }
    }
    return vocab::TOKEN_NULL;
}

// set_input: the prompt rendered by the caller, tokenized; temp < 0 keeps the
// model's. False (with llama.cpp's message) if it cannot be spoken.
fn gen_set_input(g: GenAudio&, prompt: const u8[:], seed: u32, temp: f32, seq_id: i64) -> bool {
    gen_seq_id = seq_id;
    gen_pos = 0;
    gen_prompt_tokens.clear();
    gen_prompt_pos = 0;
    gen_hist.clear();
    gen_pcm.clear();
    gen_pending_tail = false;
    gen_state_reset(g);
    vocab::tokenize(prompt, false, true, gen_prompt_tokens);
    if gen_prompt_tokens.len == 0 {
        write_stderr("mtmd_helper_gen_audio: tokenization failed\n");
        return false;
    }
    let tok_audio_start = find_special_token("<|audio_start|>");
    let tok_mixed_start = find_special_token("<|mixed_start|>");
    let tok_text_end = find_special_token("<|text_end|>");
    let tok_im_end = find_special_token("<|im_end|>");
    if tok_audio_start == vocab::TOKEN_NULL || tok_mixed_start == vocab::TOKEN_NULL ||
       tok_text_end == vocab::TOKEN_NULL || tok_im_end == vocab::TOKEN_NULL {
        write_stderr("mtmd_helper_gen_audio: missing LFM3-Audio control tokens in vocab\n");
        return false;
    }
    // the last prompt token picks the mode: speech only, from the "tts" template
    if gen_prompt_tokens[gen_prompt_tokens.len - 1] != tok_audio_start {
        write_stderr("mtmd_helper_gen_audio: the prompt must come from the \"tts\" chat template of the model\n");
        return false;
    }
    // the model's sampling, the caller can only override the temperature
    gen_temp = if temp >= 0.0 { temp } else { g.temp };
    gen_top_k = g.top_k;
    gen_rep_penalty = g.penalty_repeat;
    gen_rep_window = g.penalty_last_n;
    sampler::mt_seed(gen_rng, sampler::rng_seed(seed));
    return true;
}

// step_prompt: at most n_batch prompt tokens decoded, the last one's logits
// into logits; the tokens left (0: done).
fn gen_step_prompt(c: context::Context&, m: model::Model&, n_batch: i64, logits: f32[>..]&) -> i64 {
    let n_prompt = gen_prompt_tokens.len;
    guard gen_prompt_pos < n_prompt else { return 0; }
    let n = min(n_batch, n_prompt - gen_prompt_pos);
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    for i in n { pos.push(gen_pos + i); seqs.push(1 << gen_seq_id); }
    let last = gen_prompt_pos + n == n_prompt;
    // a chunk before the last asks for no logits: decode_seqs then gives the last token's, unused
    var outs: i32[>..] = [];
    if last { outs.push((n - 1) as i32); }
    context::decode_seqs(c, m, gen_prompt_tokens[gen_prompt_pos..gen_prompt_pos + n], pos, seqs, logits, outs, c.n_ubatch);
    gen_pos += n;
    gen_prompt_pos += n;
    if last { gen_keep_h_state(m); }
    return n_prompt - gen_prompt_pos;
}

// The last output's hidden state (llama_get_embeddings_ith(-1)).
fn gen_keep_h_state(m: model::Model&) {
    let n_embd = m.hp.n_embd as i64;
    gen_h_state.clear();
    gen_h_state.append(context::embd_out[context::embd_out.len - n_embd..]);
}

// step_gen in audio: a frame of codes sampled from the hidden state, its
// embedding fed back (the new hidden state, and logits); false at the
// end-of-audio frame, which ends the generation.
fn gen_step_frame(g: GenAudio&, c: context::Context&, m: model::Model&, logits: f32[>..]&) -> bool {
    var codes: i32[>..] = [];
    var fb: f32[>..] = [];
    let is_eos = sample_frame(g, codes, fb);
    guard !is_eos else { return false; }
    gen_hist.append(codes);
    gen_wav(g, codes, gen_pcm);
    gen_pending_tail = true;
    let pos: i64[..1] = [gen_pos];
    context::decode_embd(c, m, fb, pos[..], gen_seq_id, logits, c.n_ubatch);
    gen_pos += 1;
    gen_keep_h_state(m);
    return true;
}

// sample_frame: the codebooks revealed in a random order, by the schedule;
// codes gets them, fb their feedback embedding. True at the end of audio
// (the last code of any codebook), whose embedding is not built.
fn sample_frame(g: GenAudio&, codes: i32[>..]&, fb: f32[>..]&) -> bool {
    var order: i64[>..] = [];
    for i in LFM3A_N_CB { order.push(i); }
    shuffle(order, gen_rng);
    codes.clear();
    codes.resize(LFM3A_N_CB, -1);
    var logits: f32[>..] = [];
    var embd: f32[>..] = [];
    var k = 0;
    for n_pick in LFM3A_SCHEDULE {
        gen_code(g, gen_h_state, codes, logits, embd);
        guard logits.len > 0 && logits.len % LFM3A_N_CB == 0 else { abort("mtmd_helper_gen_audio: depthformer pass failed"); }
        let n_vocab = logits.len / LFM3A_N_CB;
        for _ in n_pick {
            let i = order[k];
            let l = logits[i * n_vocab..(i + 1) * n_vocab];
            apply_rep_penalty(l, i);
            codes[i] = sample_code(l);
            k++;
        }
    }
    // the last code of every codebook ends the audio
    let eos = (logits.len / LFM3A_N_CB - 1) as i32;
    for cd in codes { if cd == eos { return true; } }
    // every code known: only the feedback embedding
    gen_code(g, gen_h_state, codes, logits, fb);
    return false;
}

// CTRL's penalty on the codes codebook cb took in the last rep_window frames.
fn apply_rep_penalty(l: f32[:], cb: i64) {
    guard gen_rep_penalty > 1.0 && gen_rep_window > 0 else { return; }
    let n_vocab = l.len;
    let n_hist = gen_hist.len / LFM3A_N_CB;
    let n_win = min(n_hist, gen_rep_window);
    var seen: bool[>..] = [];
    seen.resize(n_vocab, false);
    for f in n_hist - n_win..n_hist {
        let cd = gen_hist[f * LFM3A_N_CB + cb] as i64;
        if cd >= 0 && cd < n_vocab && !seen[cd] {
            seen[cd] = true;
            l[cd] = if l[cd] > 0.0 { l[cd] / gen_rep_penalty } else { l[cd] * gen_rep_penalty };
        }
    }
}

// sample: argmax at temperature 0; else top-k (the codes scoring at least
// the k-th best, ties included) and a draw from the softmax at temp.
fn sample_code(l: const f32[:]) -> i32 {
    let n_vocab = l.len;
    if gen_temp <= 0.0 {
        var best = 0;
        for v in 1..n_vocab { if l[v] > l[best] { best = v; } }
        return best as i32;
    }
    var lmin: f32 = -1.0 / 0.0;
    if gen_top_k > 0 && gen_top_k < n_vocab {
        var sorted: f32[>..] = [];
        sorted.append(l);
        stable_sort(sorted) { a, b => a > b };
        lmin = sorted[gen_top_k - 1];
    }
    var lmax = l[0];
    for v in 1..n_vocab { if l[v] > lmax { lmax = l[v]; } }
    var prob: f64[>..] = [];
    var sum: f64 = 0.0;
    for v in n_vocab {
        let p: f64 = if l[v] < lmin { 0.0 } else { exp((l[v] - lmax) as f64 / gen_temp) };
        prob.push(p);
        sum += p;
    }
    var r = sampler::uniform_f64(gen_rng) * sum;
    for v in n_vocab {
        r -= prob[v];
        if r <= 0.0 { return v as i32; }
    }
    return (n_vocab - 1) as i32;
}

// std::shuffle with std::mt19937, as libstdc++ does it: positions drawn two
// at a time from one uniform_int_distribution draw.
fn shuffle(a: i64[>..]&, rng: sampler::Mt19937&) {
    let n = a.len;
    guard n > 0 else { return; }
    var i = 1;
    if n % 2 == 0 {
        let j = uniform_int(rng, 2);
        swap_at(a, i, j);
        i++;
    }
    while i != n {
        let range = i + 1;
        let x = uniform_int(rng, range * (range + 1));
        swap_at(a, i, x / (range + 1));
        i++;
        swap_at(a, i, x % (range + 1));
        i++;
    }
}

fn swap_at(a: i64[>..]&, i: i64, j: i64) {
    let t = a[i];
    a[i] = a[j];
    a[j] = t;
}

// uniform_int_distribution{0, n - 1} on a 32-bit generator: Lemire's
// nearly divisionless draw (libstdc++'s _S_nd).
fn uniform_int(rng: sampler::Mt19937&, n: i64) -> i64 {
    let range = n as u64;
    var product: u64 = sampler::mt_next(rng) * range;
    var low = product & 0xFFFFFFFF;
    if low < range {
        let threshold = (0x100000000 - range) % range;
        while low < threshold {
            product = sampler::mt_next(rng) * range;
            low = product & 0xFFFFFFFF;
        }
    }
    return (product >> 32) as i64;
}

// flush: the ISTFT's tail, held back by the last frame's overlap, into gen_pcm.
fn gen_flush(g: GenAudio&) {
    if gen_pending_tail {
        gen_wav(g, [], gen_pcm);
        gen_pending_tail = false;
    }
}

// get_output, not streamed: the ISTFT's tail flushed, the samples as a
// 16-bit mono WAV file into out.
fn gen_output_wav(g: GenAudio&, out: u8[>..]&) -> bool {
    gen_flush(g);
    out.clear();
    return write_wav16(out, gen_pcm, GEN_SAMPLE_RATE);
}

// write_wav16: the RIFF header, then each sample clamped to [-1, 1] and
// rounded to 16 bits; false if the file would be too large for its sizes.
fn write_wav16(out: u8[>..]&, pcm: const f32[:], rate: i64) -> bool {
    guard pcm.len <= (0xFFFFFFFF - 36) / 2 else { return false; }
    let data_sz = pcm.len * 2;
    out.append("RIFF");
    put_u32(out, 36 + data_sz);
    out.append("WAVE");
    out.append("fmt ");
    put_u32(out, 16);
    put_u16(out, 1);              // PCM
    put_u16(out, 1);              // mono
    put_u32(out, rate);
    put_u32(out, rate * 2);
    put_u16(out, 2);
    put_u16(out, 16);
    out.append("data");
    put_u32(out, data_sz);
    for x in pcm {
        // std::max(-1, std::min(1, x)), as they compare
        let hi: f32 = if x < 1.0 { x } else { 1.0 };
        let cl: f32 = if -1.0 < hi { hi } else { -1.0 };
        let s = round(cl * 32767.0) as i64;
        put_u16(out, s & 0xFFFF);
    }
    return true;
}

fn put_u16(out: u8[>..]&, v: i64) {
    out.push((v & 0xFF) as u8);
    out.push(((v >> 8) & 0xFF) as u8);
}

fn put_u32(out: u8[>..]&, v: i64) {
    put_u16(out, v & 0xFFFF);
    put_u16(out, (v >> 16) & 0xFFFF);
}
