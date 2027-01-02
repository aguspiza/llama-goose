// llama.cpp's tools/tts: text to speech with a text model and the audio
// generator of its mmproj, into a WAV file.
//   tts -m backbone.gguf -mm mmproj.gguf -p "text to speak" -o output.wav
// The arguments are llama-tts's (common/arg; -h lists them). So far
// LFM3-Audio's generator (mtmd/gen_audio, mtmd/helper_gen); a speaker file
// is not ported.
// No -c (or -c 0): the model's context, fitted to the memory with -fit on|off, -fitt MiB, -fitc n: common/fit.
// port-of: tools/tts/tts.cpp
import std;
import os;
import exception;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import llama from "../llama";
import platform from "../llama/platform";
import llama.vocab;
import llama.model;
import llama.backend;
import llama.context;
import llama.sampler;
import common from "../common";
import common.jinja;
import common.number;
import common.tts_prompt;
import common.download;
import common.fit;
import common.console;
import common.arg;
import common.cvec;
import common.adapters;
import mtmd from "../mtmd";
import ggml.gguf;

fn fail(msg: const u8[:]) {
    write_stderr(str(msg, "\n"));
    exit(1);
}

// The text to speak: the prompt through the model's "tts" chat template, if it has one
// (with the voice and the language), else the prompt as it is.
fn tts_prompt_of(m: model::Model&, voice: const u8[:]) -> u8[>..] {
    let p = arg::params;
    tts_prompt::load(m.meta);
    var prompt: u8[>..] = [];
    if !tts_prompt::render(p.prompt, p.tts_lang, voice, prompt) { fail(str("failed to prepare the text to speak: ", jinja::err)); }
    if prompt.len == 0 { prompt.append(p.prompt); }
    return prompt;
}

// Soprano (soprano_gen_audio_pipeline): "[STOP] [TEXT]" the text "[START]"
// through the backbone, then a token sampled at each step and fed back, the
// hidden state before it a frame of features, until an end of generation;
// the frames through the mmproj's Vocos into the WAV file.
fn speak_soprano(c: context::Context&, m: model::Model&, n_threads: i32, n_batch: i64, ch: sampler::Chain&) {
    let p = arg::params;
    var k = mtmd::NamedGen { .. };
    mtmd::kokoro_load(k, p.mmproj_path, n_threads, p.mmproj_use_gpu, false);
    let prompt = tts_prompt_of(m, p.tts_voice);
    let text = mtmd::find_special_token("[TEXT]");
    let start = mtmd::find_special_token("[START]");
    let stop = mtmd::find_special_token("[STOP]");
    if text == vocab::TOKEN_NULL || start == vocab::TOKEN_NULL || stop == vocab::TOKEN_NULL {
        write_stderr("mtmd_helper_gen_audio: incompatible soprano vocabulary\n");
        fail("set_input failed");
    }
    var toks: i32[>..] = [];
    vocab::tokenize(prompt, false, false, toks);
    if toks.len == 0 || toks.len + 3 >= c.n_ctx_seq {
        write_stderr("mtmd_helper_gen_audio: soprano prompt does not fit in the context\n");
        fail("set_input failed");
    }
    var seq: i32[>..] = [];
    seq.push(stop);
    seq.push(text);
    seq.append(toks);
    seq.push(start);
    let n_embd = m.hp.n_embd as i64;
    var pos = 0;
    var logits: f32[>..] = [];
    // a batch, its last token output (the context outputs every hidden state)
    fn decode(tk: const i32[:]) {
        var ps: i64[>..] = [];
        var seqs: u64[>..] = [];
        for t in tk.len {
            ps.push(pos + t);
            seqs.push(1);
        }
        let outs: i32[1] = [(tk.len - 1) as! i32];
        context::decode_all_outputs(c, m, tk, ps, seqs, logits, outs, c.n_ubatch);
        pos += tk.len;
    }

    // stage 1: the prompt through the backbone
    let t_prompt_start_us = ggml::time_us();
    var at = 0;
    while at < seq.len {
        let n = min(n_batch, seq.len - at);
        decode(seq[at..at + n]);
        at += n;
    }
    var cands: sampler::Cand[>..] = [];
    var sampled: i32 = 0;
    fn sample_semantic_code() {
        sampled = sampler::sample(ch, cands, logits);
    }
    let max_new = if p.n_predict > 0 { p.n_predict } else { 512 };
    var n_frames = 0;
    sample_semantic_code();
    var h_state: f32[>..] = [];
    h_state.append(context::embd_out[context::embd_out.len - n_embd..]);
    var features: f32[>..] = [];

    let t_start_us = ggml::time_us();
    var t_last_us = t_start_us;
    let t_gen_start_us = ggml::time_us();
    while n_frames < max_new {
        if sampled < 0 || sampled >= vocab::n_tokens() { fail(str("step_gen failed at frame ", n_frames)); }
        if vocab::is_eog(sampled) || pos >= c.n_ctx_seq { break; }
        features.append(h_state);
        let one: i32[1] = [sampled];
        decode(one);
        h_state.clear();
        h_state.append(context::embd_out[context::embd_out.len - n_embd..]);
        n_frames++;
        sample_semantic_code();
        // tts_timings::report
        let t_now_us = ggml::time_us();
        if t_now_us - t_last_us >= 2000000 {
            t_last_us = t_now_us;
            let t_elapsed_s = (t_now_us - t_start_us) as f64 / 1e6;
            let nf: f64 = n_frames;
            let fps = if t_elapsed_s > 0.0 { nf / t_elapsed_s } else { 0.0 };
            write_stderr(str("frames generated: ", n_frames, ", speed: ", f2(fps), " frames/s\n"));
        }
    }
    let t_gen_s = (ggml::time_us() - t_gen_start_us) as f64 / 1e6;

    let t_wav_start_us = ggml::time_us();
    if features.len < 2 * n_embd {
        write_stderr("mtmd_helper_gen_audio: soprano needs at least two generated frames\n");
        fail("get_output failed");
    }
    var pcm: f32[>..] = [];
    if !mtmd::soprano_gen_wav(k, features, pcm) { fail("get_output failed"); }
    var wav: u8[>..] = [];
    if !mtmd::write_wav16(wav, pcm, mtmd::SOP_SAMPLE_RATE) {
        write_stderr("mtmd_helper_gen_audio: output too large for WAV\n");
        fail("get_output failed");
    }
    let t_wav_s = (ggml::time_us() - t_wav_start_us) as f64 / 1e6;
    let sample_rate = mtmd::SOP_SAMPLE_RATE;
    write_stderr(str("generated ", n_frames, " frames, ", wav.len, " bytes of WAV audio (", sample_rate, " Hz)\n"));
    let t_prompt_s = (t_gen_start_us - t_prompt_start_us) as f64 / 1e6;
    let t_total_s = t_prompt_s + t_gen_s + t_wav_s;
    let audio_s = pcm.len as f64 / sample_rate;
    write_stderr(str("timings: prompt eval ", f2(t_prompt_s), "s + generation ", f2(t_gen_s), "s + vocoder ", f2(t_wav_s),
                     "s = total ", f2(t_total_s), "s\n"));
    write_stderr(str("         output audio = ", f2(audio_s), "s (audio time = ", f2(if t_total_s > 0.0 { audio_s / t_total_s } else { 0.0 }),
                     "x process time)\n"));
    if !write_file(p.out_file, wav) { fail(str("failed to open ", p.out_file)); }
    write_stderr(str("wrote ", p.out_file, "\n"));
}

// Kokoro (not autoregressive): the voice, the text to speak, then its segments through
// the backbone and the generator (kokoro_gen_audio_pipeline), into the WAV file.
fn speak_kokoro(c: context::Context&, m: model::Model&, n_threads: i32) {
    let p = arg::params;
    var k = mtmd::NamedGen { .. };
    mtmd::kokoro_load(k, p.mmproj_path, n_threads, p.mmproj_use_gpu);
    // a model with predefined voices needs one, the first by default
    var voice: u8[>..] = [];
    voice.append(p.tts_voice);
    if mtmd::kokoro_n_voices() > 0 {
        if voice.len == 0 {
            voice.append(mtmd::kokoro_voice_name(k, 0));
            write_stderr(str("no --tts-voice given, speaking with \"", voice, "\"\n"));
        }
        if !mtmd::kokoro_has_voice(voice) {
            // LOG_ERR, then the names with LOG (stdout)
            write_stderr(str("unknown voice \"", voice, "\", the model has:"));
            var i = 0;
            while mtmd::kokoro_voice_name(k, i).len > 0 {
                write_stdout(str(" ", mtmd::kokoro_voice_name(k, i)));
                i++;
            }
            write_stdout("\n");
            exit(1);
        }
    }
    let prompt = tts_prompt_of(m, voice);
    let t_prompt_start_us = ggml::time_us();
    let t_gen_start_us = ggml::time_us();
    let t_wav_start_us = ggml::time_us();
    var pcm: f32[>..] = [];
    // the template has the name as given, the generator the voice's own (mtmd_gen_audio_get_voice)
    if !mtmd::kokoro_speak(k, c, m, prompt, mtmd::kokoro_find_voice(voice), p.sampling.seed, 1.0, pcm) { fail("get_output failed"); }
    var wav: u8[>..] = [];
    if !mtmd::write_wav16(wav, pcm, mtmd::KOK_SAMPLE_RATE) {
        write_stderr("mtmd_helper_gen_audio: output too large for WAV\n");
        fail("get_output failed");
    }
    let t_wav_s = (ggml::time_us() - t_wav_start_us) as f64 / 1e6;
    let sample_rate = mtmd::KOK_SAMPLE_RATE;
    write_stderr(str("generated 0 frames, ", wav.len, " bytes of WAV audio (", sample_rate, " Hz)\n"));
    let t_prompt_s = (t_gen_start_us - t_prompt_start_us) as f64 / 1e6;
    let t_total_s = t_prompt_s + t_wav_s;
    let audio_s = pcm.len as f64 / sample_rate;
    write_stderr(str("timings: prompt eval ", f2(t_prompt_s), "s + generation ", f2(0.0), "s + vocoder ", f2(t_wav_s),
                     "s = total ", f2(t_total_s), "s\n"));
    write_stderr(str("         output audio = ", f2(audio_s), "s (audio time = ", f2(if t_total_s > 0.0 { audio_s / t_total_s } else { 0.0 }),
                     "x process time)\n"));
    if !write_file(p.out_file, wav) { fail(str("failed to open ", p.out_file)); }
    write_stderr(str("wrote ", p.out_file, "\n"));
}

// tiny-voca: its mmproj with its letter-to-sound model, the voice, the template's
// phonemes, then the sentences spoken one after another
fn speak_tiny_voca(c: context::Context&, m: model::Model&, n_threads: i32) {
    let p = arg::params;
    var k = mtmd::NamedGen { .. };
    var pro = model::Model { .. };
    var aco = model::Model { .. };
    mtmd::tv_load(k, pro, aco, p.mmproj_path, n_threads, p.mmproj_use_gpu);
    // a model with predefined voices needs one, the first by default
    var voice: u8[>..] = [];
    voice.append(p.tts_voice);
    if voice.len == 0 {
        voice.append(mtmd::kokoro_voice_name(k, 0));
        write_stderr(str("no --tts-voice given, speaking with \"", voice, "\"\n"));
    }
    if !mtmd::kokoro_has_voice(voice) {
        // LOG_ERR, then the names with LOG (stdout)
        write_stderr(str("unknown voice \"", voice, "\", the model has:"));
        var i = 0;
        while mtmd::kokoro_voice_name(k, i).len > 0 {
            write_stdout(str(" ", mtmd::kokoro_voice_name(k, i)));
            i++;
        }
        write_stdout("\n");
        exit(1);
    }
    let prompt = tts_prompt_of(m, voice);
    let t_prompt_start_us = ggml::time_us();
    var pcm: f32[>..] = [];
    var t_wav_start_us: i64 = 0;
    // the template has the name as given, the generator the voice's own (mtmd_gen_audio_get_voice)
    match mtmd::tv_speak(k, pro, aco, c, m, prompt, mtmd::kokoro_find_voice(voice), p.sampling.seed, 1.0, pcm, t_wav_start_us) {
        1 => fail("set_input failed"),
        2 => fail("prompt processing failed"),
        3 => fail("get_output failed"),
        _ => {},
    }
    var wav: u8[>..] = [];
    if !mtmd::write_wav16(wav, pcm, mtmd::KOK_SAMPLE_RATE) {
        write_stderr("mtmd_helper_gen_audio: output too large for WAV\n");
        fail("get_output failed");
    }
    let t_wav_s = (ggml::time_us() - t_wav_start_us) as f64 / 1e6;
    let sample_rate = mtmd::KOK_SAMPLE_RATE;
    write_stderr(str("generated 0 frames, ", wav.len, " bytes of WAV audio (", sample_rate, " Hz)\n"));
    let t_prompt_s = (t_wav_start_us - t_prompt_start_us) as f64 / 1e6;
    let t_total_s = t_prompt_s + t_wav_s;
    let audio_s = pcm.len as f64 / sample_rate;
    write_stderr(str("timings: prompt eval ", f2(t_prompt_s), "s + generation ", f2(0.0), "s + vocoder ", f2(t_wav_s),
                     "s = total ", f2(t_total_s), "s\n"));
    write_stderr(str("         output audio = ", f2(audio_s), "s (audio time = ", f2(if t_total_s > 0.0 { audio_s / t_total_s } else { 0.0 }),
                     "x process time)\n"));
    if !write_file(p.out_file, wav) { fail(str("failed to open ", p.out_file)); }
    write_stderr(str("wrote ", p.out_file, "\n"));
}

// Chatterbox Turbo (chatterbox_gen_audio_pipeline): a voice's conditioning rows, the text and
// the speech bos through the talker, then a token sampled at each step and fed back until an
// end of generation; the speech tokens with the voice's reference through S3Gen and HiFT.
fn speak_chatterbox(c: context::Context&, m: model::Model&, n_threads: i32, n_batch: i64, ch: sampler::Chain&) {
    let p = arg::params;
    var k = mtmd::NamedGen { .. };
    mtmd::kokoro_load(k, p.mmproj_path, n_threads, p.mmproj_use_gpu, false);
    // stage 0: the speaker reference file, if any
    var bytes: u8[>..] = [];
    let clip = p.tts_speaker_file.len > 0;
    if clip && (!read_file(p.tts_speaker_file, bytes) || !mtmd::is_audio_file(bytes)) { fail(str("failed to load speaker file ", p.tts_speaker_file)); }
    var voice: u8[>..] = [];
    voice.append(p.tts_voice);
    // a model with predefined voices needs one, the first by default, unless a speaker file speaks
    if mtmd::kokoro_n_voices() > 0 && (voice.len > 0 || !clip) {
        if clip { fail("--tts-voice and --tts-speaker-file cannot be used together"); }
        if voice.len == 0 {
            voice.append(mtmd::kokoro_voice_name(k, 0));
            write_stderr(str("no --tts-voice given, speaking with \"", voice, "\"\n"));
        }
        if !mtmd::kokoro_has_voice(voice) {
            write_stderr(str("unknown voice \"", voice, "\", the model has:"));
            var i = 0;
            while mtmd::kokoro_voice_name(k, i).len > 0 {
                write_stdout(str(" ", mtmd::kokoro_voice_name(k, i)));
                i++;
            }
            write_stdout("\n");
            exit(1);
        }
    }
    let prompt = tts_prompt_of(m, voice);
    // (llama-tts gives mtmd no flash attention type: its auto, which the CPU and Vulkan resolve on)
    if clip && !mtmd::cbx_encode_speaker(k, true, bytes) {
        write_stderr("mtmd_helper_gen_audio: speaker reference encoding failed\n");
        fail("set_input failed");
    }
    // the template has the name as given, the generator the voice's own (mtmd_gen_audio_get_voice)
    if !mtmd::cbx_set_input(k, c, m, prompt, mtmd::kokoro_find_voice(voice), p.sampling.seed, 0, p.tts_lang) { fail("set_input failed"); }

    let t_prompt_start_us = ggml::time_us();
    var logits: f32[>..] = [];
    while mtmd::cbx_step_prompt(c, m, n_batch, logits) > 0 {}

    var cands: sampler::Cand[>..] = [];
    var sampled: i32 = 0;
    fn sample_semantic_code() {
        sampled = sampler::sample(ch, cands, logits);
    }
    let max_new = if p.n_predict > 0 { p.n_predict } else { 512 };
    var n_frames = 0;
    sample_semantic_code();

    let t_start_us = ggml::time_us();
    var t_last_us = t_start_us;
    let t_gen_start_us = ggml::time_us();
    while n_frames < max_new {
        guard mtmd::cbx_step_gen(c, m, sampled, logits) else { break; }
        n_frames++;
        sample_semantic_code();
        // tts_timings::report
        let t_now_us = ggml::time_us();
        if t_now_us - t_last_us >= 2000000 {
            t_last_us = t_now_us;
            let t_elapsed_s = (t_now_us - t_start_us) as f64 / 1e6;
            let nf: f64 = n_frames;
            let fps = if t_elapsed_s > 0.0 { nf / t_elapsed_s } else { 0.0 };
            write_stderr(str("frames generated: ", n_frames, ", speed: ", f2(fps), " frames/s\n"));
        }
    }
    let t_gen_s = (ggml::time_us() - t_gen_start_us) as f64 / 1e6;

    let t_wav_start_us = ggml::time_us();
    // llama-tts gives mtmd no flash attention type: its auto, which the CPU and Vulkan resolve on
    if !mtmd::cbx_flush(k, true) { fail("get_output failed"); }
    var wav: u8[>..] = [];
    if !mtmd::write_wav16(wav, mtmd::cbx_pcm, mtmd::CBX_SAMPLE_RATE) {
        write_stderr("mtmd_helper_gen_audio: output too large for WAV\n");
        fail("get_output failed");
    }
    let t_wav_s = (ggml::time_us() - t_wav_start_us) as f64 / 1e6;
    let sample_rate = mtmd::CBX_SAMPLE_RATE;
    write_stderr(str("generated ", n_frames, " frames, ", wav.len, " bytes of WAV audio (", sample_rate, " Hz)\n"));
    let t_prompt_s = (t_gen_start_us - t_prompt_start_us) as f64 / 1e6;
    let t_total_s = t_prompt_s + t_gen_s + t_wav_s;
    let audio_s = mtmd::cbx_pcm.len as f64 / sample_rate;
    write_stderr(str("timings: prompt eval ", f2(t_prompt_s), "s + generation ", f2(t_gen_s), "s + vocoder ", f2(t_wav_s),
                     "s = total ", f2(t_total_s), "s\n"));
    write_stderr(str("         output audio = ", f2(audio_s), "s (audio time = ", f2(if t_total_s > 0.0 { audio_s / t_total_s } else { 0.0 }),
                     "x process time)\n"));
    if !write_file(p.out_file, wav) { fail(str("failed to open ", p.out_file)); }
    write_stderr(str("wrote ", p.out_file, "\n"));
}

// Pocket TTS (pockettts_gen_audio_pipeline): a voice's rows, the text and the
// audio bos through the backbone, then each hidden state through the flow net
// into a latent fed back, until the end of speech (a chunk of the text after
// another); the latents through mimi's decoder 8 at a time.
fn speak_pockettts(c: context::Context&, m: model::Model&, n_threads: i32, n_batch: i64, ch: sampler::Chain&, sp: sampler::Params&) {
    let p = arg::params;
    var k = mtmd::NamedGen { .. };
    mtmd::pkt_load(k, p.mmproj_path, n_threads, p.mmproj_use_gpu);
    // stage 0: the speaker reference file (its voice encoder is not ported: an mmproj without one refuses it)
    if p.tts_speaker_file.len > 0 {
        if !mtmd::kt_has(k, "a.speaker_proj.weight") {
            write_stderr("This model does not support audio input\n");
            fail(str("failed to load speaker file ", p.tts_speaker_file));
        }
        fail("--tts-speaker-file: not ported yet");
    }
    var voice: u8[>..] = [];
    voice.append(p.tts_voice);
    // a model with predefined voices needs one, the first by default
    if mtmd::kokoro_n_voices() > 0 {
        if voice.len == 0 {
            voice.append(mtmd::kokoro_voice_name(k, 0));
            write_stderr(str("no --tts-voice given, speaking with \"", voice, "\"\n"));
        }
        if !mtmd::kokoro_has_voice(voice) {
            write_stderr(str("unknown voice \"", voice, "\", the model has:"));
            var i = 0;
            while mtmd::kokoro_voice_name(k, i).len > 0 {
                write_stdout(str(" ", mtmd::kokoro_voice_name(k, i)));
                i++;
            }
            write_stdout("\n");
            exit(1);
        }
    }
    let prompt = tts_prompt_of(m, voice);
    // without --temp the audio frames keep the model default
    let temp: f32 = if sp.user_set & sampler::USER_TEMP != 0 { sp.temp } else { -1.0 };
    // the template has the name as given, the generator the voice's own (mtmd_gen_audio_get_voice)
    if !mtmd::pkt_set_input(k, m, prompt, mtmd::kokoro_find_voice(voice), sp.seed, temp) { fail("set_input failed"); }

    let t_prompt_start_us = ggml::time_us();
    var logits: f32[>..] = [];
    while mtmd::pkt_step_prompt(c, m, n_batch, logits) > 0 {}

    var cands: sampler::Cand[>..] = [];
    // the token sampled is not used: the flow net reads the hidden state
    fn sample_semantic_code() {
        let tok = sampler::sample(ch, cands, logits);
    }
    let max_new = if p.n_predict > 0 { p.n_predict } else { 512 };
    var n_frames = 0;
    sample_semantic_code();

    let t_start_us = ggml::time_us();
    var t_last_us = t_start_us;
    let t_gen_start_us = ggml::time_us();
    // (llama-tts gives mtmd no flash attention type: its auto, which the CPU and Vulkan resolve on)
    while n_frames < max_new {
        guard mtmd::pkt_step_gen(k, true, c, m, logits) else { break; }
        n_frames++;
        sample_semantic_code();
        // tts_timings::report
        let t_now_us = ggml::time_us();
        if t_now_us - t_last_us >= 2000000 {
            t_last_us = t_now_us;
            let t_elapsed_s = (t_now_us - t_start_us) as f64 / 1e6;
            let nf: f64 = n_frames;
            let fps = if t_elapsed_s > 0.0 { nf / t_elapsed_s } else { 0.0 };
            write_stderr(str("frames generated: ", n_frames, ", speed: ", f2(fps), " frames/s\n"));
        }
    }
    let t_gen_s = (ggml::time_us() - t_gen_start_us) as f64 / 1e6;

    let t_wav_start_us = ggml::time_us();
    mtmd::pkt_flush(k, true);
    var wav: u8[>..] = [];
    if !mtmd::write_wav16(wav, mtmd::pkt_pcm, mtmd::PKT_SAMPLE_RATE) {
        write_stderr("mtmd_helper_gen_audio: output too large for WAV\n");
        fail("get_output failed");
    }
    let t_wav_s = (ggml::time_us() - t_wav_start_us) as f64 / 1e6;
    let sample_rate = mtmd::PKT_SAMPLE_RATE;
    write_stderr(str("generated ", n_frames, " frames, ", wav.len, " bytes of WAV audio (", sample_rate, " Hz)\n"));
    let t_prompt_s = (t_gen_start_us - t_prompt_start_us) as f64 / 1e6;
    let t_total_s = t_prompt_s + t_gen_s + t_wav_s;
    let audio_s = mtmd::pkt_pcm.len as f64 / sample_rate;
    write_stderr(str("timings: prompt eval ", f2(t_prompt_s), "s + generation ", f2(t_gen_s), "s + vocoder ", f2(t_wav_s),
                     "s = total ", f2(t_total_s), "s\n"));
    write_stderr(str("         output audio = ", f2(audio_s), "s (audio time = ", f2(if t_total_s > 0.0 { audio_s / t_total_s } else { 0.0 }),
                     "x process time)\n"));
    if !write_file(p.out_file, wav) { fail(str("failed to open ", p.out_file)); }
    write_stderr(str("wrote ", p.out_file, "\n"));
}

// Reverb-TTS (reverb_gen_audio_pipeline): the text's pieces, each filled by the
// backbone in passes over its frames after the prompt and the voice's frames;
// the codes through the codec. Nothing is generated frame by frame.
fn speak_reverb(c: context::Context&, m: model::Model&, n_threads: i32, ch: sampler::Chain&, sp: sampler::Params&) {
    let p = arg::params;
    var k = mtmd::NamedGen { .. };
    mtmd::kokoro_load(k, p.mmproj_path, n_threads, p.mmproj_use_gpu, false);
    // stage 0: the speaker clip, if any, decoded at the codec's rate
    var clip: f32[>..] = [];
    if p.tts_speaker_file.len > 0 {
        var bytes: u8[>..] = [];
        if !read_file(p.tts_speaker_file, bytes) || !mtmd::is_audio_file(bytes) || !mtmd::decode_audio(bytes, mtmd::RVB_SAMPLE_RATE, clip) {
            fail(str("failed to load speaker file ", p.tts_speaker_file));
        }
        if p.tts_voice.len > 0 { fail("--tts-voice and --tts-speaker-file cannot be used together"); }
    }
    var voice: u8[>..] = [];
    voice.append(p.tts_voice);
    // a model with predefined voices needs one, the first by default, unless a clip speaks
    if clip.len > 0 {
    } else if voice.len == 0 {
        voice.append(mtmd::kokoro_voice_name(k, 0));
        write_stderr(str("no --tts-voice given, speaking with \"", voice, "\"\n"));
    }
    if clip.len == 0 && !mtmd::kokoro_has_voice(voice) {
        write_stderr(str("unknown voice \"", voice, "\", the model has:"));
        var i = 0;
        while mtmd::kokoro_voice_name(k, i).len > 0 {
            write_stdout(str(" ", mtmd::kokoro_voice_name(k, i)));
            i++;
        }
        write_stdout("\n");
        exit(1);
    }
    let prompt = tts_prompt_of(m, voice);
    // the template has the name as given, the generator the voice's own (mtmd_gen_audio_get_voice);
    // llama-tts gives mtmd no flash attention type: its auto, which the CPU and Vulkan resolve on
    if !mtmd::rvb_set_input(k, c, m, prompt, mtmd::kokoro_find_voice(voice), p.tts_lang, sp.seed, 1.0, 0, 0, clip, p.tts_speaker_text, true) {
        fail("set_input failed");
    }

    // stage 1: every pass, as the prompt's steps
    let t_prompt_start_us = ggml::time_us();
    var logits: f32[>..] = [];
    while mtmd::rvb_step_prompt(k, c, m, logits) > 0 {}
    var cands: sampler::Cand[>..] = [];
    // the token sampled is not used; step_gen stops at once
    let tok = sampler::sample(ch, cands, logits);
    let t_gen_start_us = ggml::time_us();
    let t_gen_s = (ggml::time_us() - t_gen_start_us) as f64 / 1e6;

    let t_wav_start_us = ggml::time_us();
    mtmd::rvb_decode_audio(k);
    var wav: u8[>..] = [];
    if !mtmd::write_wav16(wav, mtmd::rvb_pcm, mtmd::RVB_SAMPLE_RATE) {
        write_stderr("mtmd_helper_gen_audio: output too large for WAV\n");
        fail("get_output failed");
    }
    let t_wav_s = (ggml::time_us() - t_wav_start_us) as f64 / 1e6;
    let sample_rate = mtmd::RVB_SAMPLE_RATE;
    write_stderr(str("generated 0 frames, ", wav.len, " bytes of WAV audio (", sample_rate, " Hz)\n"));
    let t_prompt_s = (t_gen_start_us - t_prompt_start_us) as f64 / 1e6;
    let t_total_s = t_prompt_s + t_gen_s + t_wav_s;
    let audio_s = mtmd::rvb_pcm.len as f64 / sample_rate;
    write_stderr(str("timings: prompt eval ", f2(t_prompt_s), "s + generation ", f2(t_gen_s), "s + vocoder ", f2(t_wav_s),
                     "s = total ", f2(t_total_s), "s\n"));
    write_stderr(str("         output audio = ", f2(audio_s), "s (audio time = ", f2(if t_total_s > 0.0 { audio_s / t_total_s } else { 0.0 }),
                     "x process time)\n"));
    if !write_file(p.out_file, wav) { fail(str("failed to open ", p.out_file)); }
    write_stderr(str("wrote ", p.out_file, "\n"));
}

// %.2f
fn f2(x: f64) -> u8[>..] {
    var out: u8[>..] = [];
    number::fmt_f(out, 0, 2, x);
    return out;
}

// Qwen3-TTS (qwen3tts_gen_audio_pipeline): the prompt's rows through the
// talker, then at each step its token sampled, the frame's other codes from
// the mmproj's predictor, their embedding fed back, until codec_eos; the
// codes through code2wav a window at a time into the WAV file.
fn speak_qwen3tts(c: context::Context&, m: model::Model&, n_threads: i32, n_batch: i64, ch: sampler::Chain&, sp: sampler::Params&) {
    let p = arg::params;
    // llama-tts gives mtmd no flash_attn_type: the generator's stays auto, on where supported
    mtmd::q3_load(p.mmproj_path, n_threads, p.mmproj_use_gpu, true);
    // stage 0: the speaker reference file, if any, through the speaker encoder (the mmproj's audio input)
    var spk: f32[>..] = [];
    if p.tts_speaker_file.len > 0 {
        var v = mtmd::Clip { .. };
        v.flash_attn = true;
        mtmd::load_clip(v, p.mmproj_path, n_threads, p.mmproj_use_gpu);
        mtmd::load_audio_encoder(v);
        var bytes: u8[>..] = [];
        if !read_file(p.tts_speaker_file, bytes) || !mtmd::is_audio_file(bytes) { fail(str("failed to load speaker file ", p.tts_speaker_file)); }
        if !mtmd::q3_encode_speaker(bytes, spk) { fail("set_input failed"); }
    }
    let prompt = tts_prompt_of(m, p.tts_voice);
    if !mtmd::q3_set_input(m, prompt, p.tts_lang, sp.seed, sp.top_k, sp.top_p, 0, spk, p.tts_speaker_text) { fail("set_input failed"); }

    // stage 1: the prompt through the backbone
    let t_prompt_start_us = ggml::time_us();
    var logits: f32[>..] = [];
    while mtmd::q3_step_prompt(c, m, n_batch, logits) > 0 {}

    var cands: sampler::Cand[>..] = [];
    var sampled: i32 = 0;
    fn sample_semantic_code() {
        sampled = sampler::sample(ch, cands, logits);
    }
    let max_new = if p.n_predict > 0 { p.n_predict } else { 512 };
    var n_frames = 0;
    sample_semantic_code();

    let t_start_us = ggml::time_us();
    var t_last_us = t_start_us;
    let t_gen_start_us = ggml::time_us();
    // stage 2 and 3: the codes of each frame, a window of them into samples
    while n_frames < max_new {
        guard mtmd::q3_step_gen(c, m, sampled, logits) else { break; }
        n_frames++;
        sample_semantic_code();
        // tts_timings::report
        let t_now_us = ggml::time_us();
        if t_now_us - t_last_us >= 2000000 {
            t_last_us = t_now_us;
            let t_elapsed_s = (t_now_us - t_start_us) as f64 / 1e6;
            let nf: f64 = n_frames;
            let fps = if t_elapsed_s > 0.0 { nf / t_elapsed_s } else { 0.0 };
            write_stderr(str("frames generated: ", n_frames, ", speed: ", f2(fps), " frames/s\n"));
        }
    }
    let t_gen_s = (ggml::time_us() - t_gen_start_us) as f64 / 1e6;

    let t_wav_start_us = ggml::time_us();
    mtmd::q3_flush();
    var wav: u8[>..] = [];
    if !mtmd::write_wav16(wav, mtmd::q3_pcm, mtmd::Q3_SAMPLE_RATE) {
        write_stderr("mtmd_helper_gen_audio: output too large for WAV\n");
        fail("get_output failed");
    }
    let t_wav_s = (ggml::time_us() - t_wav_start_us) as f64 / 1e6;
    let sample_rate = mtmd::Q3_SAMPLE_RATE;
    write_stderr(str("generated ", n_frames, " frames, ", wav.len, " bytes of WAV audio (", sample_rate, " Hz)\n"));
    let t_prompt_s = (t_gen_start_us - t_prompt_start_us) as f64 / 1e6;
    let t_total_s = t_prompt_s + t_gen_s + t_wav_s;
    let audio_s = mtmd::q3_pcm.len as f64 / sample_rate;
    write_stderr(str("timings: prompt eval ", f2(t_prompt_s), "s + generation ", f2(t_gen_s), "s + vocoder ", f2(t_wav_s),
                     "s = total ", f2(t_total_s), "s\n"));
    write_stderr(str("         output audio = ", f2(audio_s), "s (audio time = ", f2(if t_total_s > 0.0 { audio_s / t_total_s } else { 0.0 }),
                     "x process time)\n"));
    if !write_file(p.out_file, wav) { fail(str("failed to open ", p.out_file)); }
    write_stderr(str("wrote ", p.out_file, "\n"));
}

fn main() {
    let a = console::utf8_args();
    // print_usage
    arg::usage_text.append(str("\nexample usage:\n",
        "\n    ", a[0], " -m backbone.gguf -mm mmproj.gguf -p \"text to speak\" -o output.wav",
        "\n    ", a[0], " -hf user/model -p \"text to speak\" -o output.wav\n",
        "\nnote: --tts-lang, --tts-voice and --tts-speaker-file may not be supported in all models",
        "\n      use -n to limit the output length",
        "\n      see docs/multimodal/tts.md for per-model usage notes",
        "\n\n"));
    if !arg::parse(a, arg::Example.Tts) { exit(1); }
    let p = arg::params;
    if p.prompt.len == 0 { fail("no prompt provided, use -p \"text\""); }
    if p.mmproj_path.len == 0 { fail("no mmproj provided, use --mmproj"); }
    if p.tts_speaker_file.len > 0 && !mtmd::is_qwen3tts(p.mmproj_path) && !mtmd::is_chatterbox(p.mmproj_path) && !mtmd::is_pockettts(p.mmproj_path) &&
       !mtmd::is_reverb(p.mmproj_path) {
        fail("--tts-speaker-file: not ported yet");
    }
    let n_threads = if p.n_threads > 0 { p.n_threads as! i32 } else { llama::default_threads() };   // postprocess_cpu_params
    var sp = p.sampling;

    // the backbone, with embeddings so that its hidden states reach the generator
    var m = model::Model { .. };
    model::n_gpu_layers = p.n_gpu_layers;
    var c = context::Context { n_threads: n_threads, n_ubatch: min(p.n_batch, p.n_ubatch), embeddings: true, .. };
    arg::context_params(c);
    let n_ctx_fit = fit::apply(c, p.model_path, p.n_ctx);
    model::load(m, p.model_path);
    // a guided model: each sequence has its unconditioned pair, in one unified cache (common_init_from_params)
    if m.hp.classifier_free_guidance {
        c.unified = true;
        c.n_seq_max *= 2;
    }
    // embeddings need the whole batch in one ubatch (common_init_from_params)
    var n_batch = p.n_batch;
    if n_batch > p.n_ubatch {
        write_stderr(str("embeddings enabled: setting n_batch = n_ubatch = ", p.n_ubatch, "\n"));
        n_batch = p.n_ubatch;
    }
    // the LoRA adapters, before the context (common_init_result): without them, no context
    if !adapters::load(m) || !adapters::context_ok(c, m) {
        adapters::no_context();
        write_stderr("failed to init model/context\n");
        exit(1);
    }
    context::init(c, m, n_ctx_fit);
    // the control vectors (common_init_from_params), without them if they cannot be, nor the adapters
    if cvec::apply(m) { adapters::apply(); }
    n_batch = min(n_batch, c.n_ctx);     // llama_context's n_batch: at most n_ctx
    sampler::apply_model_defaults(sp, m.meta);
    var ch = sampler::Chain { .. };
    sampler::init(ch, sp);

    // the mmproj: its audio input is not ported (llama.cpp loads it, with its warning)
    let meta = gguf::init_from_file(p.mmproj_path);
    guard meta.p != 0 else { fail(str("failed to load mmproj ", p.mmproj_path)); }
    let has_a = gguf::find_key(meta, "clip.has_audio_encoder");
    if has_a >= 0 && gguf::get_val_bool(meta, has_a) {
        write_stderr("init_audio: audio input is in experimental stage and may have reduced quality:\n");
        write_stderr("    https://github.com/ggml-org/llama.cpp/discussions/13759\n");
    }
    if !mtmd::has_gen_audio(p.mmproj_path) { fail("mmproj does not support audio generation"); }
    if mtmd::is_kokoro(p.mmproj_path) {
        speak_kokoro(c, m, n_threads);
        return;
    }
    if mtmd::is_chatterbox(p.mmproj_path) {
        speak_chatterbox(c, m, n_threads, n_batch, ch);
        return;
    }
    if mtmd::is_tiny_voca(p.mmproj_path) {
        speak_tiny_voca(c, m, n_threads);
        return;
    }
    if mtmd::is_soprano(p.mmproj_path) {
        speak_soprano(c, m, n_threads, n_batch, ch);
        return;
    }
    if mtmd::is_qwen3tts(p.mmproj_path) {
        speak_qwen3tts(c, m, n_threads, n_batch, ch, sp);
        return;
    }
    if mtmd::is_pockettts(p.mmproj_path) {
        speak_pockettts(c, m, n_threads, n_batch, ch, sp);
        return;
    }
    if mtmd::is_reverb(p.mmproj_path) {
        speak_reverb(c, m, n_threads, ch, sp);
        return;
    }
    var g = mtmd::GenAudio { .. };
    mtmd::load_gen_audio(g, p.mmproj_path, n_threads, p.mmproj_use_gpu);

    // a model with predefined voices needs one, the first by default
    var voice: u8[>..] = [];
    voice.append(p.tts_voice);
    if voice.len == 0 {
        voice.append(mtmd::gen_voice_name(g, 0));
        write_stderr(str("no --tts-voice given, speaking with \"", voice, "\"\n"));
    }
    if mtmd::gen_find_voice(g, voice).len == 0 {
        // LOG_ERR, then the names with LOG (stdout)
        write_stderr(str("unknown voice \"", voice, "\", the model has:"));
        for i in 2 { write_stdout(str(" ", mtmd::gen_voice_name(g, i))); }
        write_stdout("\n");
        exit(1);
    }

    let prompt = tts_prompt_of(m, voice);

    // without --temp the audio frames keep the model default
    let temp: f32 = if sp.user_set & sampler::USER_TEMP != 0 { sp.temp } else { -1.0 };
    if !mtmd::gen_set_input(g, prompt, sp.seed, temp, 0) { fail("set_input failed"); }

    // stage 1: the prompt through the backbone
    let t_prompt_start_us = ggml::time_us();
    var logits: f32[>..] = [];
    while mtmd::gen_step_prompt(c, m, n_batch, logits) > 0 {}

    var cands: sampler::Cand[>..] = [];
    // the token sampled is not used here: speech reads the hidden state
    fn sample_semantic_code() {
        let tok = sampler::sample(ch, cands, logits);
    }
    let max_new = if p.n_predict > 0 { p.n_predict } else { 512 };
    var n_frames = 0;
    sample_semantic_code();

    let t_start_us = ggml::time_us();
    var t_last_us = t_start_us;
    let t_gen_start_us = ggml::time_us();
    // stage 2 and 3: the codes of each frame, and its samples
    while n_frames < max_new {
        guard mtmd::gen_step_frame(g, c, m, logits) else { break; }
        n_frames++;
        sample_semantic_code();
        // tts_timings::report
        let t_now_us = ggml::time_us();
        if t_now_us - t_last_us >= 2000000 {
            t_last_us = t_now_us;
            let t_elapsed_s = (t_now_us - t_start_us) as f64 / 1e6;
            let nf: f64 = n_frames;
            let fps = if t_elapsed_s > 0.0 { nf / t_elapsed_s } else { 0.0 };
            write_stderr(str("frames generated: ", n_frames, ", speed: ", f2(fps), " frames/s\n"));
        }
    }
    let t_gen_s = (ggml::time_us() - t_gen_start_us) as f64 / 1e6;

    let t_wav_start_us = ggml::time_us();
    var wav: u8[>..] = [];
    if !mtmd::gen_output_wav(g, wav) {
        write_stderr("mtmd_helper_gen_audio: output too large for WAV\n");
        fail("get_output failed");
    }
    let t_wav_s = (ggml::time_us() - t_wav_start_us) as f64 / 1e6;
    let sample_rate = mtmd::GEN_SAMPLE_RATE;
    let n_samples = mtmd::gen_pcm.len;
    write_stderr(str("generated ", n_frames, " frames, ", wav.len, " bytes of WAV audio (", sample_rate, " Hz)\n"));
    let t_prompt_s = (t_gen_start_us - t_prompt_start_us) as f64 / 1e6;
    let t_total_s = t_prompt_s + t_gen_s + t_wav_s;
    let audio_s = n_samples as f64 / sample_rate;
    write_stderr(str("timings: prompt eval ", f2(t_prompt_s), "s + generation ", f2(t_gen_s), "s + vocoder ", f2(t_wav_s),
                     "s = total ", f2(t_total_s), "s\n"));
    write_stderr(str("         output audio = ", f2(audio_s), "s (audio time = ", f2(if t_total_s > 0.0 { audio_s / t_total_s } else { 0.0 }),
                     "x process time)\n"));
    if !write_file(p.out_file, wav) { fail(str("failed to open ", p.out_file)); }
    write_stderr(str("wrote ", p.out_file, "\n"));
}
