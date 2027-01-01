// llama.cpp's tools/mtmd/mtmd-cli, its single turn: a prompt and its images
// or audio, through the model's chat template, then the response.
//   mtmd_cli -m model.gguf --mmproj mmproj.gguf --image file [--audio file ...] -p prompt
// The arguments are llama-mtmd-cli's (common/arg; -h lists them); -hf finds
// the mmproj beside the model.
// No -c (or -c 0): the model's context, fitted to the memory with -fit on|off, -fitt MiB, -fitc n: common/fit.
// The prompt holds a <__media__> marker for each image, or they go before it.
// port-of: tools/mtmd/mtmd-cli.cpp
import std;
import os;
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
import llama.chat;
import common from "../common";
import common.jinja;
import common.chat_apply;
import common.download;
import common.fit;
import common.console;
import common.arg;
import common.cvec;
import common.adapters;
import mtmd from "../mtmd";

fn fail(msg: const u8[:]) {
    write_stderr(str("error: ", msg, "\n"));
    exit(1);
}

fn piece(t: i32, special: bool) -> u8[>..] {
    var out: u8[>..] = [];
    vocab::token_to_piece(t, out, 0, special);
    return out;
}

fn main() {
    let a = console::utf8_args();
    // show_additional_info
    let info = str("Experimental CLI for multimodal\n\nUsage: ", a[0], " [options] -m <model> --mmproj <mmproj> --image <image> --audio <audio> -p <prompt>\n\n",
                   "  -m and --mmproj are required\n",
                   "  -hf user/repo can replace both -m and --mmproj in most cases\n",
                   "  --image, --audio and -p are optional, if NOT provided, the CLI will run in chat mode\n",
                   "  to disable using GPU for mmproj model, add --no-mmproj-offload\n");
    arg::usage_text.append(info);
    if !arg::parse(a, arg::Example.Mtmd) { exit(1); }
    let p = arg::params;
    if p.mmproj_path.len == 0 {
        write_stdout(info);
        write_stderr("ERR: Missing --mmproj argument\n");
        exit(1);
    }
    // the chat mode (no --image or no -p) is not ported
    if p.image.len == 0 || p.prompt.len == 0 { fail("the chat mode is not ported: give --image and -p"); }
    let model_path = p.model_path;
    let mmproj_path = p.mmproj_path;
    let images = p.image;               // the image paths, each ended by a NUL
    let prompt = p.prompt;
    let system_prompt = p.system_prompt;
    let n_predict = p.n_predict;
    let n_ctx = p.n_ctx;     // 0: the model's, fitted to the memory (common_fit_params)
    let n_threads = if p.n_threads > 0 { p.n_threads as! i32 } else { llama::default_threads() };   // postprocess_cpu_params
    var sp = p.sampling;

    var m = model::Model { .. };
    model::n_gpu_layers = p.n_gpu_layers;
    var c = context::Context { n_threads: n_threads, n_ubatch: min(p.n_batch, p.n_ubatch), .. };
    arg::context_params(c);
    let n_ctx_fit = fit::apply(c, model_path, n_ctx);
    model::load(m, model_path);
    // the LoRA adapters, before the context (common_init_result): without them, no context
    if !adapters::load(m) || !adapters::context_ok(c, m) {
        adapters::no_context();
        // (llama.cpp's program goes on with no context and crashes)
        exit(1);
    }
    context::init(c, m, n_ctx_fit);
    // the control vectors (common_init_from_params), without them if they cannot be, nor the adapters
    if cvec::apply(m) { adapters::apply(); }
    sampler::apply_model_defaults(sp, m.meta);
    var ch = sampler::Chain { .. };
    sampler::init(ch, sp);

    var clip = mtmd::Clip { .. };
    clip.flash_attn = p.flash_attn != arg::FaType.Disabled;
    mtmd::load_clip(clip, mmproj_path, n_threads, p.mmproj_use_gpu);
    mtmd::set_text_rope(m.hp.rope_type);
    if model::has_encoder(m) { mtmd::set_encoder_decoder(model::decoder_start_token(m)); }
    if mtmd::load_audio_encoder(clip) {
        write_stderr("init_audio: audio input is in experimental stage and may have reduced quality:\n    https://github.com/ggml-org/llama.cpp/discussions/13759\n");
    }
    let n_embd_mmproj = if clip.proj != mtmd::Projector.Unknown { mtmd::n_mmproj_embd(clip) } else { mtmd::n_mmproj_embd(mtmd::aclip) };
    guard n_embd_mmproj == model::n_embd_inp(m.hp) else {
        fail(str("mismatch between text model (n_embd = ", model::n_embd_inp(m.hp), ") and mmproj (n_embd = ", n_embd_mmproj, ")"));
    }

    // the chat template (common_chat_templates_init): --chat-template's, else the
    // model's; through Jinja with --jinja, else the built-in one it names
    // (llama-mtmd-cli runs without --jinja by default)
    var tmpl: u8[>..] = [];
    var tool_use: u8[>..] = [];
    if !sampler::meta_str(m.meta, "tokenizer.chat_template", tmpl) { tmpl.clear(); }
    if tmpl.len == 0 && p.chat_template.len == 0 {
        write_stderr("Model does not have chat template.\n");
        write_stderr("  For old llava models, you may need to use '--chat-template vicuna'\n");
        write_stderr("  For MobileVLM models, use '--chat-template deepseek'\n");
        write_stderr("  For Mistral Small 3.1, use '--chat-template mistral-v7'\n");
        exit(1);
    }
    if p.chat_template.len > 0 {
        tmpl.clear();
        tmpl.append(p.chat_template);
    }
    if !sampler::meta_str(m.meta, "tokenizer.chat_template.tool_use", tool_use) { tool_use.clear(); }
    let bos = if vocab::special_bos_id != vocab::TOKEN_NULL { piece(vocab::special_bos_id, true) } else { str("") };
    let eos = if vocab::special_eos_id != vocab::TOKEN_NULL { piece(vocab::special_eos_id, true) } else { str("") };
    var ts, ts_ok = chat_apply::init(tmpl, tool_use, bos, eos, vocab::add_bos, vocab::add_eos);
    if !ts_ok { fail(str("failed to initialize the chat template: ", chat_apply::err)); }

    // a marker before the prompt for each image, unless it has them
    var n_images = 0;
    for b in images { if b == 0 { n_images++; } }
    var content: u8[>..] = [];
    if find(prompt, mtmd::MARKER) < 0 {
        for _ in n_images { content.append(mtmd::MARKER); }
    }
    content.append(prompt);

    var chat_text: u8[>..] = [];
    var chat_msgs: chat_apply::Message[>..] = [];
    var n_past = 0;
    var logits: f32[>..] = [];

    // msgs through the built-in template (common_chat_templates_apply_legacy), into out
    fn legacy_apply(msgs: const chat_apply::Message[:], add_ass: bool, out: u8[>..]&) -> bool {
        var views: chat::Message[>..] = [];
        for k in msgs { views.push(chat::Message { role: k.role, content: k.content }); }
        return chat::apply(tmpl, views, add_ass, out);
    }
    // common_chat_format_single with the built-in template: what msg adds to the chat
    fn legacy_format_single(msg: chat_apply::Message, add_ass: bool, out: u8[>..]&) -> bool {
        var before: u8[>..] = [];
        if chat_msgs.len > 0 && !legacy_apply(chat_msgs, false, before) { return false; }
        var all: chat_apply::Message[>..] = [];
        all.append(chat_msgs);
        all.push(msg);
        var after: u8[>..] = [];
        if !legacy_apply(all, add_ass, after) { return false; }
        if add_ass && before.len > 0 && before[before.len - 1] == '\n' { out.push('\n'); }
        out.append(after[min(before.len, after.len)..]);
        return true;
    }

    // the legacy templates' stop text (models without an end-of-turn token)
    var antiprompt: i32[>..] = [];
    if p.chat_template == "vicuna" { vocab::tokenize("ASSISTANT:", false, true, antiprompt); }
    else if p.chat_template == "deepseek" { vocab::tokenize("###", false, true, antiprompt); }

    // generate_response: n_predict tokens at most, until an end of generation
    // or the generated tokens end with the stop text (check_antiprompt)
    fn generate_response() {
        let n_max = if n_predict < 0 { 1 << 62 } else { n_predict };
        var cands: sampler::Cand[>..] = [];
        var generated: i32[>..] = [];
        for _ in n_max {
            let tok = sampler::sample(ch, cands, logits);
            generated.push(tok);
            sampler::accept(ch, tok);
            let stop = antiprompt.len > 0 && generated.len >= antiprompt.len && generated[generated.len - antiprompt.len..] == antiprompt[..];
            if vocab::is_eog(tok) || stop { write_stdout("\n"); break; }
            write_stdout(piece(tok, true));    // common_token_to_piece: special tokens written
            flush_stdout();
            let pos: i64[..1] = [n_past];
            let seqs: u64[..1] = [1];
            context::decode_seqs(c, m, [tok], pos[..], seqs[..], logits);
            n_past++;
        }
    }

    // a message through the template, its chunks evaluated (eval_message)
    fn eval_message(role: const u8[:], text: const u8[:], with_images: bool) {
        let add_bos = chat_msgs.len == 0;
        let r0 = chat_text.len;
        chat_text.append(role);
        let c0 = chat_text.len;
        chat_text.append(text);
        let msg = chat_apply::Message { role: chat_text[r0..c0], content: chat_text[c0..chat_text.len] };
        var formatted: u8[>..] = [];
        if p.use_jinja {
            if !chat_apply::format_single(ts, chat_msgs, msg, role == "user", formatted) {
                fail(str("failed to apply the chat template: ", chat_apply::err));
            }
        } else if !legacy_format_single(msg, role == "user", formatted) {
            fail("this custom template is not supported, try using --jinja");
        }
        chat_msgs.push(msg);
        mtmd::clear_bitmaps();
        if with_images {
            var start = 0;
            for b, j in images {
                guard b == 0 else { continue; }
                var bytes: u8[>..] = [];
                if !read_file(images[start..j], bytes) || !mtmd::add_bitmap(bytes) {
                    fail(str("failed to load image or audio ", images[start..j]));
                }
                start = j + 1;
            }
        }
        if !mtmd::tokenize(clip, formatted, add_bos) { fail("failed to tokenize the prompt"); }
        let n_batch = 2048;
        fn eval_chunk(ci: i64) {
            let k = mtmd::chunks[ci];
            let last = ci == mtmd::chunks.len - 1;
            if k.kind == mtmd::ChunkKind.Text {
                // mtmd_helper_eval_chunk_single: n_batch tokens at a time
                let toks = mtmd::chunk_text(k);
                var s = 0;
                while s < toks.len {
                    let e = min(s + n_batch, toks.len);
                    var pos: i64[>..] = [];
                    var seqs: u64[>..] = [];
                    for j in e - s { pos.push(n_past + j); seqs.push(1); }
                    // the logits of the prompt's last token alone (logits_last)
                    context::decode_seqs(c, m, toks[s..e], pos, seqs, logits, [], c.n_ubatch, last && e == toks.len);
                    n_past += e - s;
                    s = e;
                }
            } else {
                var embd: f32[>..] = [];
                if k.kind == mtmd::ChunkKind.Audio {
                    mtmd::encode_audio(mtmd::aclip, mtmd::chunk_mel(k), k.nx, embd);
                } else {
                    var img = mtmd::ImageF32 { nx: k.nx, ny: k.ny, buf: [], viewsep: k.viewsep };
                    img.buf.append(mtmd::chunk_image(k));
                    mtmd::encode_image(clip, img, embd);
                }
                if model::has_encoder(m) {
                    // encoder-decoder: the embeddings go to the cross attention, they take no position in the decoder
                    if !context::encode_embd(c, m, embd, k.n) { fail("failed to encode the media"); }
                    guard !last else { fail("the prompt must end with text"); }
                    return;
                }
                var pos: i64[>..] = [];
                var planes: i64[>..] = [];
                mtmd::chunk_positions(clip, k, n_past, pos, planes);
                let causal = k.kind == mtmd::ChunkKind.Audio || !mtmd::use_non_causal(clip);
                context::decode_embd(c, m, embd, pos, 0, logits, c.n_ubatch, causal, planes, false);
                n_past += mtmd::chunk_n_pos(clip, k);
                guard !last else { fail("the prompt must end with text"); }
            }
        }
        var media: i64[>..] = [];
        for k, ci in mtmd::chunks { if k.kind != mtmd::ChunkKind.Text { media.push(ci); } }
        if model::has_encoder(m) && media.len > 1 {
            // the cross attention sees one media chunk, so each one gets its own response,
            // the last one's generated by the caller
            for mi, j in media {
                if j > 0 {
                    context::clear(c);
                    sampler::reset(ch);
                    n_past = 0;
                }
                for k, ci in mtmd::chunks { if k.kind == mtmd::ChunkKind.Text || ci == mi { eval_chunk(ci); } }
                if j + 1 < media.len { generate_response(); }
            }
        } else {
            for ci in mtmd::chunks.len { eval_chunk(ci); }
        }
        write_stdout("\n");
    }

    if system_prompt.len > 0 { eval_message("system", system_prompt, false); }
    eval_message("user", content, true);

    generate_response();
    write_stdout("\n\n");
}
