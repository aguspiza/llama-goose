// llama.cpp's llama-server: an HTTP server with llama.cpp's and OpenAI's
// APIs for one model. HTTP is goose-http's, through Plod: its worker
// threads take the connections and answer /health and CORS preflights; the
// main thread loads the model and serves the other requests, which the
// workers send it as Plod jobs. Those that generate each take a slot, 4 by
// default: the main thread runs the slots at work together, their tokens in
// one batch after another, in one KV cache they share, and keeps each
// request's state while it works on another's (with -np, each slot has a
// stream of the cache to itself, as llama-server without -kvu). The cache keeps each slot's
// last prompt, so that a request that starts as one of them reuses it. A
// client that goes away stops its generation. A model whose cache holds one
// sequence (T5) has one slot.
//   server -m model.gguf [--host 127.0.0.1] [--port 9931] [-c n_ctx] [-np slots] [-kvu] ...
// The arguments are llama-server's (common/arg; -h lists them).
// Images: --mmproj file (-hf finds one beside the model, unless --no-mmproj), [--media-path dir] for file:// URLs.
// No -c (or -c 0): the model's context, fitted to the memory with -fit on|off, -fitt MiB, -fitc n: common/fit.
// Routes: /health, /props, /models, /completion(s), /v1/completions,
// /v1/chat/completions, /apply-template, /tokenize, /detokenize.
// With an mmproj, the chat's image_url parts and /completion's multimodal_data
// are images in the prompt (data: and base64; not http URLs yet).
// port-of: tools/server/server.cpp tools/server/server-context.cpp tools/server/server-task.cpp
// port-of: tools/server/server-common.cpp tools/server/server-schema.cpp tools/server/server-chat.cpp
// port-of: tools/server/main.cpp tools/server/server-slot-sched.cpp (get_reuse, get_shareable_prefix, the slot's choice, select_donor)
// port-of: tools/server/server-stream.cpp
// port-of: tools/server/server-models.cpp (the router: its models, load, unload, the proxy, the children's monitor, /models/sse; not downloads, spawn or remove) tools/server/server-models-sched.cpp
// port-of: common/common.cpp (common_init_from_params' warmup)
import std;
import os;
import exception;
import slice_pool;
import base64;
import binary;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import ggml.gguf;
import llama from "../llama";
import platform from "../llama/platform";
import llama.vocab;
import llama.model;
import llama.backend;
import llama.context;
import llama.sampler;
import llama.grammar;
import llama.trigger_regex;
import common from "../common";
import common.jinja;
import common.peg;
import common.utf8;
import common.console;
import common.jdoc;
import common.json_schema;
import common.download;
import common.fit;
import common.arg;
import common.cvec;
import common.adapters;
import llama.lora;
import common.embd;
import common.speculative;
import common.number;
import common.chat_render;
import common.tts_prompt;
import common.chat_peg;
import common.chat_apply;
import common.preset;
import mtmd from "../mtmd";
import net from "./net";
import stash from "./stash";
import http from "github.com/kaitk/goose-http@v0.5.16";
import http.shared;
import plod from "github.com/kaitk/plod@067b57c804435ea9479d58ba55e3cc103788a151";
import proc from "./proc";

let BUILD_INFO = "b0-goose";

// task_response_type
enum ResponseKind { None, OaiCmpl, OaiChat, Anthropic, OaiResp, OaiEmbd, OaiAsr }

// server_task_type, of the tasks the port serves: only slots of one kind share a batch (can_batch_with)
enum TaskKind { Completion, Infill, Embedding, Rerank }

// stop_type
enum Stop { None, Eos, Word, LimitToken, LimitContext, LimitIndent, LimitTime }

// error_type
enum ErrorKind {
    InvalidRequest, Authentication, NotFound, Server, Permission, NotSupported, Unavailable,
    ExceedContext,
}

fn die(msg: const u8[:]) {
    write_stderr(str("error: ", msg, "\n"));
    exit(1);
}

// The log, on stdout, flushed line by line.
fn log(msg: const u8[:]) { write_stdout(msg); write_stdout("\n"); flush_stdout(); }

//
// the model and the server's settings
//

var m = model::Model { .. };
var c = context::Context { .. };
var ch = sampler::Chain { .. };
var base_sp = sampler::Params { .. };   // the sampling defaults, the command line's
var base_n_predict = -1;
var base_n_keep = 0;
var base_n_cache_reuse = 0;              // --cache-reuse, 0 when the context cannot shift
var ctx_shift = false;                   // --context-shift
var base_stops: u8[>..] = [];           // --reverse-prompt, each ended by a NUL
var base_grammar: u8[>..] = [];         // --grammar or --json-schema's
var base_grammar_type = arg::GrammarType.None;
var base_json_schema: u8[>..] = [];     // --json-schema: a chat request's when it sets none
var n_batch = 2048;
var model_path: u8[>..] = [];
var model_name: u8[>..] = [];
var static_dir: u8[>..] = [];           // --path: the files served under /, such as the web UI
var use_jinja = true;
var reasoning_format = chat_render::ReasoningFormat.Deepseek;
var enable_thinking = true;
var prefill_assistant = true;
var chat_input_special = true;       // false: the user input of a chat prompt tokenized without special tokens
var ts = chat_apply::Templates { .. };
var tmpl_src: u8[>..] = [];             // the chat templates' sources, for /props
var tmpl_tool_src: u8[>..] = [];
var bos_text: u8[>..] = [];
var eos_text: u8[>..] = [];
var ftype_name: u8[>..] = [];
var n_params = 0;
var model_size = 0;

// --mmproj: images in the prompts, through mtmd (llama-server's mctx)
var mmproj_path: u8[>..] = [];
var mm = false;
// the mmproj's vision encoder (chat_params.allow_image); its audio one is mtmd::has_audio
fn mm_vision() -> bool { mm && clip.proj != mtmd::Projector.Unknown }
var clip = mtmd::Clip { .. };
// the mmproj's speech generator (mtmd_cap.audio_gen), for /tts and /v1/audio/speech: Kokoro's or
// Soprano's alone (no encoder), or LFM3-Audio's beside its encoders; tts_chat: the model chats too
// (mtmd_cap.chat), which a TTS model without a chat template does not
enum TtsKind { None, Kokoro, Soprano, Lfm3, Qwen3, TinyVoca, Chatterbox, Pocket, Reverb }
var tts_audio_in = false;    // Chatterbox: its speaker encoder, an audio input llama-server reports (not ported: refused)
var tts_kind = TtsKind.None;
var tts_gen = mtmd::NamedGen { .. };
var tts_lfm3 = mtmd::GenAudio { .. };
var tts_tv_pro = model::Model { .. };   // tiny-voca's prosody and acoustic stacks
var tts_tv_aco = model::Model { .. };
var tts_chat = true;
var media_marker: u8[>..] = [];         // what stands for an image in a prompt's text (get_media_marker)
var chat_marker: u8[>..] = [];          // a chat's own, new for each request (get_media_marker(false))
// a transcription's (allow_media_marker_parts): a media_marker part stands for its form's file, the part form_file_at
var marker_parts = false;
var form_file_at = -1;
var slot_save_path: u8[>..] = [];       // --slot-save-path, ending with a separator: where slots are saved
var media_path: u8[>..] = [];           // --media-path, ending with a separator: where file:// URLs are
var media_allow_private_urls = false;   // --media-allow-private-urls: http(s) URLs of local or private addresses too

// An image in a prompt (server_tokens' media chunk): n tokens from position
// at, TOKEN_NULL in the prompt's tokens; id, the SHA-256 of its file. Those
// of the request (t_media) are its chunk of mtmd's chunks; those in the
// slots' tokens (medias) have the embeddings not decoded yet in media_embd
// (embd_len 0 once they are). n_pos: the positions it takes in the text
// model (mtmd_input_chunk_get_n_pos), n but under M-RoPE; nx, ny: its size;
// image: its index among its prompt's images (HunyuanVL's XD-RoPE); audio:
// an audio chunk, nx frames of ny mels.
struct Media { slot: i64, at: i64, n: i64, id: u8[..64], chunk: i64, embd_at: i64, embd_len: i64, n_pos: i64, nx: i64, ny: i64,
               image: i64 = 0, audio: bool = false, viewsep: bool = false }   // viewsep: deepseekocr's overview
var t_media: Media[>..] = [];
var medias: Media[>..] = [];
var media_embd = slice_pool<f32> {};

fn embd_of(md: Media) -> f32[:] { media_embd.items[md.embd_at..md.embd_at + md.embd_len] }

// Whether slot s's tokens hold an image (n_media).
fn has_media(s: i64) -> bool {
    for md in medias { if md.slot == s { return true; } }
    return false;
}

// The one of list (of slot s's) that starts at pos, or -1.
fn media_at(list: const Media[:], s: i64, pos: i64) -> i64 {
    for md, i in list { if md.slot == s && md.at == pos { return i; } }
    return -1;
}

// The chunk md stands for, to take its positions (mtmd's, rebuilt).
fn chunk_of(md: Media) -> mtmd::Chunk {
    return mtmd::Chunk { kind: if md.audio { mtmd::ChunkKind.Audio } else { mtmd::ChunkKind.Image }, at: 0, n: md.n, nx: md.nx, ny: md.ny,
                         media: md.image };
}

// A chunk's pixels or mel (data, as mtmd's chunk holds them) into the embeddings
// (mtmd_encode_chunk): through the audio encoder for an audio chunk.
fn encode_media(audio: bool, nx: i64, ny: i64, data: const f32[:], embd: f32[>..]&, viewsep: bool = false) {
    if audio {
        mtmd::encode_audio(mtmd::aclip, data, nx, embd);
        return;
    }
    var img = mtmd::ImageF32 { nx: nx, ny: ny, buf: [], viewsep: viewsep };
    img.buf.append(data);
    mtmd::encode_image(clip, img, embd);
}

// The data of chunk k (its pixels or mel), and their number for nx by ny.
fn chunk_data(k: mtmd::Chunk) -> const f32[:] { if k.kind == mtmd::ChunkKind.Audio { mtmd::chunk_mel(k) } else { mtmd::chunk_image(k) } }
fn data_len(audio: bool, nx: i64, ny: i64) -> i64 { if audio { nx * ny } else { nx * ny * 3 } }

// The prompt's tokens from mtmd's chunks: an image's n tokens TOKEN_NULL, and the image in t_media.
fn tokens_of_chunks(out: i32[>..]&) {
    for k, ci in mtmd::chunks {
        if k.kind == mtmd::ChunkKind.Text { out.append(mtmd::chunk_text(k)); continue; }
        var md = Media { slot: -1, at: out.len, n: k.n, id: "", chunk: ci, embd_at: 0, embd_len: 0,
                         n_pos: mtmd::chunk_n_pos(clip, k), nx: k.nx, ny: k.ny, image: k.media,
                         audio: k.kind == mtmd::ChunkKind.Audio, viewsep: k.viewsep };
        for x in mtmd::bitmap_id(k.media) {
            md.id.push("0123456789abcdef"[x >> 4]);
            md.id.push("0123456789abcdef"[x & 15]);
        }
        t_media.push(md);
        for _ in k.n { out.push(vocab::TOKEN_NULL); }
    }
}

// server_tokens::pos_next(idx): the position of slot s's token idx, past
// the positions of the images before it.
fn pos_of(s: i64, idx: i64) -> i64 {
    var p = idx;
    for md in medias { if md.slot == s && md.at < idx { p += md.n_pos - md.n; } }
    return p;
}

// server_tokens::size_up_to_pos(pos): how many of slot s's tokens take the
// positions before pos, an image whole once it starts there (with an mmproj,
// at least one token).
fn idx_of(s: i64, pos: i64) -> i64 {
    guard mm else { return min(pos, slots[s].n); }
    var idx = 0;
    var p = 0;
    while idx < slots[s].n {
        let j = if slot_tokens[s * c.n_ctx_seq + idx] == vocab::TOKEN_NULL { media_at(medias, s, idx) } else { -1 };
        if j >= 0 {
            p += medias[j].n_pos;
            idx += medias[j].n;
        } else {
            p++;
            idx++;
        }
        if p >= pos { break; }
    }
    return idx;
}

// keep_first's rule: the prompt is not cut inside an image, but before it.
fn media_floor(n: i64) -> i64 {
    for md in t_media { if md.at < n && n < md.at + md.n { return md.at; } }
    return n;
}

// The images of slot s from position n on forgotten, with their embeddings.
fn drop_media(s: i64, n: i64) {
    var j = 0;
    for i in medias.len {
        let md = medias[i];
        if md.slot == s && md.at >= n {
            if md.embd_len > 0 { media_embd.free_slice(embd_of(md)); }
            continue;
        }
        medias[j] = md;
        j++;
    }
    while medias.len > j { medias.pop(); }
}

// get_common_prefix: how many first tokens a (its images those of la's
// owner oa) and b (lb's, ob) share; an image is the same when its id and
// its number of tokens are.
fn media_prefix(a: const i32[:], la: const Media[:], oa: i64, b: const i32[:], lb: const Media[:], ob: i64) -> i64 {
    var i = 0;
    while i < a.len && i < b.len {
        if a[i] == vocab::TOKEN_NULL && b[i] == vocab::TOKEN_NULL {
            let ja = media_at(la, oa, i);
            let jb = media_at(lb, ob, i);
            guard ja >= 0 && jb >= 0 && la[ja].n == lb[jb].n && la[ja].id == lb[jb].id else { return i; }
            i += la[ja].n;
            continue;
        }
        guard a[i] == b[i] else { return i; }
        i++;
    }
    return i;
}

// How many of the prompt's first tokens slot s has.
fn common_prefix(s: i64, prompt: const i32[:]) -> i64 { media_prefix(tokens_of(s), medias, s, prompt, t_media, -1) }

// fs_validate_filename, allow_subdirs: a relative path that does not climb out.
fn media_file_ok(p: const u8[:]) -> bool {
    guard p.len > 0 && p[0] != '/' && p[0] != '\\' && find(p, ":") < 0 else { return false; }
    var start = 0;
    for i in p.len + 1 {
        guard i == p.len || p[i] == '/' || p[i] == '\\' else { continue; }
        let part = p[start..i];
        if part.len == 0 || part == "." || part == ".." { return false; }
        start = i + 1;
    }
    return true;
}

// server_resolve_public_addr: the first address host resolves to, every
// one of them public unless --media-allow-private-urls.
fn resolve_public_addr(host: const u8[:]) -> u8[>..] {
    let addrs = net::resolve(host);
    if addrs.len == 0 { fail(ErrorKind.InvalidRequest, str("cannot resolve host: ", host)); }
    var first: u8[>..] = [];
    each_split(addrs, '\n') { a =>
        if a.len > 0 {
            if !media_allow_private_urls && !net::addr_is_public(a) { fail(ErrorKind.InvalidRequest, str("host is not a public address: ", host)); }
            if first.len == 0 { first.append(a); }
        }
    };
    return first;
}

// handle_media: an image's file, from a URL of http(s) (downloaded, 10 MB at
// most), data: (base64), file:// (under --media-path) or bare base64, decoded
// into mtmd's next bitmap. A file that is no image fails with decode_kind:
// the chat's tokenizing catches it (a 400), the embeddings' does not (a 500).
fn load_media(url: const u8[:], decode_kind: ErrorKind = ErrorKind.InvalidRequest) {
    var data: u8[>..] = [];
    if starts_with(url, "http") {
        srv_log("handle_media", str("downloading image from '", url, "'"));
        var err: u8[>..] = [];
        let status, e = download::remote_get_content(url, 1024 * 1024 * 10, 10, data, err) { host => resolve_public_addr(host) };
        if e != download::UrlError.None {
            fail(if e == download::UrlError.InvalidArgument { ErrorKind.InvalidRequest } else { ErrorKind.Server }, err);
        }
        if status < 200 || status >= 300 { fail(ErrorKind.Server, "Failed to download image"); }
        srv_log("handle_media", str("downloaded ", data.len, " bytes"));
    } else if starts_with(url, "file://") {
        if media_path.len == 0 { fail(ErrorKind.InvalidRequest, "file:// URLs are not allowed unless --media-path is specified"); }
        let file = url[7..];
        if !media_file_ok(file) { fail(ErrorKind.InvalidRequest, str("file path is not allowed: ", file)); }
        if !read_file(str(media_path, file), data) { fail(ErrorKind.InvalidRequest, str("file does not exist or cannot be opened: ", file)); }
    } else if starts_with(url, "data:") {
        let comma = find(url, ",");
        if comma < 0 || find(url[comma + 1..], ",") >= 0 { fail(ErrorKind.InvalidRequest, "Invalid uri-encoded base64 value"); }
        let head = url[..comma];
        if !starts_with(head, "data:image/") && !starts_with(head, "data:video/") && !starts_with(head, "data:audio/") {
            fail(ErrorKind.InvalidRequest, str("Invalid uri format: ", head));
        }
        if !ends_with(head, "base64") { fail(ErrorKind.InvalidRequest, "uri must be base64 encoded"); }
        base64::decode(data, url[comma + 1..]);
    } else {
        // a runtime_error: a 500
        if !base64::decode(data, url) || data.len == 0 { fail(ErrorKind.Server, "Invalid base64 value"); }
    }
    add_file(data, decode_kind);
}

// The request's media files as they came, decoded only when its prompt is
// tokenized (load_mtmd_bitmaps), after the chat's markers are counted; each
// with the kind of error its decoding fails with.
var media_bytes: u8[>..] = [];
var media_ends: i64[>..] = [];
var media_kinds: ErrorKind[>..] = [];

fn add_file(data: const u8[:], kind: ErrorKind = ErrorKind.InvalidRequest) {
    media_bytes.append(data);
    media_ends.push(media_bytes.len);
    media_kinds.push(kind);
}

fn clear_media() {
    media_bytes.clear();
    media_ends.clear();
    media_kinds.clear();
    mtmd::clear_bitmaps();
}

// load_mtmd_bitmaps (mtmd_helper_bitmap_init_from_buf): the files decoded, or the request fails.
fn load_files() {
    for end, i in media_ends {
        let at = if i == 0 { 0 } else { media_ends[i - 1] };
        if !mtmd::add_bitmap(media_bytes[at..end]) { fail(media_kinds[i], "Failed to load image or audio file"); }
    }
    media_bytes.clear();
    media_ends.clear();
    media_kinds.clear();
}

// process_mtmd_prompt: the prompt's text, with its markers, into tokens and
// images; chat (tokenize_chat_prompt): its markers counted first, one for each file.
fn mtmd_prompt(text: const u8[:], marker: const u8[:], out: i32[>..]&, kind: ErrorKind = ErrorKind.InvalidRequest, chat: bool = false) {
    if chat {
        var n_media = 0;
        var i = if marker.len > 0 { find(text, marker) } else { -1 };
        while i >= 0 {
            n_media++;
            let j = find(text[i + marker.len..], marker);
            i = if j < 0 { -1 } else { i + marker.len + j };
        }
        if n_media != media_ends.len {
            fail(ErrorKind.InvalidRequest, str("number of media markers in the prompt (", n_media, ") does not match number of media files (", media_ends.len, ")"));
        }
    }
    load_files();
    if !mtmd::tokenize(clip, text, true, marker) { fail(kind, "Failed to tokenize prompt"); }
    if vocab::byte_missed {
        vocab::byte_missed = false;
        fail(ErrorKind.Server, "unordered_map::at");
    }
    if model::has_encoder(m) {
        // the cross attention reads the output of one encode, a long audio gives one media chunk per segment
        var n_media = 0;
        for k in mtmd::chunks { if k.kind != mtmd::ChunkKind.Text { n_media++; } }
        if n_media > 1 { fail(ErrorKind.InvalidRequest, "this encoder-decoder model takes a single media chunk, the audio may be too long"); }
    }
    tokens_of_chunks(out);
}

// oaicompat_content_load_media, for a content part of type ty: an image
// loaded (true), audio and video refused (runtime_errors: 500s); false for
// a part that is no media.
fn load_media_part(part: i64, ty: const u8[:], decode_kind: ErrorKind) -> bool {
    if ty == "image_url" {
        if !mm_vision() { fail(ErrorKind.Server, "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj"); }
        let iu = jdoc::get(part, "image_url");
        load_media(if jdoc::is_obj(iu) { jdoc::get_str(iu, "url", "") } else { "" }, decode_kind);
        return true;
    }
    if ty == "input_audio" {
        if !mtmd::has_audio { fail(ErrorKind.Server, "audio input is not supported - hint: if this is unexpected, you may need to provide the mmproj"); }
        // its data or url, as an image's url ("format" not needed)
        let ia = jdoc::get(part, "input_audio");
        let url = if jdoc::is_obj(ia) { jdoc::get_str(ia, "data", jdoc::get_str(ia, "url", "")) } else { "" };
        load_media(url, decode_kind);
        return true;
    }
    if ty == "input_video" || ty == "video_url" {
        fail(ErrorKind.Server, "video input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
    }
    return false;
}

// A slot: one of the requests served together, and the tokens it leaves in
// the KV cache, as the sequence of the slot's number, for the next request
// that starts as they do.
struct Slot {
    busy: bool = false,             // serving a request
    generating: bool = false,       // its prompt is in the cache: it samples
    n: i64 = 0,                     // its tokens, in slot_tokens: the prompt, then those generated
    n_kv: i64 = 0,                  // how many of them the cache has
    used_at: i64 = -1,              // when its last request ended
    out: i64 = -1,                  // in a step: the batch's token whose logits it samples from
    reply: http::MailAddress = http::MailAddress { .. },    // its client, to see whether it is still there
    state_at: i64 = 0,              // its request's state in states, while another's is in the globals
    state_len: i64 = 0,
    task: i64 = -1,                 // its request's number
    last_user: i64 = -1,            // where the prompt's last user message starts, -1 for none
    n_system: i64 = -1,             // and its first one: the tokens before it are the system prompt's
    // paused because the unified KV cache was full: its first preempt_n tokens to decode again,
    // then it goes on; preempt_epoch the releases seen when it was paused
    paused: bool = false,
    preempt_n: i64 = 0,
    preempt_epoch: i64 = 0,
    // prompt sharing: n_task its request's prompt tokens, can_donate whether another request may copy
    // them; donor the busy slot it waits for, until that one's task donor_task has its first n_donor
    // tokens, then copies them; meanwhile its prompt is wait_at..wait_at + wait_len of wait_prompts
    n_task: i64 = 0,
    can_donate: bool = false,
    shares_cells: bool = false,     // cells copied from or to another slot, which a shift would move for both
    alora_start: i64 = -1,          // aLoRA: where its invocation starts in the prompt (alora_invocation_start)
    sess: i64 = -1,                 // its stream's session (the uid), -1 none
    donor: i64 = -1,
    n_split: i64 = -1,              // exact prompt sharing: its prompt stops there, for a waiting slot to copy the state (n_tokens_split)
    donor_task: i64 = -1,
    n_donor: i64 = 0,
    wait_at: i64 = 0,
    wait_len: i64 = 0,
    wchunks_at: i64 = 0,            // and its images' chunks (mtmd's chunks and pixels, stashed) in wait_chunks
    wchunks_len: i64 = 0,
    // speculative decoding: its draft is the n_draft tokens after its n in slot_tokens, whose logits
    // follow out's; replay when it is what was right of the last one, decoded again from the state
    // before it (a recurrent state cannot forget its last tokens)
    n_draft: i64 = 0,
    replay: bool = false,
    n_remaining: i64 = -1,          // the tokens its request can still generate, -1 no limit
    n_drafted: i64 = 0,             // the tokens drafted in it, and those the model gave too
    n_accepted: i64 = 0,
    kind: TaskKind = TaskKind.Completion,   // its request's task
    embd_req: i64 = -1,             // an embeddings request's task: the request (embd_reqs' id), and its input
    embd_index: i64 = 0,
    // GET /slots: whether it has had a task (task_prev), that task's parameters (task_params::to_json
    // with only_metrics) in slot_params, and has_next_token, which only a token or a stop changes
    has_task: bool = false,
    params_at: i64 = 0,
    params_len: i64 = 0,
    has_next_token: bool = true,
    // /metrics: its request's tokens generated and the time it took, the drafts it verified
    gen_n: i64 = 0,
    gen_us: i64 = 0,
    n_verif: i64 = 0,
}
var slots: Slot[>..] = [];
var slot_acc_pos: i64[>..] = [];    // each slot's drafts accepted up to each position (n_accepted_per_pos)
var slot_params = slice_pool<u8> {};
var slot_tokens: i32[>..] = [];     // room for c.n_ctx_seq tokens for each slot

//
// LoRA adapters (--lora): a config is a scale for each adapter loaded
// (common_adapter_lora_info's; the adapters are the same everywhere): the
// server's (params_base.lora_adapters, which POST /lora-adapters sets), the
// disk cache's (those of the start), each slot's (slot.lora) and its cached
// state's (slot.prompt.lora), each RAM cache entry's, and the task's
// (get_task_lora): the request's own (task.params.lora, by id) if it gives
// one. An aLoRA adapter (one with invocation tokens) applies from where
// they last start in the prompt: the tokens before it are processed
// without it, and a state of them is kept across its configs.
//
var lora_global: f32[>..] = [];
var lora_disk: f32[>..] = [];
var slot_lora: f32[>..] = [];       // lora::n_adapters() for each slot
var slot_prompt_lora: f32[>..] = [];
var cache_loras = slice_pool<f32> {};
var t_lora_ids: i64[>..] = [];      // the request's, by id (a std::map<int, float>)
var t_lora_vals: f32[>..] = [];
var t_lora: f32[>..] = [];

fn n_lora() -> i64 { lora::n_adapters() }
fn lora_of(s: i64) -> f32[:] { slot_lora[s * n_lora()..(s + 1) * n_lora()] }
fn prompt_lora_of(s: i64) -> f32[:] { slot_prompt_lora[s * n_lora()..(s + 1) * n_lora()] }

// are_lora_equal: the same scales (the adapters are)
fn lora_eq(a: const f32[:], b: const f32[:]) -> bool {
    guard a.len == b.len else { return false; }
    for x, i in a { if x != b[i] { return false; } }
    return true;
}

// common_set_adapter_lora: config cfg applied to the context
fn apply_lora(cfg: const f32[:]) {
    var ids: i64[>..] = [];
    for k in cfg.len { ids.push(k); }
    context::set_loras(ids, cfg);
}

// lora_all_alora: the adapters of a scale are all aLoRAs, and there is one
fn lora_all_alora(cfg: const f32[:]) -> bool {
    var found = false;
    for x, k in cfg {
        guard x != 0.0 else { continue; }
        if lora::alora_n[k] == 0 { return false; }
        found = true;
    }
    return found;
}

// lora_get_enabled_ids: those of a scale above 0
fn lora_enabled(cfg: const f32[:], ids: i64[>..]&) {
    ids.clear();
    for x, k in cfg { if x > 0.0 { ids.push(k); } }
}

// lora_should_clear_cache: a state of config cur is of no use to config
// next, but going from none or aLoRAs to aLoRAs
fn lora_should_clear(cur: const f32[:], next: const f32[:]) -> bool {
    guard !lora_eq(cur, next) else { return false; }
    var en: i64[>..] = [];
    lora_enabled(cur, en);
    return !(en.len == 0 || lora_all_alora(cur)) || !lora_all_alora(next);
}

// get_task_lora: the request's config (construct_lora_list: the adapters it
// does not name at 0), or the server's
fn task_lora() {
    t_lora.clear();
    if t_lora_ids.len == 0 { t_lora.append(lora_global); return; }
    for k in n_lora() {
        var v: f32 = 0.0;
        for id, j in t_lora_ids { if id == k { v = t_lora_vals[j]; } }
        t_lora.push(v);
    }
}

// parse_lora_request: [{id, scale}], json_value's defaults -1 and 0; a
// later entry for an id replaces the one before, the ids in their order
fn parse_lora(v: i64, ids: i64[>..]&, vals: f32[>..]&) {
    ids.clear();
    vals.clear();
    for i in jdoc::len(v) {
        let e = jdoc::at(v, i);
        let id = jdoc::get_int(e, "id", -1);
        let scale = jdoc::get_num(e, "scale", 0.0) as f32;
        var j = 0;
        while j < ids.len && ids[j] < id { j++; }
        if j < ids.len && ids[j] == id { vals[j] = scale; continue; }
        ids.push(id);
        vals.push(scale);
        var q = ids.len - 1;
        while q > j {
            ids[q] = ids[q - 1];
            vals[q] = vals[q - 1];
            q--;
        }
        ids[j] = id;
        vals[j] = scale;
    }
}

// the scales of a cache entry's config (an empty one without adapters)
fn entry_lora(e: CacheEntry) -> const f32[:] { if n_lora() == 0 { slot_lora[..0] } else { cache_loras.items[e.lora_at..e.lora_at + n_lora()] } }
fn lora_keep(cfg: const f32[:]) -> i64 { if cfg.len == 0 { 0 } else { cache_loras.items.range_index(cache_loras.alloc_copy(cfg)) } }
fn lora_free(e: CacheEntry) { if n_lora() > 0 { cache_loras.free_slice(cache_loras.items[e.lora_at..e.lora_at + n_lora()]); } }

fn tokens_of(s: i64) -> const i32[:] { slot_tokens[s * c.n_ctx_seq..s * c.n_ctx_seq + slots[s].n] }

//
// errors: what a request fails with, thrown to the route's handler
//

struct Fail { kind: ErrorKind }
var fail_msg: u8[>..] = [];

fn fail(kind: ErrorKind, msg: const u8[:]) {
    fail_msg.clear();
    fail_msg.append(msg);
    exception::throw(Fail { kind: kind });
}

fn error_code(kind: ErrorKind) -> i64 {
    return match kind {
        InvalidRequest => 400, Authentication => 401, NotFound => 404, Server => 500,
        Permission => 403, NotSupported => 501, Unavailable => 503, ExceedContext => 400,
    };
}

fn error_type_name(kind: ErrorKind) -> const u8[:] {
    return match kind {
        InvalidRequest => "invalid_request_error", Authentication => "authentication_error",
        NotFound => "not_found_error", Server => "server_error", Permission => "permission_error",
        NotSupported => "not_supported_error", Unavailable => "unavailable_error",
        ExceedContext => "exceed_context_size_error",
    };
}

// The prompt's tokens and the slot's context of a request that exceeds it
// (server_task_result_error's n_prompt_tokens and n_ctx).
var exceed_n_prompt = 0;
var exceed_n_ctx = 0;

// format_error_response; the sizes too when the context is exceeded
fn error_json(out: u8[>..]&, kind: ErrorKind, msg: const u8[:]) {
    out.append("{\"code\":");
    jdoc::put_int(out, error_code(kind));
    out.append(",\"message\":");
    jdoc::put_str(out, msg);
    out.append(",\"type\":");
    jdoc::put_str(out, error_type_name(kind));
    if kind == ErrorKind.ExceedContext {
        out.append(",\"n_prompt_tokens\":");
        jdoc::put_int(out, exceed_n_prompt);
        out.append(",\"n_ctx\":");
        jdoc::put_int(out, exceed_n_ctx);
    }
    out.push('}');
}

// A slot's context (n_ctx_slot): its stream's cells, at most the model's
// training context.
// n_ctx_slot: a slot's context, capped by --kv-unified-per-slot and by the model's training context
fn n_ctx_slot() -> i64 {
    let per_slot = arg::params.kv_unified_per_slot;
    return min(if per_slot > 0 { min(c.n_ctx_seq, per_slot) } else { c.n_ctx_seq }, m.hp.n_ctx_train);
}

//
// writing JSON: a member or an element is preceded by a comma unless it
// is the first in its container
//

fn sep(o: u8[>..]&) {
    if o.len > 0 && o[o.len - 1] != '{' && o[o.len - 1] != '[' && o[o.len - 1] != ':' { o.push(','); }
}
fn k(o: u8[>..]&, name: const u8[:]) { sep(o); jdoc::put_str(o, name); o.push(':'); }
fn ks(o: u8[>..]&, name: const u8[:], v: const u8[:]) { k(o, name); jdoc::put_str(o, v); }
fn ki(o: u8[>..]&, name: const u8[:], v: i64) { k(o, name); jdoc::put_int(o, v); }
fn kf(o: u8[>..]&, name: const u8[:], v: f32) { k(o, name); jdoc::put_f32(o, v); }
fn kd(o: u8[>..]&, name: const u8[:], v: f64) { k(o, name); jdoc::put_num(o, v); }
fn kb(o: u8[>..]&, name: const u8[:], v: bool) { k(o, name); jdoc::put_bool(o, v); }
fn kraw(o: u8[>..]&, name: const u8[:], v: const u8[:]) { k(o, name); o.append(v); }
fn es(o: u8[>..]&, v: const u8[:]) { sep(o); jdoc::put_str(o, v); }
fn ei(o: u8[>..]&, v: i64) { sep(o); jdoc::put_int(o, v); }

// A list of strings, each ended by a NUL, as a JSON array.
fn str_list(o: u8[>..]&, list: const u8[:]) {
    o.push('[');
    var start = 0;
    for b, i in list {
        if b == 0 { es(o, list[start..i]); start = i + 1; }
    }
    o.push(']');
}

fn list_count(list: const u8[:]) -> i64 {
    var n = 0;
    for b in list { if b == 0 { n++; } }
    return n;
}

//
// tokens
//

fn piece(t: i32, special: bool) -> u8[>..] {
    var out: u8[>..] = [];
    vocab::token_to_piece(t, out, 0, special);
    return out;
}

// common_detokenize(tokens, special)
fn detokenize(tokens: const i32[:], special: bool) -> u8[>..] {
    var out: u8[>..] = [];
    vocab::detokenize(tokens, false, special, out);
    return out;
}

// validate_utf8: the length of text without an incomplete character at its end.
fn utf8_complete(text: const u8[:]) -> i64 {
    let len = text.len;
    for i in 1..min(4, len) + 1 {
        let ch0 = text[len - i];
        if (ch0 & 0xE0) == 0xC0 { if i < 2 { return len - i; } }
        else if (ch0 & 0xF0) == 0xE0 { if i < 3 { return len - i; } }
        else if (ch0 & 0xF8) == 0xF0 { if i < 4 { return len - i; } }
    }
    return len;
}

// vocab::tokenize; a byte with no token (std::out_of_range from llama.cpp's
// token_to_id.at) fails the request with its message, a 500
fn tokenize(text: const u8[:], add_special: bool, parse_special: bool, out: i32[>..]&) {
    vocab::tokenize(text, add_special, parse_special, out);
    if vocab::byte_missed {
        vocab::byte_missed = false;
        fail(ErrorKind.Server, "unordered_map::at");
    }
}

// tokenize_mixed: a string, or an array of strings and token ids; the
// special tokens added before the first element only.
fn tokenize_mixed(v: i64, add_special: bool, parse_special: bool, out: i32[>..]&) {
    if jdoc::is_str(v) {
        tokenize(jdoc::str_of(v), add_special, parse_special, out);
        return;
    }
    guard jdoc::is_arr(v) else { fail(ErrorKind.InvalidRequest, "\"prompt\" elements must be a string, a list of tokens, a JSON object containing a prompt string, or a list of mixed strings & tokens."); }
    var first = true;
    for i in jdoc::len(v) {
        let e = jdoc::at(v, i);
        if jdoc::is_str(e) {
            var part: i32[>..] = [];
            tokenize(jdoc::str_of(e), first && add_special, parse_special, part);
            out.append(part);
        } else if jdoc::is_int(e) {
            out.push(jdoc::int_of(e) as! i32);
        } else {
            fail(ErrorKind.InvalidRequest, "\"prompt\" elements must be a string, a list of tokens, a JSON object containing a prompt string, or a list of mixed strings & tokens.");
        }
        first = false;
    }
}

//
// a task's parameters (task_params), from the request (server-schema.cpp)
//

struct LogitBias { token: i32, bias: f32 }

var t_res_type = ResponseKind.None;
var t_kind = TaskKind.Completion;
// an embedding task: its normalization, the vectors in base64, and the model it names
var t_embd_norm = 2;
var t_embd_b64 = false;
var t_embd_model: u8[>..] = [];
var t_stream = false;
var t_include_usage = false;
var t_timings_per_token = false;
var t_return_tokens = false;
var t_cache_prompt = true;
var t_n_predict = -1;
var t_n_keep = 0;
var t_n_cache_reuse = 0;
var t_id_slot = -1;                 // the slot the request asks for (id_slot), -1 any
var t_n_discard = 0;
var t_n_indent = 0;
var t_max_predict_ms = -1;
var t_sp = sampler::Params { .. };
var t_ignore_eos = false;
var t_post_probs = false;           // post_sampling_probs: the probabilities after the samplers
var chat_n_probs = -1;              // a chat's logprobs: its top_logprobs, the request's n_probs
var t_stops: u8[>..] = [];              // each ended by a NUL
var t_logit_bias: LogitBias[>..] = [];
var t_grammar: u8[>..] = [];
var t_grammar_lazy = false;
var t_grammar_type = arg::GrammarType.None;  // a user's grammar is not prefilled
var t_trig_types: chat_render::Trigger[>..] = [];
var t_trig_values: u8[>..] = [];        // each ended by a NUL
var t_trig_tokens: i32[>..] = [];       // the token of a TOKEN trigger, else -1
// the reasoning budget: its tokens (-1 unlimited), the start tag's tokens,
// the end tags' (t_rb_end_lens[i] tokens each), the tokens forced past it,
// and whether a request may end the reasoning (reasoning_control)
var t_rb_tokens = -1;
var t_rb_start: i32[>..] = [];
var t_rb_ends: i32[>..] = [];
var t_rb_end_lens: i64[>..] = [];
var t_rb_forced: i32[>..] = [];
var t_rb_control = false;
var t_preserved: i32[>..] = [];         // sorted
var t_chat = false;                     // the output is a chat message, parsed
var t_chat_format = chat_render::Format.ContentOnly;
var t_reasoning_format = chat_render::ReasoningFormat.None;
var t_gen_prompt: u8[>..] = [];
var t_cmpl_id: u8[>..] = [];

fn reset_task(res_type: ResponseKind) {
    t_res_type = res_type;
    t_conv.clear();
    t_sess = -1;
    t_lora_ids.clear();
    t_lora_vals.clear();
    t_kind = TaskKind.Completion;
    t_stream = false;
    t_include_usage = false;
    t_timings_per_token = false;
    t_return_tokens = false;
    t_cache_prompt = arg::params.cache_prompt;
    t_n_predict = base_n_predict;
    t_n_keep = base_n_keep;
    t_n_cache_reuse = base_n_cache_reuse;
    t_id_slot = -1;
    t_n_discard = 0;
    t_n_indent = 0;
    t_max_predict_ms = -1;
    t_sp = base_sp;
    t_sp.logit_bias.clear();    // the request's, in t_logit_bias, are applied to the logits
    t_ignore_eos = base_sp.ignore_eos;
    t_post_probs = false;
    chat_n_probs = -1;
    t_stops.clear();
    t_stops.append(base_stops);
    // the command line's (-l, and --ignore-eos's end-of-generation tokens)
    t_logit_bias.clear();
    for lb in base_sp.logit_bias { t_logit_bias.push(LogitBias { token: lb.token, bias: lb.bias }); }
    t_grammar.clear();
    t_grammar.append(base_grammar);
    t_grammar_type = base_grammar_type;
    t_grammar_lazy = false;
    t_trig_types.clear();
    t_trig_values.clear();
    t_trig_tokens.clear();
    t_rb_tokens = arg::params.reasoning_budget;
    t_rb_start.clear();
    t_rb_ends.clear();
    t_rb_end_lens.clear();
    t_rb_forced.clear();
    t_rb_control = false;
    t_preserved.clear();
    t_chat = false;
    t_chat_format = chat_render::Format.ContentOnly;
    t_reasoning_format = reasoning_format;
    t_gen_prompt.clear();
    t_cmpl_id.clear();
    t_media.clear();
    clear_media();
}

// The value of the first of the names the request has (not null), or -1.
fn field(data: i64, a: const u8[:], b: const u8[:] = "", c2: const u8[:] = "") -> i64, const u8[:] {
    if jdoc::has(data, a) { return jdoc::get(data, a), a; }
    if b.len > 0 && jdoc::has(data, b) { return jdoc::get(data, b), b; }
    if c2.len > 0 && jdoc::has(data, c2) { return jdoc::get(data, c2), c2; }
    return -1, "";
}

fn field_fail(name: const u8[:], msg: const u8[:]) { fail(ErrorKind.InvalidRequest, str("Field '", name, "': ", msg)); }

// get<T>() of an arithmetic T: a number, or a boolean as 0 or 1
fn want_num(v: i64, name: const u8[:]) {
    if !jdoc::is_num(v) && !jdoc::is_bool(v) { field_fail(name, str("[json.exception.type_error.302] type must be number, but is ", kind_name(v))); }
}
fn int_val(v: i64) -> i64 { if jdoc::is_bool(v) { (if jdoc::bool_of(v) { 1 } else { 0 }) } else { jdoc::int_of(v) } }
fn num_val(v: i64) -> f64 { if jdoc::is_bool(v) { (if jdoc::bool_of(v) { 1.0 } else { 0.0 }) } else { jdoc::num_of(v) } }

fn kind_name(v: i64) -> const u8[:] {
    return match jdoc::kind(v) {
        Null => "null", Bool => "boolean", Int => "number", Float => "number",
        String => "string", Array => "array", Object => "object",
    };
}

// field_num with soft limits: clamped
fn num_i(data: i64, cur: i64, lo: i64, hi: i64, a: const u8[:], b: const u8[:] = "", c2: const u8[:] = "") -> i64 {
    let v, name = field(data, a, b, c2);
    guard v >= 0 else { return cur; }
    want_num(v, name);
    return max(lo, min(hi, int_val(v)));
}

// field_num with hard limits: out of them is an error
fn num_i_hard(data: i64, cur: i64, lo: i64, hi: i64, a: const u8[:], b: const u8[:] = "", c2: const u8[:] = "") -> i64 {
    let v, name = field(data, a, b, c2);
    guard v >= 0 else { return cur; }
    want_num(v, name);
    let x = int_val(v);
    if x < lo || x > hi { field_fail(name, str("Value must be between ", lo, " <= value <= ", hi, ", but got ", x)); }
    return x;
}

fn num_f(data: i64, cur: f32, lo: f32, hi: f32, a: const u8[:], b: const u8[:] = "") -> f32 {
    let v, name = field(data, a, b);
    guard v >= 0 else { return cur; }
    want_num(v, name);
    let x: f32 = num_val(v) as f32;
    return max(lo, min(hi, x));
}

// set_hard_limits: a value out of the limits fails, as std::to_string writes them
fn num_f_hard(data: i64, cur: f32, lo: f32, hi: f32, a: const u8[:]) -> f32 {
    let v, name = field(data, a);
    guard v >= 0 else { return cur; }
    want_num(v, name);
    let x: f32 = num_val(v) as f32;
    if x < lo || x > hi {
        var m: u8[>..] = [];
        m.append("Value must be between ");
        number::fmt_f(m, 0, 6, lo);
        m.append(" <= value <= ");
        number::fmt_f(m, 0, 6, hi);
        m.append(", but got ");
        number::fmt_f(m, 0, 6, x);
        field_fail(name, m);
    }
    return x;
}

fn flag(data: i64, cur: bool, a: const u8[:]) -> bool {
    let v, name = field(data, a);
    guard v >= 0 else { return cur; }
    if !jdoc::is_bool(v) { field_fail(name, str("[json.exception.type_error.302] type must be boolean, but is ", kind_name(v))); }
    return jdoc::bool_of(v);
}

let F_MAX: f32 = 3.4028234663852886e38;
let F_INF: f32 = 1.0 / 0.0;
let I32_MAX = 2147483647;
let I64_MAX = 9223372036854775807;

// eval_llama_cmpl_schema: the task's parameters from the request, on the
// server's defaults. A chat whose template has reasoning tags sets the
// reasoning budget's itself (chat_rb).
fn eval_params(data: i64, chat_rb: bool = false) {
    t_stream = flag(data, t_stream, "stream");
    t_timings_per_token = flag(data, t_timings_per_token, "timings_per_token");
    let so = jdoc::get(data, "stream_options");
    if jdoc::is_obj(so) { t_include_usage = flag(so, t_include_usage, "include_usage"); }
    t_cache_prompt = flag(data, t_cache_prompt, "cache_prompt");
    t_return_tokens = flag(data, t_return_tokens, "return_tokens");
    t_n_predict = num_i_hard(data, t_n_predict, -1, I32_MAX, "n_predict", "max_completion_tokens", "max_tokens");
    t_n_indent = num_i_hard(data, t_n_indent, 0, I32_MAX, "n_indent");
    t_n_keep = num_i_hard(data, t_n_keep, -1, I32_MAX, "n_keep");
    t_n_cache_reuse = num_i_hard(data, t_n_cache_reuse, 0, I32_MAX, "n_cache_reuse");
    t_id_slot = requested_slot(data);
    t_n_discard = num_i_hard(data, t_n_discard, 0, I32_MAX, "n_discard");
    t_max_predict_ms = num_i_hard(data, t_max_predict_ms, -1, 9223372036854775807, "t_max_predict_ms");
    {
        let v, name = field(data, "n_cmpl", "n");
        if v >= 0 {
            want_num(v, name);
            if int_val(v) != 1 { field_fail(name, str("Value must be between 1 <= value <= 1, but got ", int_val(v))); }
        }
    }

    t_sp.top_k = num_i(data, t_sp.top_k, 0, I32_MAX, "top_k");
    t_sp.top_p = num_f(data, t_sp.top_p, 0.0, 1.0, "top_p");
    t_sp.min_p = num_f(data, t_sp.min_p, 0.0, 1.0, "min_p");
    t_sp.top_n_sigma = num_f(data, t_sp.top_n_sigma, -F_MAX, F_MAX, "top_n_sigma");
    t_sp.xtc_probability = num_f(data, t_sp.xtc_probability, 0.0, 1.0, "xtc_probability");
    t_sp.xtc_threshold = num_f(data, t_sp.xtc_threshold, 0.0, 1.0, "xtc_threshold");
    t_sp.typ_p = num_f(data, t_sp.typ_p, -F_MAX, F_MAX, "typical_p");
    t_sp.temp = num_f(data, t_sp.temp, 0.0, F_INF, "temperature");
    t_sp.dynatemp_range = num_f(data, t_sp.dynatemp_range, -F_MAX, F_MAX, "dynatemp_range");
    t_sp.dynatemp_exponent = num_f(data, t_sp.dynatemp_exponent, -F_MAX, F_MAX, "dynatemp_exponent");
    t_sp.penalty_last_n = num_i_hard(data, t_sp.penalty_last_n, 0, I32_MAX, "repeat_last_n");
    t_sp.penalty_repeat = num_f(data, t_sp.penalty_repeat, -F_MAX, F_MAX, "repeat_penalty", "repetition_penalty");
    t_sp.penalty_freq = num_f(data, t_sp.penalty_freq, -F_MAX, F_MAX, "frequency_penalty");
    t_sp.penalty_present = num_f(data, t_sp.penalty_present, -F_MAX, F_MAX, "presence_penalty");
    t_sp.dry_multiplier = num_f(data, t_sp.dry_multiplier, -F_MAX, F_MAX, "dry_multiplier");
    {
        let v, name = field(data, "dry_base");
        if v >= 0 {
            want_num(v, name);
            let x: f32 = num_val(v) as f32;
            t_sp.dry_base = if x < 1.0 { base_sp.dry_base } else { x };
        }
    }
    t_sp.dry_allowed_length = num_i_hard(data, t_sp.dry_allowed_length, 0, I32_MAX, "dry_allowed_length");
    t_sp.dry_penalty_last_n = num_i_hard(data, t_sp.dry_penalty_last_n, 0, I32_MAX, "dry_penalty_last_n");
    t_sp.mirostat = num_i(data, t_sp.mirostat, 0, 2, "mirostat");
    t_sp.mirostat_tau = num_f(data, t_sp.mirostat_tau, -F_MAX, F_MAX, "mirostat_tau");
    t_sp.mirostat_eta = num_f(data, t_sp.mirostat_eta, -F_MAX, F_MAX, "mirostat_eta");
    t_sp.adaptive_target = num_f(data, t_sp.adaptive_target, -F_MAX, 1.0, "adaptive_target");
    t_sp.adaptive_decay = num_f_hard(data, t_sp.adaptive_decay, 0.0, 0.99, "adaptive_decay");
    {
        let v, name = field(data, "seed");
        if v >= 0 {
            want_num(v, name);
            t_sp.seed = (int_val(v) & 0xFFFFFFFF) as! u32;
        }
    }
    special_out = arg::params.special;
    t_sp.n_probs = if chat_n_probs >= 0 { chat_n_probs } else { num_i(data, t_sp.n_probs, -I32_MAX, I32_MAX, "n_probs", "logprobs") };
    t_post_probs = flag(data, t_post_probs, "post_sampling_probs");
    t_sp.min_keep = num_i_hard(data, t_sp.min_keep, 0, I32_MAX, "min_keep");

    {
        let v, name = field(data, "lora");
        if v >= 0 {
            guard jdoc::is_arr(v) else { field_fail(name, "Error: 'lora' must be an array of objects with 'id' and 'scale' fields"); }
            parse_lora(v, t_lora_ids, t_lora_vals);
        }
    }
    {
        let v, name = field(data, "dry_sequence_breakers");
        if v >= 0 {
            guard jdoc::is_arr(v) && jdoc::len(v) > 0 else { field_fail(name, "Error: dry_sequence_breakers must be a non-empty array of strings"); }
            t_sp.dry_breakers.clear();
            var seen: u8[>..] = [];
            for i in jdoc::len(v) {
                let e = jdoc::at(v, i);
                guard jdoc::is_str(e) else { field_fail(name, "Error: dry_sequence_breakers must be a non-empty array of strings"); }
                let s = jdoc::str_of(e);
                if list_has(seen, s) { continue; }
                seen.append(s);
                seen.push(0);
            }
            if list_count(seen) > 128 { field_fail(name, "Error: dry_sequence_breakers must contain at most 128 distinct entries"); }
            if seen.len > t_sp.dry_breakers.cap { field_fail(name, "Error: the DRY sequence breakers are too long"); }
            t_sp.dry_breakers.append(seen);
        }
    }

    // json_schema, or grammar
    {
        let v, name = field(data, "json_schema", "grammar");
        if v >= 0 {
            if jdoc::contains(data, "json_schema") && !jdoc::contains(data, "grammar") {
                var schema: u8[>..] = [];
                if jdoc::is_obj(v) && jdoc::len(v) == 0 { schema.append("{\"type\":\"object\"}"); } else { jdoc::dump(schema, v); }
                t_grammar.clear();
                if !json_schema::to_grammar(schema, t_grammar) { field_fail(name, str("\"json_schema\": ", json_schema::err)); }
                t_grammar_type = arg::GrammarType.OutputFormat;
            } else {
                let g = jdoc::get_str(data, "grammar", "");
                if g.len > 0 {
                    t_grammar.clear();
                    t_grammar.append(g);
                    // "grammar_type" is set by the server for a template's grammar
                    t_grammar_type = if jdoc::get_str(data, "grammar_type", "") == "tool_calls" { arg::GrammarType.ToolCalls } else { arg::GrammarType.User };
                }
            }
        }
    }
    t_grammar_lazy = flag(data, t_grammar_lazy, "grammar_lazy");

    {
        let v, name = field(data, "reasoning_format");
        if v >= 0 { t_reasoning_format = reasoning_format_from_name(jdoc::str_of(v)); }
    }

    {
        let v, name = field(data, "preserved_tokens");
        if v >= 0 {
            for i in jdoc::len(v) { add_preserved(jdoc::str_of(jdoc::at(v, i))); }
        }
    }
    {
        let v, name = field(data, "grammar_triggers");
        if v >= 0 {
            for i in jdoc::len(v) {
                let t = jdoc::at(v, i);
                add_trigger(chat_render::trigger_of(jdoc::get_int(t, "type", 1)), jdoc::get_str(t, "value", ""));
            }
        }
    }

    if !chat_rb {
        t_rb_control = flag(data, t_rb_control, "reasoning_control");
        t_rb_tokens = num_i_hard(data, t_rb_tokens, -1, I32_MAX, "reasoning_budget_tokens");
        {
            let v, name = field(data, "reasoning_budget_start_tag");
            if v >= 0 {
                t_rb_start.clear();
                tokenize(field_str(v, name), false, true, t_rb_start);
            }
        }
        {
            let v, name = field(data, "reasoning_budget_end_tags", "reasoning_budget_end_tag");
            if v >= 0 {
                t_rb_ends.clear();
                t_rb_end_lens.clear();
                let tags = jdoc::get(data, "reasoning_budget_end_tags");
                if tags >= 0 {
                    for i in jdoc::len(tags) { add_rb_end(field_str(jdoc::at(tags, i), name)); }
                } else {
                    add_rb_end(field_str(v, name));
                }
            }
        }
        {
            let v, name = field(data, "reasoning_budget_message");
            if v >= 0 { set_rb_forced(jdoc::get_str(data, "reasoning_budget_message", "")); }
        }
    }

    {
        let v, name = field(data, "logit_bias");
        if v >= 0 {
            t_logit_bias.clear();
            let n_vocab = vocab::n_tokens();
            fn bias_of(b: i64) -> f32, bool {
                if jdoc::is_num(b) { return jdoc::num_of(b) as f32, true; }
                if jdoc::is_bool(b) && !jdoc::bool_of(b) { return -F_INF, true; }
                return 0.0, false;
            }
            fn add_text(text: const u8[:], bias: f32) {
                var ids: i32[>..] = [];
                tokenize(text, false, false, ids);
                for id in ids { t_logit_bias.push(LogitBias { token: id, bias: bias }); }
            }
            if jdoc::is_arr(v) {
                for i in jdoc::len(v) {
                    let e = jdoc::at(v, i);
                    guard jdoc::is_arr(e) && jdoc::len(e) == 2 else { continue; }
                    let bias, ok = bias_of(jdoc::at(e, 1));
                    guard ok else { continue; }
                    let t = jdoc::at(e, 0);
                    if jdoc::is_int(t) {
                        let tok = jdoc::int_of(t);
                        if tok >= 0 && tok < n_vocab { t_logit_bias.push(LogitBias { token: tok as! i32, bias: bias }); }
                    } else if jdoc::is_str(t) {
                        add_text(jdoc::str_of(t), bias);
                    }
                }
            } else if jdoc::is_obj(v) {
                for i in jdoc::len(v) {
                    let bias, ok = bias_of(jdoc::at(v, i));
                    guard ok else { continue; }
                    let key = jdoc::key(v, i);
                    let tok, is_num = parse_int(key);
                    if is_num {
                        if tok >= 0 && tok < n_vocab { t_logit_bias.push(LogitBias { token: tok as! i32, bias: bias }); }
                    } else {
                        add_text(key, bias);
                    }
                }
            }
        }
    }

    {
        // ignore_eos: true adds the end-of-generation tokens' biases (-inf) to the list, again
        // when the defaults have them
        let v, name = field(data, "ignore_eos");
        t_ignore_eos = flag(data, t_ignore_eos, "ignore_eos");
        if v >= 0 && t_ignore_eos {
            for id in vocab::eog_ids { t_logit_bias.push(LogitBias { token: id, bias: -F_INF }); }
        }
    }

    {
        let v, name = field(data, "stop");
        if v >= 0 {
            t_stops.clear();
            if jdoc::is_arr(v) {
                for i in jdoc::len(v) {
                    let w = jdoc::str_of(jdoc::at(v, i));
                    if w.len > 0 { t_stops.append(w); t_stops.push(0); }
                }
            } else if jdoc::is_str(v) && jdoc::str_of(v).len > 0 {
                t_stops.append(jdoc::str_of(v));
                t_stops.push(0);
            }
            if t_stops.len == 0 { t_stops.append(base_stops); }
        }
    }

    {
        let v, name = field(data, "samplers");
        if v >= 0 {
            if jdoc::is_arr(v) {
                t_sp.order.clear();
                for i in jdoc::len(v) {
                    let kind, ok = sampler::kind_from_name(jdoc::str_of(jdoc::at(v, i)));
                    if ok && t_sp.order.len < t_sp.order.cap { t_sp.order.push(kind); }
                }
            } else if jdoc::is_str(v) {
                t_sp.order.clear();
                for ch0 in jdoc::str_of(v) {
                    let kind, ok = sampler::kind_from_char(ch0);
                    if ok && t_sp.order.len < t_sp.order.cap { t_sp.order.push(kind); }
                }
            }
        }
    }
}

// get<std::string>() of a field's value
fn field_str(v: i64, name: const u8[:]) -> const u8[:] {
    if !jdoc::is_str(v) { field_fail(name, str("[json.exception.type_error.302] type must be string, but is ", kind_name(v))); }
    return jdoc::str_of(v);
}

// Whether json_value(body, key, an int) takes the value: a number or a boolean.
fn json_int_ok(v: i64) -> bool { v >= 0 && (jdoc::is_num(v) || jdoc::is_bool(v)) }

// An end tag of the reasoning budget, as tokens (an empty one left out).
fn add_rb_end(tag: const u8[:]) {
    guard tag.len > 0 else { return; }
    var ids: i32[>..] = [];
    tokenize(tag, false, true, ids);
    t_rb_ends.append(ids);
    t_rb_end_lens.push(ids.len);
}

// The tokens forced past the budget: the message's, then the first end tag's.
fn set_rb_forced(message: const u8[:]) {
    guard t_rb_end_lens.len > 0 else { return; }
    t_rb_forced.clear();
    if message.len > 0 { tokenize(message, false, true, t_rb_forced); }
    t_rb_forced.append(t_rb_ends[..t_rb_end_lens[0]]);
}

fn list_has(list: const u8[:], s: const u8[:]) -> bool {
    var start = 0;
    for b, i in list {
        if b == 0 {
            if list[start..i] == s { return true; }
            start = i + 1;
        }
    }
    return false;
}

fn reasoning_format_from_name(name: const u8[:]) -> chat_render::ReasoningFormat {
    if name == "none" { return chat_render::ReasoningFormat.None; }
    if name == "auto" { return chat_render::ReasoningFormat.Auto; }
    if name == "deepseek" { return chat_render::ReasoningFormat.Deepseek; }
    if name == "deepseek-legacy" { return chat_render::ReasoningFormat.DeepseekLegacy; }
    fail(ErrorKind.InvalidRequest, str("Unknown reasoning format: ", name));
    return chat_render::ReasoningFormat.None;
}

fn reasoning_format_name(f: chat_render::ReasoningFormat) -> const u8[:] {
    return match f {
        None => "none", Auto => "auto",
        Deepseek => "deepseek", DeepseekLegacy => "deepseek-legacy",
    };
}

// common_sampling_add_preserved_tokens: the text, when it is one token.
fn add_preserved(text: const u8[:]) {
    var ids: i32[>..] = [];
    tokenize(text, false, true, ids);
    guard ids.len == 1 else { return; }
    let at = lower_bound(t_preserved) { it < ids[0] };
    if at < t_preserved.len && t_preserved[at] == ids[0] { return; }
    t_preserved.push(ids[0]);
    var j = t_preserved.len - 1;
    while j > at { t_preserved[j] = t_preserved[j - 1]; j--; }
    t_preserved[at] = ids[0];
}

fn is_preserved(t: i32) -> bool {
    let at = lower_bound(t_preserved) { it < t };
    return at < t_preserved.len && t_preserved[at] == t;
}

// common_sampling_add_grammar_triggers: a word that is one token, a token trigger.
fn add_trigger(ty: chat_render::Trigger, value: const u8[:]) {
    var tok: i32 = -1;
    var kind = ty;
    if ty == chat_render::Trigger.Word {
        var ids: i32[>..] = [];
        tokenize(value, false, true, ids);
        if ids.len == 1 {
            if !is_preserved(ids[0]) { field_fail("grammar_triggers", str("Grammar trigger word should be marked as preserved token: ", value)); }
            kind = chat_render::Trigger.Token;
            tok = ids[0];
        }
    } else if ty == chat_render::Trigger.Token {
        var ids: i32[>..] = [];
        tokenize(value, false, true, ids);
        if ids.len == 1 { tok = ids[0]; }
    }
    t_trig_types.push(kind);
    t_trig_values.append(value);
    t_trig_values.push(0);
    t_trig_tokens.push(tok);
}

// task_params::to_json: the generation settings; only_metrics for /props.
fn params_json(o: u8[>..]&, only_metrics: bool) {
    o.push('{');
    ki(o, "seed", t_sp.seed);
    kf(o, "temperature", t_sp.temp);
    kf(o, "dynatemp_range", t_sp.dynatemp_range);
    kf(o, "dynatemp_exponent", t_sp.dynatemp_exponent);
    ki(o, "top_k", t_sp.top_k);
    kf(o, "top_p", t_sp.top_p);
    kf(o, "min_p", t_sp.min_p);
    kf(o, "top_n_sigma", t_sp.top_n_sigma);
    kf(o, "xtc_probability", t_sp.xtc_probability);
    kf(o, "xtc_threshold", t_sp.xtc_threshold);
    kf(o, "typical_p", t_sp.typ_p);
    ki(o, "repeat_last_n", t_sp.penalty_last_n);
    kf(o, "repeat_penalty", t_sp.penalty_repeat);
    kf(o, "presence_penalty", t_sp.penalty_present);
    kf(o, "frequency_penalty", t_sp.penalty_freq);
    kf(o, "dry_multiplier", t_sp.dry_multiplier);
    kf(o, "dry_base", t_sp.dry_base);
    ki(o, "dry_allowed_length", t_sp.dry_allowed_length);
    ki(o, "dry_penalty_last_n", t_sp.dry_penalty_last_n);
    if !only_metrics { k(o, "dry_sequence_breakers"); str_list(o, t_sp.dry_breakers); }
    ki(o, "mirostat", t_sp.mirostat);
    kf(o, "mirostat_tau", t_sp.mirostat_tau);
    kf(o, "mirostat_eta", t_sp.mirostat_eta);
    kf(o, "adaptive_target", t_sp.adaptive_target);
    kf(o, "adaptive_decay", t_sp.adaptive_decay);
    if !only_metrics { k(o, "stop"); str_list(o, t_stops); }
    ki(o, "max_tokens", t_n_predict);
    ki(o, "n_predict", t_n_predict);
    ki(o, "n_keep", t_n_keep);
    ki(o, "n_discard", t_n_discard);
    kb(o, "ignore_eos", t_ignore_eos);
    kb(o, "stream", t_stream);
    if !only_metrics {
        k(o, "logit_bias");
        o.push('[');
        for lb in t_logit_bias {
            sep(o);
            o.push('{');
            kf(o, "bias", lb.bias);
            ki(o, "token", lb.token);
            o.push('}');
        }
        o.push(']');
    }
    ki(o, "n_probs", t_sp.n_probs);
    ki(o, "min_keep", t_sp.min_keep);
    if !only_metrics {
        ks(o, "grammar", t_grammar);
        kb(o, "grammar_lazy", t_grammar_lazy);
        k(o, "grammar_triggers");
        o.push('[');
        var start = 0;
        var n = 0;
        for b, i in t_trig_values {
            guard b == 0 else { continue; }
            sep(o);
            o.push('{');
            ki(o, "type", chat_render::trigger_number(t_trig_types[n]));
            ks(o, "value", t_trig_values[start..i]);
            if t_trig_types[n] == chat_render::Trigger.Token { ki(o, "token", t_trig_tokens[n]); }
            o.push('}');
            start = i + 1;
            n++;
        }
        o.push(']');
        k(o, "preserved_tokens");
        o.push('[');
        for t in t_preserved { ei(o, t); }
        o.push(']');
    }
    ks(o, "chat_format", chat_apply::format_name(t_chat_format));
    ks(o, "reasoning_format", reasoning_format_name(t_reasoning_format));
    kb(o, "reasoning_in_content", t_stream && t_reasoning_format == chat_render::ReasoningFormat.DeepseekLegacy);
    ks(o, "generation_prompt", t_gen_prompt);
    k(o, "samplers");
    o.push('[');
    for kind in t_sp.order { es(o, sampler::type_to_str(kind)); }
    o.push(']');
    {
        var types: u8[>..] = [];
        // an embedding's or rerank's are the defaults
        if t_kind == TaskKind.Embedding || t_kind == TaskKind.Rerank { types.append(speculative::type_to_str(speculative::Type.None)); }
        else { speculative::types_str(arg::spec.types, types); }
        ks(o, "speculative.types", types);
    }
    kb(o, "timings_per_token", t_timings_per_token);
    kb(o, "post_sampling_probs", t_post_probs);
    kb(o, "backend_sampling", false);
    k(o, "lora");
    o.push('[');
    for id, j in t_lora_ids {
        if j > 0 { o.push(','); }
        o.push('{');
        ki(o, "id", id);
        kf(o, "scale", t_lora_vals[j]);
        o.push('}');
    }
    o.push(']');
    o.push('}');
}

//
// chat requests (oaicompat_chat_params_parse): the messages through the
// template, and what the template's parser needs
//

// The text of the request's messages and tools, which the messages are views of.
var chat_text: u8[>..] = [];

struct Span { at: i64, len: i64 }
struct MsgRaw {
    role: Span, content: Span, reasoning: Span, tool_name: Span, tool_call_id: Span,
    call0: i64, ncalls: i64, part0: i64, nparts: i64,
}
struct CallRaw { name: Span, arguments: Span, id: Span }
struct PartRaw { kind: Span, text: Span, name: Span }
struct ToolRaw { name: Span, description: Span, parameters: Span }

fn keep(s: const u8[:]) -> Span {
    let at = chat_text.len;
    chat_text.append(s);
    return Span { at: at, len: s.len };
}

fn keep_dump(v: i64) -> Span {
    var d: u8[>..] = [];
    jdoc::dump(d, v);
    return keep(d);
}

fn txt(s: Span) -> const u8[:] { chat_text[s.at..s.at + s.len] }

fn need_str(v: i64, what: const u8[:]) -> const u8[:] {
    if !jdoc::is_str(v) {
        var d: u8[>..] = [];
        jdoc::dump(d, v);
        fail(ErrorKind.InvalidRequest, str(what, d));
    }
    return jdoc::str_of(v);
}

// The prompt of a chat request (into prompt), and the task's chat parameters.
// Whether the template renders reasoning_effort = none as a level of its own.
// nlohmann's at(key) on an object without it, as llama.cpp's errors say it
fn json_at(v: i64, key: const u8[:]) -> i64 {
    let c = jdoc::get(v, key);
    if c < 0 { fail(ErrorKind.InvalidRequest, str("[json.exception.out_of_range.403] key '", key, "' not found")); }
    return c;
}

// get<std::string>() of a value that must be a string
fn json_str(v: i64) -> const u8[:] {
    if !jdoc::is_str(v) { fail(ErrorKind.InvalidRequest, str("[json.exception.type_error.302] type must be string, but is ", jdoc::type_name(v))); }
    return jdoc::str_of(v);
}

// common_chat_tool_choice_parse_oaicompat: "none", "required", a function
// by name ({"type": "function", ...}) or a subset ({"type":
// "allowed_tools", ...}); the names the model may call, NUL-terminated,
// into allowed.
fn parse_tool_choice(tc: i64, tools: const chat_apply::Tool[:], allowed: u8[>..]&) -> chat_render::ToolChoice {
    if jdoc::is_str(tc) && jdoc::str_of(tc) == "none" { return chat_render::ToolChoice.None; }
    if jdoc::is_str(tc) && jdoc::str_of(tc) == "required" { return chat_render::ToolChoice.Required; }
    var mode = chat_render::ToolChoice.Auto;
    let ty = if jdoc::is_obj(tc) { jdoc::get(tc, "type") } else { -1 };
    let ty_name = if jdoc::is_str(ty) { jdoc::str_of(ty) } else { "" };
    var n_allowed = 0;
    if ty_name == "function" {
        mode = chat_render::ToolChoice.Required;
        allowed.append(json_str(json_at(json_at(tc, "function"), "name")));
        allowed.push(0);
        n_allowed = 1;
    } else if ty_name == "allowed_tools" {
        let at = json_at(tc, "allowed_tools");
        let m = json_at(at, "mode");
        let list = json_at(at, "tools");
        let m_name = if jdoc::is_str(m) { jdoc::str_of(m) } else { "" };
        if (m_name != "auto" && m_name != "required") || !jdoc::is_arr(list) {
            fail(ErrorKind.InvalidRequest, "allowed_tools requires mode auto or required and a tools array");
        }
        mode = if m_name == "required" { chat_render::ToolChoice.Required } else { chat_render::ToolChoice.Auto };
        for i in jdoc::len(list) {
            let tool = jdoc::at(list, i);
            let tt = if jdoc::is_obj(tool) { jdoc::get(tool, "type") } else { -1 };
            if !jdoc::is_str(tt) || jdoc::str_of(tt) != "function" { fail(ErrorKind.InvalidRequest, "allowed_tools entries must have type function"); }
            allowed.append(json_str(json_at(json_at(tool, "function"), "name")));
            allowed.push(0);
            n_allowed++;
        }
        if n_allowed == 0 {
            if mode == chat_render::ToolChoice.Required { fail(ErrorKind.InvalidRequest, "Required allowed_tools must contain at least one function"); }
            mode = chat_render::ToolChoice.None;
        }
    } else {
        var dumped: u8[>..] = [];
        jdoc::dump(dumped, tc);
        fail(ErrorKind.InvalidRequest, str("Invalid tool_choice: ", dumped));
    }
    // each name a supplied tool's, exactly one
    var at = 0;
    for i in allowed.len {
        guard allowed[i] == 0 else { continue; }
        let name = allowed[at..i];
        var n_matching = 0;
        for t in tools { if t.name == name { n_matching++; } }
        if name.len == 0 || n_matching != 1 { fail(ErrorKind.InvalidRequest, str("tool_choice function name must match exactly one supplied tool: ", name)); }
        at = i + 1;
    }
    return mode;
}

fn chat_prompt(body: i64, prompt: u8[>..]&) {
    let tools_v = jdoc::get(body, "tools");
    let has_tools = jdoc::is_arr(tools_v) && jdoc::len(tools_v) > 0;
    let stream = jdoc::get_bool(body, "stream", false);
    // json_value(body, "tool_choice", json("auto")): a null one is "auto"
    let tool_choice_v = jdoc::get(body, "tool_choice");
    let tool_choice_auto = jdoc::is_null(tool_choice_v) || (jdoc::is_str(tool_choice_v) && jdoc::str_of(tool_choice_v) == "auto");
    if !use_jinja {
        if has_tools { fail(ErrorKind.InvalidRequest, "tools param requires --jinja flag"); }
        if !tool_choice_auto { fail(ErrorKind.InvalidRequest, "tool_choice param requires --jinja flag"); }
    }
    var json_schema_text: u8[>..] = [];
    var has_schema = false;
    {
        let s = jdoc::get(body, "json_schema");
        if !jdoc::is_null(s) { jdoc::dump(json_schema_text, s); has_schema = true; }
    }
    let grammar = jdoc::get_str(body, "grammar", "");
    if has_schema && grammar.len > 0 { fail(ErrorKind.InvalidRequest, "Cannot use both json_schema and grammar"); }
    if jdoc::contains(body, "response_format") {
        let rf = jdoc::get(body, "response_format");
        let ty = jdoc::get_str(rf, "type", "");
        if ty == "json_object" {
            if jdoc::contains(rf, "schema") || !has_schema {
                json_schema_text.clear();
                let s = jdoc::get(rf, "schema");
                if s >= 0 { jdoc::dump(json_schema_text, s); } else { json_schema_text.append("{}"); }
                has_schema = true;
            }
        } else if ty == "json_schema" {
            let s = if jdoc::contains(rf, "json_schema") { jdoc::get(jdoc::get(rf, "json_schema"), "schema") } else { jdoc::get(rf, "schema") };
            json_schema_text.clear();
            if s >= 0 { jdoc::dump(json_schema_text, s); } else { json_schema_text.append("{}"); }
            has_schema = true;
        } else if ty.len > 0 && ty != "text" {
            fail(ErrorKind.InvalidRequest, str("response_format type must be one of \"text\", \"json_object\" or \"json_schema\", but got: ", ty));
        }
    }
    // --json-schema when the request sets no constraint of its own and uses no tools
    let tool_choice_none = jdoc::is_str(tool_choice_v) && jdoc::str_of(tool_choice_v) == "none";
    if base_json_schema.len > 0 && !(has_tools && !tool_choice_none) && !has_schema && grammar.len == 0 && !jdoc::contains(body, "response_format") {
        let s = jdoc::parse(base_json_schema);
        assert(s >= 0);   // parsed when the option was read
        jdoc::dump(json_schema_text, s);
    }
    if json_schema_text == "{}" { json_schema_text.clear(); json_schema_text.append("{\"type\":\"object\"}"); }

    guard jdoc::contains(body, "messages") else { fail(ErrorKind.InvalidRequest, "'messages' is required"); }
    let msgs_v = jdoc::get(body, "messages");
    guard jdoc::is_arr(msgs_v) else { fail(ErrorKind.InvalidRequest, "Expected 'messages' to be an array"); }
    // a new marker for each request, so that its text cannot hold one
    chat_marker.clear();
    chat_marker.append(str("<__media_", random_string(), "__>"));

    // the messages and tools as spans of chat_text
    chat_text.clear();
    var raws: MsgRaw[>..] = [];
    var calls: CallRaw[>..] = [];
    var parts: PartRaw[>..] = [];
    var tools: ToolRaw[>..] = [];
    for i in jdoc::len(msgs_v) {
        let msg = jdoc::at(msgs_v, i);
        let role = jdoc::get_str(msg, "role", "");
        let has_content = jdoc::contains(msg, "content");
        let has_calls = jdoc::contains(msg, "tool_calls");
        if role != "assistant" && !has_content { fail(ErrorKind.InvalidRequest, "All non-assistant messages must contain 'content'"); }
        if role == "assistant" && !has_content && !has_calls { fail(ErrorKind.InvalidRequest, "Assistant message must contain either 'content' or 'tool_calls'!"); }
        guard jdoc::is_obj(msg) else { fail(ErrorKind.InvalidRequest, "Expected 'message' to be an object"); }
        guard jdoc::contains(msg, "role") else { fail(ErrorKind.InvalidRequest, "Missing 'role' in message"); }
        var r = MsgRaw {
            role: keep(need_str(jdoc::get(msg, "role"), "Invalid role: ")),
            content: Span { at: 0, len: 0 }, reasoning: Span { at: 0, len: 0 },
            tool_name: Span { at: 0, len: 0 }, tool_call_id: Span { at: 0, len: 0 },
            call0: calls.len, ncalls: 0, part0: parts.len, nparts: 0,
        };
        if has_content {
            let content = jdoc::get(msg, "content");
            if jdoc::is_str(content) {
                r.content = keep(jdoc::str_of(content));
            } else if jdoc::is_arr(content) {
                for p in jdoc::len(content) {
                    let part = jdoc::at(content, p);
                    let ty = jdoc::get_str(part, "type", "");
                    guard jdoc::contains(part, "type") else { fail(ErrorKind.InvalidRequest, "Missing content part type"); }
                    if ty == "text" {
                        parts.push(PartRaw { kind: keep(ty), text: keep(jdoc::get_str(part, "text", "")), name: Span { at: 0, len: 0 } });
                    } else if ty == "media_marker" && marker_parts {
                        // the caller's file, loaded here, the request's marker in its place
                        add_file(net::form_content(form_file_at));
                        parts.push(PartRaw { kind: keep("media_marker"), text: keep(chat_marker), name: Span { at: 0, len: 0 } });
                    } else if ty == "tool_reference" {
                        parts.push(PartRaw { kind: keep(ty), text: Span { at: 0, len: 0 }, name: keep(jdoc::get_str(part, "name", "")) });
                    } else if load_media_part(part, ty, ErrorKind.InvalidRequest) {
                        // oaicompat_content_load_media: the image loaded, a marker in its place
                        parts.push(PartRaw { kind: keep("media_marker"), text: keep(chat_marker), name: Span { at: 0, len: 0 } });
                    } else {
                        fail(ErrorKind.InvalidRequest, "unsupported content[].type");
                    }
                }
                r.nparts = parts.len - r.part0;
            } else if !jdoc::is_null(content) {
                fail(ErrorKind.InvalidRequest, "Expected 'content' to be a string or an array");
            }
        }
        if has_calls {
            let tcs = jdoc::get(msg, "tool_calls");
            for t in jdoc::len(tcs) {
                let tc = jdoc::at(tcs, t);
                guard jdoc::get_str(tc, "type", "") == "function" else { fail(ErrorKind.InvalidRequest, "Unsupported tool call type"); }
                let fc = jdoc::get(tc, "function");
                guard jdoc::contains(fc, "name") else { fail(ErrorKind.InvalidRequest, "Missing tool call name"); }
                let args = jdoc::get(fc, "arguments");
                let name = keep(jdoc::get_str(fc, "name", ""));
                let arguments = if jdoc::is_str(args) { keep(jdoc::str_of(args)) } else { keep_dump(args) };
                calls.push(CallRaw { name: name, arguments: arguments, id: keep(jdoc::get_str(tc, "id", "")) });
            }
            r.ncalls = calls.len - r.call0;
        }
        r.reasoning = keep(jdoc::get_str(msg, "reasoning_content", ""));
        r.tool_name = keep(jdoc::get_str(msg, "name", ""));
        r.tool_call_id = keep(jdoc::get_str(msg, "tool_call_id", ""));
        raws.push(r);
    }
    if has_tools {
        for i in jdoc::len(tools_v) {
            let tool = jdoc::at(tools_v, i);
            guard jdoc::get_str(tool, "type", "") == "function" else { fail(ErrorKind.InvalidRequest, "Unsupported tool type"); }
            let f = jdoc::get(tool, "function");
            let params = jdoc::get(f, "parameters");
            tools.push(ToolRaw {
                name: keep(jdoc::get_str(f, "name", "")),
                description: keep(jdoc::get_str(f, "description", "")),
                parameters: if params >= 0 { keep_dump(params) } else { keep("{}") },
            });
        }
    }

    // the views, now that chat_text is complete
    var call_views: chat_apply::ToolCall[>..] = [];
    for cr in calls { call_views.push(chat_apply::ToolCall { name: txt(cr.name), arguments: txt(cr.arguments), id: txt(cr.id) }); }
    var part_views: chat_apply::Part[>..] = [];
    for pr in parts { part_views.push(chat_apply::Part { kind: txt(pr.kind), text: txt(pr.text), name: txt(pr.name) }); }
    var msgs: chat_apply::Message[>..] = [];
    for r in raws {
        msgs.push(chat_apply::Message {
            role: txt(r.role), content: txt(r.content), reasoning: txt(r.reasoning),
            tool_calls: call_views[r.call0..r.call0 + r.ncalls], parts: part_views[r.part0..r.part0 + r.nparts],
            tool_name: txt(r.tool_name), tool_call_id: txt(r.tool_call_id),
        });
    }
    var tool_views: chat_apply::Tool[>..] = [];
    for tr in tools { tool_views.push(chat_apply::Tool { name: txt(tr.name), description: txt(tr.description), parameters: txt(tr.parameters) }); }

    var tools_allowed: u8[>..] = [];
    let tool_choice = if tool_choice_auto { chat_render::ToolChoice.Auto }
                      else { parse_tool_choice(tool_choice_v, tool_views, tools_allowed) };
    let caps = if ts.has_tool_use { ts.tool_use.caps } else { ts.main.caps };
    var add_gen = jdoc::get_bool(body, "add_generation_prompt", true);
    var cont = chat_render::Continue.None;
    if jdoc::contains(body, "continue_final_message") {
        let cv = jdoc::get(body, "continue_final_message");
        if jdoc::is_bool(cv) { cont = if jdoc::bool_of(cv) { chat_render::Continue.Auto } else { chat_render::Continue.None }; }
        else if jdoc::is_str(cv) {
            let s = jdoc::str_of(cv);
            cont = if s == "auto" { chat_render::Continue.Auto } else if s == "reasoning" { chat_render::Continue.Reasoning }
                else if s == "content" { chat_render::Continue.Content } else if s == "none" { chat_render::Continue.None }
                else { fail(ErrorKind.InvalidRequest, str("Invalid continue_final_message: ", s)); 0 };
        }
    }
    let n = msgs.len;
    if cont == chat_render::Continue.None && prefill_assistant && n > 0 && msgs[n - 1].role == "assistant" {
        if n >= 2 && msgs[n - 2].role == "assistant" { fail(ErrorKind.InvalidRequest, "Cannot have 2 or more assistant messages at the end of the list."); }
        cont = chat_render::Continue.Auto;
        add_gen = false;
    }
    if cont != chat_render::Continue.None && add_gen { fail(ErrorKind.InvalidRequest, "Cannot set both add_generation_prompt and continue_final_message to true."); }
    if cont != chat_render::Continue.None && n > 0 && msgs[n - 1].role == "assistant" && msgs[n - 1].tool_calls.len > 0 {
        fail(ErrorKind.InvalidRequest, "Cannot continue an assistant message that contains tool calls.");
    }
    var rfmt = reasoning_format;
    if jdoc::contains(body, "reasoning_format") { rfmt = reasoning_format_from_name(jdoc::get_str(body, "reasoning_format", "")); }
    var thinking = enable_thinking;
    if tool_views.len > 0 && tool_choice != chat_render::ToolChoice.None {
        if jdoc::contains(body, "grammar") { fail(ErrorKind.InvalidRequest, "Cannot use custom grammar constraints with tools."); }
        // only a few models natively support response_format and tools, but none have support yet
        if json_schema_text.len > 0 { fail(ErrorKind.InvalidRequest, "Cannot use response_format or json_schema with tools."); }
    }
    // the template's kwargs (a std::map: one value each, by key): those given at
    // startup (default_template_kwargs), then the request's, each as JSON
    var kwt: u8[>..] = [];
    kwt.append(arg::params.template_kwargs);
    {
        let kw = jdoc::get(body, "chat_template_kwargs");
        if jdoc::is_obj(kw) {
            for i in jdoc::len(kw) {
                var value: u8[>..] = [];
                jdoc::dump(value, jdoc::at(kw, i));
                arg::kwm_set(kwt, jdoc::key(kw, i), value);
            }
        }
        // the "enable_thinking" kwarg overrides the default
        let et = str(arg::kwm_get(kwt, "enable_thinking"));
        if et == "true" { thinking = true; }
        else if et == "false" { thinking = false; }
        else if et.len > 0 && et[0] == '"' { fail(ErrorKind.InvalidRequest, "invalid type for \"enable_thinking\" (expected boolean, got string)"); }
        // the OAI "reasoning_effort"; "none" (or "off") disables reasoning
        if jdoc::contains(body, "reasoning_effort") {
            let effort = jdoc::get_str(body, "reasoning_effort", "");
            let caps = if ts.has_tool_use { ts.tool_use.caps } else { ts.main.caps };
            var levels: u8[>..] = [];
            var listed = false;
            for lv, i in caps.reasoning_effort_levels {
                if i > 0 { levels.append(", "); }
                levels.append(jinja::effort_name(lv));
                if jinja::effort_name(lv) == effort { listed = true; }
            }
            var quoted: u8[>..] = [];
            jdoc::put_str(quoted, effort);
            if effort == "none" || effort == "off" {
                thinking = false;
                // some templates know reasoning_effort = none, others raise on it
                if listed { arg::kwm_set(kwt, "reasoning_effort", quoted); } else { arg::kwm_erase(kwt, "reasoning_effort"); }
            } else if effort.len > 0 {
                for lv in caps.reasoning_effort_rejected {
                    if jinja::effort_name(lv) == effort {
                        fail(ErrorKind.InvalidRequest, str("reasoning_effort \"", effort, "\" is not supported by the chat template, supported levels: ", levels));
                    }
                }
                arg::kwm_set(kwt, "reasoning_effort", quoted);
            }
        }
    }
    // in the map's order, by key
    var kws: chat_apply::KV[>..] = [];
    {
        var at = 0;
        while at < kwt.len {
            let k_end = at + find(kwt[at..], "\0");
            let v_end = k_end + 1 + find(kwt[k_end + 1..], "\0");
            kws.push(chat_apply::KV { key: kwt[at..k_end], value: kwt[k_end + 1..v_end] });
            at = v_end + 1;
        }
    }
    stable_sort(kws) { a, b => compare(a.key, b.key) < 0 };

    let inp = chat_apply::Inputs {
        messages: msgs,
        grammar: grammar,
        json_schema: json_schema_text,
        add_generation_prompt: add_gen,
        continue_final_message: cont,
        tools: tool_views,
        tool_choice: tool_choice,
        tools_allowed: tools_allowed,
        parallel_tool_calls: jdoc::get_bool(body, "parallel_tool_calls", caps.supports_parallel_tool_calls),
        reasoning_format: rfmt,
        enable_thinking: thinking,
        kwargs: kws,
        force_pure_content: arg::params.force_pure_content_parser,
    };
    if !chat_apply::apply(ts, inp) { fail(if chat_apply::err_server { ErrorKind.Server } else { ErrorKind.InvalidRequest }, chat_apply::err); }
    prompt.append(chat_render::prompt);
    gen_prompt_tokens(chat_render::gen_prompt, chat_apply::gen_prompt_toks);
    if jdoc::get_bool(body, "logprobs", false) {
        if has_tools && stream { fail(ErrorKind.InvalidRequest, "logprobs is not supported with tools + stream"); }
        let tl = jdoc::get(body, "top_logprobs");
        chat_n_probs = if !jdoc::is_null(tl) { jdoc::int_of(tl) } else { 20 };
    } else if !jdoc::is_null(jdoc::get(body, "top_logprobs")) {
        fail(ErrorKind.InvalidRequest, "top_logprobs requires logprobs to be set to true");
    }
}

// common_grammar_needs_prefill: a grammar of the server's own goes past the
// generation prompt, a user's does not.
fn needs_prefill(t: arg::GrammarType) -> bool {
    return match t { OutputFormat, ToolCalls => true, _ => false };
}

// apply_chat_session: the template's grammar, triggers, stops and parser.
fn apply_chat_session() {
    t_chat = true;
    if chat_render::grammar.len > 0 {
        t_grammar.clear();
        t_grammar.append(chat_render::grammar);
        t_grammar_type = arg::GrammarType.ToolCalls;
    } else if t_grammar_type == arg::GrammarType.OutputFormat {
        // a schema's grammar the template does not use would refuse the generation prompt
        t_grammar.clear();
        t_grammar_type = arg::GrammarType.None;
    }
    t_grammar_lazy = chat_render::grammar_lazy;
    t_gen_prompt.clear();
    t_gen_prompt.append(chat_render::gen_prompt);
    {
        var start = 0;
        for b, i in chat_render::preserved_tokens {
            if b == 0 { add_preserved(chat_render::preserved_tokens[start..i]); start = i + 1; }
        }
    }
    {
        var start = 0;
        var n = 0;
        for b, i in chat_render::trigger_values {
            if b == 0 {
                add_trigger(chat_render::trigger_types[n], chat_render::trigger_values[start..i]);
                start = i + 1;
                n++;
            }
        }
    }
    if t_grammar_lazy && t_trig_types.len == 0 { fail(ErrorKind.InvalidRequest, "Error: no triggers set for lazy grammar!"); }
    t_chat_format = chat_render::format;
    t_stops.append(chat_render::additional_stops);
}

//
// the generation (the slot)
//

struct Stats { cache_n: i64, prompt_n: i64, prompt_ms: f64, predicted_n: i64, predicted_ms: f64,
               draft_n: i64 = 0, draft_n_accepted: i64 = 0 }

var generated: u8[>..] = [];        // the text so far
var gen_tokens: i32[>..] = [];
var fed: u8[>..] = [];              // the text sent so far (the chat parser's input)
var gen_itok: i32[>..] = [];
// the probabilities of the tokens sent (completion_token_output, with n_probs): each token's
// and its text, then those of the most likely ones (its top), whose texts are in gen_prob_text
struct TokProb { tok: i32, p: f32, at: i64, len: i64, top_at: i64, top_n: i64 }
var gen_probs: TokProb[>..] = [];
var gen_top: TokProb[>..] = [];
var gen_prob_text: u8[>..] = [];
var cur_prob = TokProb { tok: 0, p: 1.0, at: 0, len: 0, top_at: 0, top_n: 0 };     // the token being processed        // the token each byte of generated starts, -1 for the rest of its piece
var n_sent = 0;
var stop_type = Stop.None;
var stopping_word: u8[>..] = [];
var has_new_line = false;
var truncated = false;
var n_gen = 0;
var n_prompt = 0;
var stats = Stats { cache_n: 0, prompt_n: 0, prompt_ms: 0.0, predicted_n: 0, predicted_ms: 0.0, .. };
var prompt_text: u8[>..] = [];      // the prompt's tokens as text, for the response
var streaming = false;              // the response is events, and has begun

fn now_us() -> i64 { ggml::time_us() }       // ggml_time_us, as the metrics' times are

//
// server_metrics: what /metrics reports, cumulative since the server
// started; the buckets give the rates, from one /metrics to the next
//

struct Bucket { count: i64 = 0, steps: i64 = 0, t_us: i64 = 0 }   // tokens, decode steps, microseconds
struct Metrics {
    t_start: i64 = 0,
    prompt_bucket: Bucket = Bucket { .. },
    predict_bucket: Bucket = Bucket { .. },
    prompt: Bucket = Bucket { .. },     // the tokens processed, not those from the cache
    predict: Bucket = Bucket { .. },
    n_prompt_cached: i64 = 0,
    n_tokens_max: i64 = 0,
    n_decode: i64 = 0,
    n_busy_slots: i64 = 0,
    n_kv_preempted: i64 = 0,
    n_kv_preempted_tokens: i64 = 0,
    n_draft_tokens: i64 = 0,
    n_draft_accepted: i64 = 0,
    n_draft_verif_steps: i64 = 0,
}
var metrics = Metrics { .. };
var metrics_acc_pos: i64[>..] = [];     // n_accepted_per_pos: the drafts accepted up to each position
// the prompt tokens decoded since the last sync, and when the first of them was submitted
var n_prompt_queued = 0;
var t_prompt_queued = 0;
var t_decode_start = 0;

fn bucket_add(b: Bucket&, n: i64, n_steps: i64, t_us: i64) {
    b.count += n;
    b.steps += n_steps;
    b.t_us += t_us;
}

// the rate of a bucket's decode steps, so that tokens that cost no step do not inflate it
fn per_second(b: Bucket) -> f64 {
    return if b.t_us > 0 { b.steps as f64 / b.t_us * 1e6 } else { 0.0 };
}

fn metrics_queue_prompt(n: i64) {
    guard n > 0 else { return; }
    if n_prompt_queued == 0 { t_prompt_queued = t_decode_start; }
    n_prompt_queued += n;
}

fn metrics_flush_prompt() {
    guard n_prompt_queued > 0 else { return; }
    let t = now_us() - t_prompt_queued;
    bucket_add(metrics.prompt, n_prompt_queued, n_prompt_queued, t);
    bucket_add(metrics.prompt_bucket, n_prompt_queued, n_prompt_queued, t);
    n_prompt_queued = 0;
}

// After a decode of n_prompt prompt tokens, with outputs or not (metrics_post_decode).
fn metrics_post_decode(n_prompt_tokens: i64, has_output: bool) {
    metrics.n_decode++;
    for sl in slots {
        if sl.busy { metrics.n_busy_slots++; }
        metrics.n_tokens_max = max(metrics.n_tokens_max, sl.n_kv);
    }
    metrics_queue_prompt(n_prompt_tokens);
    if has_output { metrics_flush_prompt(); }
}

// The generation of slot s's request, as it is released (metrics_on_prediction).
fn metrics_on_prediction(s: i64) {
    let sl = slots[s];
    bucket_add(metrics.predict, sl.gen_n, sl.gen_n - 1, sl.gen_us);
    bucket_add(metrics.predict_bucket, sl.gen_n, sl.gen_n - 1, sl.gen_us);
    metrics.n_draft_tokens += sl.n_drafted;
    metrics.n_draft_accepted += sl.n_accepted;
    metrics.n_draft_verif_steps += sl.n_verif;
    if sl.n_verif > 0 {
        let n_max = speculative::n_max(arg::spec);
        if metrics_acc_pos.len < n_max { metrics_acc_pos.resize(n_max, 0); }
        for i in n_max { metrics_acc_pos[i] += slot_acc_pos[s * n_max + i]; }
    }
}

// The disk prompt cache's counters (server_prompt_cache_disk_stats).
struct DiskStats {
    n_saves: i64 = 0, n_loads: i64 = 0, n_evictions: i64 = 0,
    n_skips_lora: i64 = 0, n_skips_min_tokens: i64 = 0, n_skips_quota: i64 = 0,
    size_saved: i64 = 0, size_loaded: i64 = 0, t_save: i64 = 0, t_load: i64 = 0,
}
var disk_stats = DiskStats { .. };

// metric_value_str: a whole number in full, else as an ostream writes a double
fn metric_value(o: u8[>..]&, v: f64) {
    if v == floor(v) && abs(v) < 9007199254740992.0 {
        format(o, v as i64);
        return;
    }
    var buf: u8[64] = [0; 64];
    let n = number::c_fmt_g(buf[..], v);
    o.append(buf[..n]);
}

fn metric(o: u8[>..]&, kind: const u8[:], name: const u8[:], help: const u8[:], v: f64) {
    format(o, "# HELP llamacpp:", name, " ", help, "\n# TYPE llamacpp:", name, " ", kind, "\nllamacpp:", name, " ");
    metric_value(o, v);
    o.push('\n');
}

// GET /metrics (server_task_result_metrics::to_metrics), in Prometheus' text
// format; the buckets reset after it, as the task asks.
fn route_metrics() {
    guard arg::params.endpoint_metrics else {
        fail(ErrorKind.NotSupported, "This server does not support metrics endpoint. Start it with `--metrics`");
    }
    new_id();
    var n_processing = 0;
    for sl in slots { if sl.busy { n_processing++; } }
    let n_deferred = waiting.len + deferred.len + embd_tasks.len;
    var d = disk_stats;
    var n_files = 0;
    var size = 0;
    if disk_on {
        n_files = disk_entries.len;
        size = disk_size();
    } else {
        d = DiskStats { .. };
    }
    var o: u8[>..] = [];
    let ctr = "counter";
    metric(o, ctr, "prompt_tokens_total", "Number of prompt tokens processed, excluding cached tokens", metrics.prompt.count);
    metric(o, ctr, "prompt_tokens_cached_total", "Number of prompt tokens reused from the cache", metrics.n_prompt_cached);
    metric(o, ctr, "prompt_seconds_total", "Total time spent processing prompts", metrics.prompt.t_us / 1e6);
    metric(o, ctr, "tokens_predicted_total", "Number of generation tokens processed", metrics.predict.count);
    metric(o, ctr, "tokens_predicted_seconds_total", "Total time spent generating tokens", metrics.predict.t_us / 1e6);
    metric(o, ctr, "n_decode_total", "Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding", metrics.n_decode);
    metric(o, ctr, "n_tokens_max", "Largest observed sequence length (prompt + generation)", metrics.n_tokens_max);
    metric(o, ctr, "kv_preemptions_total", "Requests paused to recompute later because the KV cache was full", metrics.n_kv_preempted);
    metric(o, ctr, "kv_preempted_tokens_total", "Tokens whose KV cells were freed by preemption and must be recomputed", metrics.n_kv_preempted_tokens);
    metric(o, ctr, "spec_decode_num_draft_tokens_total", "Speculative: Total draft tokens generated", metrics.n_draft_tokens);
    metric(o, ctr, "spec_decode_num_accepted_tokens_total", "Speculative: Total draft tokens accepted by the target model", metrics.n_draft_accepted);
    metric(o, ctr, "spec_decode_num_drafts_total", "Speculative: Total speculative decoding verification steps", metrics.n_draft_verif_steps);
    metric(o, ctr, "prompt_cache_disk_saves_total", "Disk prompt cache: Number of prompts saved", d.n_saves);
    metric(o, ctr, "prompt_cache_disk_save_bytes_total", "Disk prompt cache: Number of bytes written", d.size_saved);
    metric(o, ctr, "prompt_cache_disk_save_seconds_total", "Disk prompt cache: Total time spent saving prompts", d.t_save / 1e6);
    metric(o, ctr, "prompt_cache_disk_loads_total", "Disk prompt cache: Number of prompts loaded", d.n_loads);
    metric(o, ctr, "prompt_cache_disk_load_bytes_total", "Disk prompt cache: Number of bytes read", d.size_loaded);
    metric(o, ctr, "prompt_cache_disk_load_seconds_total", "Disk prompt cache: Total time spent loading prompts", d.t_load / 1e6);
    metric(o, ctr, "prompt_cache_disk_evictions_total", "Disk prompt cache: Number of files removed to stay under the size limit", d.n_evictions);
    let gauge = "gauge";
    metric(o, gauge, "prompt_tokens_seconds", "Average prompt throughput in tokens/s", per_second(metrics.prompt_bucket));
    metric(o, gauge, "predicted_tokens_seconds", "Average generation throughput in tokens/s", per_second(metrics.predict_bucket));
    metric(o, gauge, "requests_processing", "Number of requests processing", n_processing);
    metric(o, gauge, "requests_deferred", "Number of requests deferred", n_deferred);
    metric(o, gauge, "n_busy_slots_per_decode", "Average number of busy slots per llama_decode() call",
           metrics.n_busy_slots / max(metrics.n_decode as f64, 1.0));
    metric(o, gauge, "prompt_cache_disk_files", "Disk prompt cache: Number of files in the directory", n_files);
    metric(o, gauge, "prompt_cache_disk_bytes", "Disk prompt cache: Size of the directory in bytes", size);
    o.append("# HELP llamacpp:prompt_cache_disk_skips_total Disk prompt cache: Number of saves skipped by reason\n");
    o.append("# TYPE llamacpp:prompt_cache_disk_skips_total counter\n");
    format(o, "llamacpp:prompt_cache_disk_skips_total{reason=\"lora\"} ", d.n_skips_lora, "\n");
    format(o, "llamacpp:prompt_cache_disk_skips_total{reason=\"min_tokens\"} ", d.n_skips_min_tokens, "\n");
    format(o, "llamacpp:prompt_cache_disk_skips_total{reason=\"quota\"} ", d.n_skips_quota, "\n");
    if metrics_acc_pos.len > 0 {
        o.append("# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens per draft position\n");
        o.append("# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter\n");
        for v, i in metrics_acc_pos {
            format(o, "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"", i, "\"} ", v, "\n");
        }
    }
    metrics.prompt_bucket = Bucket { .. };
    metrics.predict_bucket = Bucket { .. };
    respond_with(200, str("text/plain; version=0.0.4\tProcess-Start-Time-Unix: ", metrics.t_start), o);
}

// POST /props: no global property is changed yet, as in llama-server.
fn route_props_post() {
    guard arg::params.endpoint_props else {
        fail(ErrorKind.NotSupported, "This server does not support changing global properties. Start it with `--props`");
    }
    respond_json("{\"success\":true}");
}

// find_stopping_strings: the earliest stop string in text, at its end only
// (with last_len, the last token's piece) when full, or a stop string's
// start at the end when partial; -1 if none. A full stop sets the stop.
fn find_stop(text: const u8[:], last_len: i64, full: bool) -> i64 {
    var stop_pos = -1;
    var start = 0;
    for b, i in t_stops {
        guard b == 0 else { continue; }
        let word = t_stops[start..i];
        start = i + 1;
        if word.len == 0 { continue; }
        var pos = -1;
        if full {
            let tmp = word.len + last_len;
            let from = if text.len > tmp { text.len - tmp } else { 0 };
            let at = find(text[from..], word);
            pos = if at >= 0 { from + at } else { -1 };
        } else {
            pos = partial_stop(text, word);
        }
        if pos >= 0 && (stop_pos < 0 || pos < stop_pos) {
            if full {
                stop_type = Stop.Word;
                stopping_word.clear();
                stopping_word.append(word);
            }
            stop_pos = pos;
        }
    }
    return stop_pos;
}

// string_find_partial_stop: where text ends with a start of stop, or -1.
fn partial_stop(text: const u8[:], stop: const u8[:]) -> i64 {
    guard text.len > 0 && stop.len > 0 else { return -1; }
    let last = text[text.len - 1];
    var len = min(text.len, stop.len);
    while len > 0 {
        if stop[len - 1] == last && ends_with(text, stop[..len]) { return text.len - len; }
        len--;
    }
    return -1;
}

// The previous chat message, for the stream's diffs.
var prev_content: u8[>..] = [];
var prev_reasoning: u8[>..] = [];
var prev_calls: u8[>..] = [];       // name, arguments, id: each ended by a NUL
var call_ids: u8[>..] = [];         // the ids given to the calls so far, each ended by a NUL
var n_prev_calls = 0;

fn reset_chat_state() {
    anth_thinking_started = false;
    anth_text_started = false;
    asr_started = false;
    resp_created = false;
    resp_fc_id.clear();
    prev_content.clear();
    prev_reasoning.clear();
    prev_calls.clear();
    call_ids.clear();
    n_prev_calls = 0;
}

fn nth(list: const u8[:], n: i64) -> const u8[:] {
    var start = 0;
    var k0 = 0;
    for b, i in list {
        guard b == 0 else { continue; }
        if k0 == n { return list[start..i]; }
        k0++;
        start = i + 1;
    }
    return "";
}

fn random_string() -> u8[>..] {
    let chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    var out: u8[>..] = [];
    for i in 32 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        out.push(chars[(rng_state % 62) as! i64]);
    }
    return out;
}
var rng_state: u64 = 0x9E3779B97F4A7C15;

// The id of call i: the parser's, or a new random one (set_tool_call_ids).
fn call_id(i: i64, parsed: const u8[:]) -> u8[>..] {
    while list_count(call_ids) <= i {
        if parsed.len > 0 && list_count(call_ids) == i { call_ids.append(parsed); } else { call_ids.append(random_string()); }
        call_ids.push(0);
    }
    return str(nth(call_ids, i));
}

// common_sampler_init's prefill tokens: the generation prompt's, less a
// space some tokenizers put before the first special token.
fn prefill_tokens() -> i32[>..] {
    var ids: i32[>..] = [];
    vocab::tokenize(t_gen_prompt, false, true, ids);
    var out: i32[>..] = [];
    for id, j in ids {
        let p = piece(id, true);
        if j == 0 && p.len > 0 && is_space(p[0]) && !is_space(t_gen_prompt[0]) { continue; }
        out.push(id);
    }
    return out;
}

// The token each byte of the generation prompt starts (common_chat_input_tokenize);
// none if the pieces do not give back the text.
fn gen_prompt_tokens(text: const u8[:], out: i32[>..]&) {
    out.clear();
    var ids: i32[>..] = [];
    vocab::tokenize(text, false, true, ids);
    var back: u8[>..] = [];
    for id, i in ids {
        let pc = piece(id, true);
        // some tokenizers put a space before the first special token
        if i == 0 && pc.len > 0 && is_space_byte(pc[0]) && !(text.len > 0 && is_space_byte(text[0])) { continue; }
        if pc.len == 0 { continue; }
        back.append(pc);
        out.push(id);
        for k in pc.len - 1 { out.push(-1); }
    }
    if back != text { out.clear(); }
}

fn is_space_byte(c: u8) -> bool { c == ' ' || (c >= 9 && c <= 13) }

// The chat message of the output: parsed into chat_peg's content_text,
// reasoning_text and calls (an empty parse keeps the previous message).
fn parse_chat(text: const u8[:], partial: bool) -> bool {
    // the tokens of the text, which is the generation so far or a start of it
    let known = text.len <= generated.len && gen_itok.len == generated.len && generated[..text.len] == text;
    let toks = if known { gen_itok[..text.len] } else { gen_itok[..0] };
    if !chat_apply::parse_tokens(text, toks, partial) {
        if partial { return false; }
        log(str("parse_chat: unparsed ", chat_apply::format_name(chat_render::format), " output: ", chat_apply::input_text));
        fail(ErrorKind.Server, chat_apply::err);
    }
    let empty = chat_peg::content_text.len == 0 && chat_peg::reasoning_text.len == 0 && chat_peg::calls.len == 0;
    return !empty;
}

// The message's diffs from the previous one, as chunks' deltas, into
// deltas (each ended by a NUL); then the message becomes the previous one.
// The diffs of the last chat_diffs, as common_chat_msg_diff: a reasoning or
// content delta (text), or a tool call's (idx, and its id, name and arguments
// deltas), the texts in diff_text.
enum DiffKind { Reasoning, Content, Call }
struct Diff { kind: DiffKind, idx: i64, text: Span, id: Span, name: Span, args: Span }
var diffs: Diff[>..] = [];
var diff_text: u8[>..] = [];
fn diff_span(t: const u8[:]) -> Span {
    let at = diff_text.len;
    diff_text.append(t);
    return Span { at: at, len: t.len };
}
fn dt(sp: Span) -> const u8[:] { diff_text[sp.at..sp.at + sp.len] }

fn chat_diffs(deltas: u8[>..]&) {
    diffs.clear();
    diff_text.clear();
    fn string_diff(last: const u8[:], cur: const u8[:]) -> u8[>..] {
        if last.len == 0 { return str(cur); }
        if !starts_with(cur, last) {
            if starts_with(last, cur) { return str(""); }
            fail(ErrorKind.Server, str("Invalid diff: '", last, "' not found at start of '", cur, "'"));
        }
        return str(cur[last.len..]);
    }
    fn delta_call(idx: i64, id: const u8[:], name: const u8[:], args: const u8[:]) {
        diffs.push(Diff { kind: DiffKind.Call, idx: idx, text: Span { at: 0, len: 0 }, id: diff_span(id), name: diff_span(name), args: diff_span(args) });
        var o: u8[>..] = [];
        o.push('{');
        k(o, "tool_calls");
        o.append("[{");
        ki(o, "index", idx);
        if id.len > 0 { ks(o, "id", id); ks(o, "type", "function"); }
        if name.len > 0 || args.len > 0 {
            k(o, "function");
            o.push('{');
            if name.len > 0 { ks(o, "name", name); }
            if args.len > 0 { ks(o, "arguments", args); }
            o.push('}');
        }
        o.append("}]}");
        deltas.append(o);
        deltas.push(0);
    }
    var content: u8[>..] = [];
    content.append(chat_peg::content_text);
    var reasoning: u8[>..] = [];
    reasoning.append(chat_peg::reasoning_text);
    var calls: u8[>..] = [];
    let ncalls = chat_peg::calls.len;
    for cl, i in chat_peg::calls {
        calls.append(chat_peg::t(cl.name));
        calls.push(0);
        calls.append(chat_peg::t(cl.arguments));
        calls.push(0);
        calls.append(call_id(i, chat_peg::t(cl.id)));
        calls.push(0);
    }
    let none = Span { at: 0, len: 0 };
    if prev_reasoning != reasoning {
        let d = string_diff(prev_reasoning, reasoning);
        diffs.push(Diff { kind: DiffKind.Reasoning, idx: -1, text: diff_span(d), id: none, name: none, args: none });
        var o: u8[>..] = [];
        o.push('{');
        ks(o, "reasoning_content", d);
        o.push('}');
        deltas.append(o);
        deltas.push(0);
    }
    if prev_content != content {
        let d = string_diff(prev_content, content);
        diffs.push(Diff { kind: DiffKind.Content, idx: -1, text: diff_span(d), id: none, name: none, args: none });
        var o: u8[>..] = [];
        o.push('{');
        ks(o, "content", d);
        o.push('}');
        deltas.append(o);
        deltas.push(0);
    }
    if ncalls < n_prev_calls { fail(ErrorKind.Server, "Invalid diff: now finding less tool calls!"); }
    if n_prev_calls > 0 {
        let idx = n_prev_calls - 1;
        let pname = nth(prev_calls, 3 * idx);
        let pargs = nth(prev_calls, 3 * idx + 1);
        let pid = nth(prev_calls, 3 * idx + 2);
        let nname = nth(calls, 3 * idx);
        let nargs = nth(calls, 3 * idx + 1);
        let nid = nth(calls, 3 * idx + 2);
        if pname != nname && pname.len > 0 && nname.len > 0 && !starts_with(nname, pname) { fail(ErrorKind.Server, "Invalid diff: tool call mismatch!"); }
        let args_diff = string_diff(pargs, nargs);
        if args_diff.len > 0 || pid != nid || pname != nname {
            let changed = pid != nid || pname != nname;
            delta_call(idx, if changed { nid } else { "" }, if changed { nname } else { "" }, args_diff);
        }
    }
    for idx in n_prev_calls..ncalls {
        delta_call(idx, nth(calls, 3 * idx + 2), nth(calls, 3 * idx), nth(calls, 3 * idx + 1));
    }
    prev_content.clear();
    prev_content.append(content);
    prev_reasoning.clear();
    prev_reasoning.append(reasoning);
    prev_calls.clear();
    prev_calls.append(calls);
    n_prev_calls = ncalls;
}

// common_chat_msg::to_json_oaicompat of the previous message.
fn chat_msg_json(o: u8[>..]&) {
    o.push('{');
    ks(o, "role", "assistant");
    ks(o, "content", prev_content);
    if prev_reasoning.len > 0 { ks(o, "reasoning_content", prev_reasoning); }
    if n_prev_calls > 0 {
        k(o, "tool_calls");
        o.push('[');
        for i in n_prev_calls {
            sep(o);
            o.push('{');
            ks(o, "type", "function");
            k(o, "function");
            o.push('{');
            ks(o, "name", nth(prev_calls, 3 * i));
            ks(o, "arguments", nth(prev_calls, 3 * i + 1));
            o.push('}');
            let id = nth(prev_calls, 3 * i + 2);
            if id.len > 0 { ks(o, "id", id); }
            o.push('}');
        }
        o.push(']');
    }
    o.push('}');
}

fn stats_json(o: u8[>..]&) {
    o.push('{');
    ki(o, "cache_n", stats.cache_n);
    ki(o, "prompt_n", stats.prompt_n);
    // server_slot_stats: the generation's steps, the first token free (it comes from the prompt's logits); 0 without a divisor
    let n_steps = if stats.predicted_n > 0 { stats.predicted_n - 1 } else { 0 };
    kd(o, "prompt_ms", stats.prompt_ms);
    kd(o, "prompt_per_token_ms", if stats.prompt_n > 0 { stats.prompt_ms / stats.prompt_n } else { 0.0 });
    kd(o, "prompt_per_second", if stats.prompt_ms > 0.0 { 1e3 / stats.prompt_ms * stats.prompt_n } else { 0.0 });
    ki(o, "predicted_n", stats.predicted_n);
    kd(o, "predicted_ms", stats.predicted_ms);
    kd(o, "predicted_per_token_ms", if n_steps > 0 { stats.predicted_ms / n_steps } else { 0.0 });
    kd(o, "predicted_per_second", if stats.predicted_ms > 0.0 { 1e3 / stats.predicted_ms * n_steps } else { 0.0 });
    if stats.draft_n > 0 {
        ki(o, "draft_n", stats.draft_n);
        ki(o, "draft_n_accepted", stats.draft_n_accepted);
    }
    o.push('}');
}

fn usage_json(o: u8[>..]&) {
    o.push('{');
    ki(o, "completion_tokens", n_gen);
    ki(o, "prompt_tokens", n_prompt);
    ki(o, "total_tokens", n_gen + n_prompt);
    k(o, "prompt_tokens_details");
    o.push('{');
    ki(o, "cached_tokens", stats.cache_n);
    o.push('}');
    o.push('}');
}

fn unix_time() -> i64 { time_ns() / 1000000000 }

// The fields of an OpenAI chunk that follow its choices.
fn chunk_tail(o: u8[>..]&, object: const u8[:]) {
    ki(o, "created", unix_time());
    ks(o, "id", t_cmpl_id);
    ks(o, "model", model_name);
    ks(o, "system_fingerprint", BUILD_INFO);
    ks(o, "object", object);
}

// One event: "data: <text>\n\n".
// Events already in SSE form (format_anthropic_sse).
fn send_raw(events: const u8[:]) {
    if !streaming {
        reply_head(200, "text/event-stream", -1);
        streaming = true;
        stream_begun();
    }
    if !reply_part(events, false) { client_gone = true; }
    if t_sess >= 0 { sess_append(t_sess, events); }
}

// A stream begun with a conversation id: its session
fn stream_begun() {
    guard t_conv.len > 0 && t_sess < 0 else { return; }
    t_sess = sess_create(t_conv);
    if loaded >= 0 { slots[loaded].sess = t_sess; }
}

// The generation stops: its session cancelled, or without one, its client gone
fn stopped() -> bool { if t_sess >= 0 { sess_cancelled(t_sess) } else { client_gone } }

fn send(data: const u8[:]) {
    if !streaming {
        reply_head(200, "text/event-stream", -1);
        streaming = true;
        stream_begun();
    }
    var o: u8[>..] = [];
    format(o, "data: ", data, "\n\n");
    if !reply_part(o, false) { client_gone = true; }
    if t_sess >= 0 { sess_append(t_sess, o); }
}
var client_gone = false;

// A chat chunk with one delta (a JSON object), unfinished.
fn chat_chunk(o: u8[>..]&, delta: const u8[:], finish: const u8[:], logprobs: const u8[:] = "") {
    o.push('{');
    k(o, "choices");
    o.append("[{");
    if finish.len > 0 { ks(o, "finish_reason", finish); } else { kraw(o, "finish_reason", "null"); }
    ki(o, "index", 0);
    kraw(o, "delta", delta);
    if logprobs.len > 0 { kraw(o, "logprobs", logprobs); }
    o.append("}]");
    ki(o, "created", unix_time());
    ks(o, "id", t_cmpl_id);
    ks(o, "model", model_name);
    ks(o, "system_fingerprint", BUILD_INFO);
    ks(o, "object", "chat.completion.chunk");
}

// send_partial_response with the token's text (text_to_send).
fn send_partial(tok: i32, text: const u8[:]) {
    let with_stats = stop_type != Stop.None || t_timings_per_token;
    if with_stats { finish_stats(); }
    // the token's probabilities (prob_output), when it has any
    var probs: u8[>..] = [];
    if t_sp.n_probs > 0 && gen_probs.len > 0 && gen_probs[gen_probs.len - 1].top_n > 0 {
        probs_json(probs, gen_probs[gen_probs.len - 1..]);
    }
    match t_res_type {
        None => {
            var o: u8[>..] = [];
            o.push('{');
            ki(o, "index", 0);
            ks(o, "content", text);
            k(o, "tokens");
            o.push('[');
            ei(o, tok);
            o.push(']');
            kb(o, "stop", false);
            ki(o, "id_slot", -1);
            ki(o, "tokens_predicted", n_gen);
            ki(o, "tokens_evaluated", n_prompt);
            if with_stats { k(o, "timings"); stats_json(o); }
            if probs.len > 0 { kraw(o, "completion_probabilities", probs); }
            o.push('}');
            send(o);
        },
        OaiCmpl => {
            var o: u8[>..] = [];
            o.push('{');
            k(o, "choices");
            o.append("[{");
            ks(o, "text", text);
            ki(o, "index", 0);
            if probs.len > 0 { kraw(o, "logprobs", str("{\"content\":", probs, "}")); } else { kraw(o, "logprobs", "null"); }
            kraw(o, "finish_reason", "null");
            o.append("}]");
            ki(o, "created", unix_time());
            ks(o, "model", model_name);
            ks(o, "system_fingerprint", BUILD_INFO);
            ks(o, "object", "text_completion");
            ks(o, "id", t_cmpl_id);
            if with_stats { k(o, "timings"); stats_json(o); }
            o.push('}');
            send(o);
        },
        Anthropic => {
            fed.append(text);
            var deltas: u8[>..] = [];
            if parse_chat(fed, true) { chat_diffs(deltas); } else { diffs.clear(); }
            var ev: u8[>..] = [];
            if n_gen == 1 { anth_message_start(ev); }
            let thinking0 = anth_thinking_started;
            let text0 = anth_text_started;
            anth_events(ev, prev_reasoning.len > 0, thinking0, text0, false);
            // the blocks started, for the next chunk (task_result_state)
            for d in diffs {
                if d.kind == DiffKind.Reasoning { anth_thinking_started = true; }
                if d.kind == DiffKind.Content { anth_text_started = true; }
            }
            if ev.len > 0 { send_raw(ev); }
        },
        OaiAsr => {
            // only the parsed content is the transcript (Qwen3-ASR's "language XXX" prefix is reasoning),
            // with no leading space
            fed.append(text);
            var deltas: u8[>..] = [];
            if parse_chat(fed, true) { chat_diffs(deltas); } else { diffs.clear(); }
            var ev: u8[>..] = [];
            for d in diffs {
                guard d.kind == DiffKind.Content else { continue; }
                let delta = if asr_started { dt(d.text) } else { lstrip_space(dt(d.text)) };
                guard delta.len > 0 else { continue; }
                var o: u8[>..] = [];
                o.push('{');
                ks(o, "type", "transcript.text.delta");
                ks(o, "delta", delta);
                o.push('}');
                format(ev, "data: ", o, "\n\n");
                asr_started = true;
            }
            if ev.len > 0 { send_raw(ev); }
        },
        OaiResp => {
            fed.append(text);
            var deltas: u8[>..] = [];
            if parse_chat(fed, true) { chat_diffs(deltas); } else { diffs.clear(); }
            let created0 = resp_created;
            if !resp_created && n_gen == 1 { resp_created = true; }
            var ev: u8[>..] = [];
            resp_events(ev, created0, prev_reasoning.len > 0, with_stats);
            // the blocks started and the last call begun, for the next chunk (task_result_state)
            for d in diffs {
                if d.kind == DiffKind.Reasoning && dt(d.text).len > 0 { anth_thinking_started = true; }
                if d.kind == DiffKind.Content && dt(d.text).len > 0 { anth_text_started = true; }
                if d.kind == DiffKind.Call && dt(d.name).len > 0 { resp_fc_id.clear(); resp_fc_id.append(dt(d.id)); }
            }
            if ev.len > 0 { send_raw(ev); }
        },
        _ => {
            var deltas: u8[>..] = [];
            if n_gen == 1 { deltas.append("{\"role\":\"assistant\",\"content\":null}"); deltas.push(0); }
            fed.append(text);
            if parse_chat(fed, true) { chat_diffs(deltas); }
            let n = list_count(deltas);
            for i in n {
                var o: u8[>..] = [];
                let lp: u8[>..] = if i == n - 1 && probs.len > 0 { str("{\"content\":", probs, "}") } else { "" };
                chat_chunk(o, nth(deltas, i), "", lp);
                if i == n - 1 && with_stats { k(o, "timings"); stats_json(o); }
                o.push('}');
                send(o);
            }
        },
    }
}

// us (ggml_time_us): when the prompt began, when its first token came, and the last step
var t_prompt_start = 0;
var t_gen_start = 0;
var t_last = 0;

fn finish_stats() {
    stats.predicted_n = n_gen;
    // t_gen_ms: at least 1 us once the generation began, the first token can land in the same us as the prompt's end
    stats.predicted_ms = if n_gen > 0 { max(1, t_last - t_gen_start) / 1000.0 } else { 0.0 };
    if loaded >= 0 {
        stats.draft_n = slots[loaded].n_drafted;
        stats.draft_n_accepted = slots[loaded].n_accepted;
    }
}

// process_token: the token's text checked for stops; false when the generation ends.
fn process_token(tok: i32, piece0: const u8[:]) -> bool {
    generated.append(piece0);
    if piece0.len > 0 {
        gen_itok.push(tok);
        for i in piece0.len - 1 { gen_itok.push(-1); }
    }
    if t_return_tokens { gen_tokens.push(tok); }
    var has_next = true;
    let incomplete = utf8_complete(generated) < generated.len;
    if !incomplete {
        var pos = min(n_sent, generated.len);
        var test: u8[>..] = [];
        test.append(generated[pos..]);
        var send_text = true;
        var stop_pos = find_stop(test, piece0.len, true);
        if stop_pos >= 0 {
            has_next = false;
            generated.resize(pos + stop_pos);
            pos = min(n_sent, generated.len);
        } else if !vocab::is_eog(tok) {
            stop_pos = find_stop(test, piece0.len, false);
            send_text = stop_pos < 0;
        }
        var text_to_send: u8[>..] = [];
        if send_text {
            text_to_send.append(generated[pos..]);
            n_sent += text_to_send.len;
        }
        // add_token: the token's probabilities, with the text it sent
        if t_sp.n_probs > 0 {
            var rec = cur_prob;
            rec.at = gen_prob_text.len;
            rec.len = text_to_send.len;
            gen_prob_text.append(text_to_send);
            gen_probs.push(rec);
        }
        if t_stream { send_partial(tok, text_to_send); }
        if find(text_to_send, "\n") >= 0 { has_new_line_now = true; }
    }
    if !ctx_shift && slots[loaded].n + 1 >= n_ctx_slot() {
        truncated = true;
        stop_type = Stop.LimitContext;
        has_next = false;
    }
    if n_gen > 0 && has_next && t_n_predict != -1 && t_n_predict - n_gen <= 0 {
        stop_type = Stop.LimitToken;
        has_next = false;
    }
    if has_new_line && t_n_indent > 0 {
        if last_nl_pos > 0 {
            var pos = last_nl_pos;
            var n_indent = 0;
            while pos < generated.len && (generated[pos] == ' ' || generated[pos] == '\t') { n_indent++; pos++; }
            if pos < generated.len && n_indent < t_n_indent {
                // the token or context limit, when it stopped the generation, stays the reason
                if stop_type != Stop.LimitToken && stop_type != Stop.LimitContext { stop_type = Stop.LimitIndent; }
                has_next = false;
                generated.resize(pos);
            }
        }
        let rest = find(generated[last_nl_pos..], "\n");
        if rest >= 0 { last_nl_pos = last_nl_pos + rest + 1; }
    }
    if has_new_line_now {
        has_new_line = true;
        has_new_line_now = false;
        if stop_type == Stop.None && t_max_predict_ms > 0 && max(1, t_last - t_gen_start) / 1000.0 > t_max_predict_ms {
            stop_type = Stop.LimitTime;
            has_next = false;
        }
    }
    if vocab::is_eog(tok) {
        stop_type = Stop.Eos;
        has_next = false;
    }
    slots[loaded].has_next_token = has_next;
    return has_next;
}
var has_new_line_now = false;
var last_nl_pos = 0;

//
// the slots: each request's state, kept while the globals hold another's
//

// The sampler, and its grammar.
fn sampler_state(st: stash::Stash&) {
    stash::keep_value(st, ch);
    stash::keep(st, sampler::dry_heads);
    stash::keep(st, sampler::dry_tails);
    stash::keep(st, grammar::elems);
    stash::keep(st, grammar::rule_at);
    stash::keep_value(st, grammar::partial);
    stash::keep(st, grammar::sdata);
    stash::keep(st, grammar::sets);
    stash::keep_value(st, grammar::cur_n);
    stash::keep_value(st, grammar::awaiting);
    stash::keep(st, grammar::tbuf);
    stash::keep(st, grammar::tpos);
    stash::keep(st, grammar::ttokens);
    stash::keep(st, grammar::twords);
    stash::keep(st, grammar::tword_at);
    stash::keep(st, grammar::tpat);
}

// What a slot's request keeps from one token to the next, here and in the
// modules its generation uses: all of it, in one list.
fn slot_state(st: stash::Stash&) {
    // the task
    stash::keep_value(st, t_res_type);
    stash::keep_value(st, t_stream);
    stash::keep_value(st, t_include_usage);
    stash::keep_value(st, t_timings_per_token);
    stash::keep_value(st, t_return_tokens);
    stash::keep_value(st, t_cache_prompt);
    stash::keep_value(st, t_n_predict);
    stash::keep_value(st, t_n_keep);
    stash::keep_value(st, t_n_discard);
    stash::keep_value(st, t_n_indent);
    stash::keep_value(st, t_max_predict_ms);
    stash::keep_value(st, t_sp);
    stash::keep_value(st, t_ignore_eos);
    stash::keep_value(st, t_post_probs);
    stash::keep(st, t_stops);
    stash::keep(st, t_logit_bias);
    stash::keep(st, t_lora_ids);
    stash::keep(st, t_conv);
    stash::keep_value(st, t_sess);
    stash::keep(st, t_lora_vals);
    stash::keep(st, t_grammar);
    stash::keep_value(st, t_grammar_lazy);
    stash::keep_value(st, t_grammar_type);
    stash::keep(st, t_trig_types);
    stash::keep(st, t_trig_values);
    stash::keep(st, t_trig_tokens);
    stash::keep(st, t_preserved);
    stash::keep_value(st, t_chat);
    stash::keep_value(st, t_chat_format);
    stash::keep_value(st, t_reasoning_format);
    stash::keep(st, t_gen_prompt);
    stash::keep(st, t_cmpl_id);
    stash::keep_value(st, t_rb_control);
    stash::keep_value(st, t_embd_norm);
    stash::keep_value(st, t_embd_b64);
    stash::keep(st, t_embd_model);
    stash::keep(st, resp_id);
    stash::keep(st, resp_rs_id);
    stash::keep(st, resp_msg_id);
    // the generation
    stash::keep(st, generated);
    stash::keep(st, gen_itok);
    stash::keep(st, gen_probs);
    stash::keep(st, gen_top);
    stash::keep(st, gen_prob_text);
    stash::keep(st, chat_apply::gen_prompt_toks);
    stash::keep(st, gen_tokens);
    stash::keep(st, fed);
    stash::keep_value(st, n_sent);
    stash::keep_value(st, stop_type);
    stash::keep(st, stopping_word);
    stash::keep_value(st, has_new_line);
    stash::keep_value(st, has_new_line_now);
    stash::keep_value(st, last_nl_pos);
    stash::keep_value(st, truncated);
    stash::keep_value(st, n_gen);
    stash::keep_value(st, n_prompt);
    stash::keep_value(st, stats);
    stash::keep(st, prompt_text);
    stash::keep_value(st, t_prompt_start);
    stash::keep_value(st, t_gen_start);
    stash::keep_value(st, t_last);
    // the chat message so far
    stash::keep(st, prev_content);
    stash::keep(st, prev_reasoning);
    stash::keep(st, prev_calls);
    stash::keep_value(st, anth_thinking_started);
    stash::keep_value(st, anth_text_started);
    stash::keep_value(st, asr_started);
    stash::keep_value(st, resp_created);
    stash::keep(st, resp_fc_id);
    stash::keep(st, call_ids);
    stash::keep_value(st, n_prev_calls);
    // the response
    stash::keep_value(st, streaming);
    stash::keep_value(st, client_gone);
    stash::keep_value(st, reply_to);
    stash::keep_value(st, reply_piece);
    stash::keep_value(st, reply_job);
    stash::keep(st, head_msg);
    stash::keep_value(st, begun);
    sampler_state(st);
    // the chat format's parser
    stash::keep(st, peg::pt);
    stash::keep(st, peg::ps);
    stash::keep(st, peg::kids);
    stash::keep(st, peg::ranges);
    stash::keep(st, peg::rules);
    stash::keep(st, peg::arenas);
    stash::keep_value(st, peg::cur);
    stash::keep_value(st, chat_render::format);
    stash::keep(st, chat_render::gen_prompt);
    stash::keep_value(st, chat_render::parser);
    stash::keep_value(st, chat_apply::content_only);
}

// The slot whose request's state the globals hold, or -1; the other slots
// at work have theirs in states.
var loaded = -1;
var states = slice_pool<u8> {};

fn state_of(s: i64) -> u8[:] { states.items[slots[s].state_at..slots[s].state_at + slots[s].state_len] }

// Puts the globals' state away, for a request of another slot or of none.
fn unload() {
    guard loaded >= 0 else { return; }
    var st = stash::Stash { .. };
    slot_state(st);
    let run = states.alloc_copy(st.bytes);
    slots[loaded].state_at = states.items.range_index(run);
    slots[loaded].state_len = run.len;
    loaded = -1;
}

// Brings the state of slot s, which is at work, back to the globals.
fn load(s: i64) {
    guard loaded != s else { return; }
    unload();
    var st = stash::Stash { loading: true, .. };
    st.bytes.append(state_of(s));
    states.free_slice(state_of(s));
    slot_state(st);
    loaded = s;
}

// common_init_from_params' warmup: an empty run, its cache cleared after.
// An encoder-decoder model's encoder runs too, and the decoder keeps its
// output (llama_memory_clear leaves it): llama-server's requests read it,
// as it never runs the encoder itself.
fn warmup() {
    var tmp: i32[>..] = [];
    if vocab::special_bos_id != vocab::TOKEN_NULL { tmp.push(vocab::special_bos_id); }
    if vocab::special_eos_id != vocab::TOKEN_NULL { tmp.push(vocab::special_eos_id); }
    if tmp.len == 0 { tmp.push(0); }
    if model::has_encoder(m) {
        guard context::encode(c, m, tmp) else { return; }
        var start = model::decoder_start_token(m);
        if start == vocab::TOKEN_NULL { start = vocab::special_bos_id; }
        tmp.clear();
        tmp.push(start);
    }
    tmp.resize(min(tmp.len, n_batch));
    var logits: f32[>..] = [];
    context::decode(c, m, tmp, logits);
    context::clear(c);
}

// The slot's request is over (release): the slot is free for another.
fn release(s: i64) {
    // callback_on_reset: the generation's metrics, before its stats are reset
    if slots[s].gen_n > 0 { metrics_on_prediction(s); }
    slots[s].gen_n = 0;
    slots[s].gen_us = 0;
    if loaded == s { loaded = -1; } else { states.free_slice(state_of(s)); }
    slots[s].busy = false;
    slots[s].generating = false;
    slots[s].paused = false;
    slots[s].n_draft = 0;
    slots[s].replay = false;
    slots[s].out = -1;
    slots[s].used_at = clock_ns();
    if slots[s].donor >= 0 {
        wait_prompts.free_slice(waiting_prompt(s));
        wait_drop_media(s, false);
    }
    slots[s].donor = -1;
    slots[s].can_donate = false;
    n_slot_release++;
}

// The end of the response of slot s, whose state is loaded: its session's too.
fn finish(s: i64) {
    if streaming { reply_part("", true); }
    if t_sess >= 0 { sess_finalize(t_sess); }
    slots[s].sess = -1;
    release(s);
}

//
// resumable streams (server-stream.cpp): a streamed completion of a request
// with an X-Conversation-Id header also goes to a session of that id (its
// last 4 MiB), which GET /v1/stream replays from an offset and follows,
// POST /v1/streams/lookup lists and DELETE /v1/stream cancels; its
// generation goes on when its client leaves. A session ends with its
// stream and is dropped 300 s after, the drops checked every 60 s. A new
// session of an id cancels the one before, whose readers follow it to its end.
//
let STREAM_MAX_BYTES = 4 * 1024 * 1024;
let STREAM_TTL = 300;
let STREAM_GC_INTERVAL = 60;
struct Session { uid: i64, id_at: i64, id_len: i64, data_at: i64, data_len: i64, data_cap: i64, dropped: i64,
                 done: bool = false, cancelled: bool = false, evicted: bool = false, started: i64, completed: i64 = 0 }
var sessions: Session[>..] = [];
var sess_ids = slice_pool<u8> {};
var sess_data = slice_pool<u8> {};
var sess_next_uid = 0;
var sess_gc_at = 0;
// the GET /v1/stream that follow a session (uid), up to offset sent
struct Reader { sess: i64, reply: http::MailAddress, piece: i64, job: Job, offset: i64, begun: bool }
var readers: Reader[>..] = [];
var t_conv: u8[>..] = [];      // the request's conversation id, and its session's uid (-1 none)
var t_sess = -1;

fn sess_id_of(e: Session) -> const u8[:] { sess_ids.items[e.id_at..e.id_at + e.id_len] }
fn sess_bytes(e: Session) -> const u8[:] { sess_data.items[e.data_at..e.data_at + e.data_len] }
fn sess_at(uid: i64) -> i64 {
    for e, i in sessions { if e.uid == uid { return i; } }
    return -1;
}
// the live session of id conv (not evicted), -1 none
fn sess_find(conv: const u8[:]) -> i64 {
    for e, i in sessions { if !e.evicted && sess_id_of(e) == conv { return i; } }
    return -1;
}
fn sess_cancelled(uid: i64) -> bool {
    let i = sess_at(uid);
    return i < 0 || sessions[i].cancelled;
}

// create_or_replace: a new session of id conv, the one before evicted and cancelled
fn sess_create(conv: const u8[:]) -> i64 {
    let old = sess_find(conv);
    if old >= 0 { sessions[old].evicted = true; sessions[old].cancelled = true; }
    let ir = sess_ids.alloc_copy(conv);
    let cap = 64 * 1024;
    let dr = sess_data.alloc_slice(cap);
    let uid = sess_next_uid;
    sess_next_uid++;
    sessions.push(Session { uid: uid, id_at: sess_ids.items.range_index(ir), id_len: conv.len,
                            data_at: sess_data.items.range_index(dr), data_len: 0, data_cap: cap, dropped: 0,
                            started: unix_time() });
    return uid;
}

// append: the bytes kept, the front dropped past the cap, sent on to the readers
fn sess_append(uid: i64, data: const u8[:]) {
    guard data.len > 0 else { return; }
    let i = sess_at(uid);
    guard i >= 0 && !sessions[i].done else { return; }
    var buf: u8[>..] = [];
    buf.append(sess_bytes(sessions[i]));
    if data.len >= STREAM_MAX_BYTES {
        let skip = data.len - STREAM_MAX_BYTES;
        sessions[i].dropped += buf.len + skip;
        buf.clear();
        buf.append(data[skip..]);
    } else {
        let needed = buf.len + data.len;
        if needed > STREAM_MAX_BYTES {
            let to_drop = needed - STREAM_MAX_BYTES;
            var rest: u8[>..] = [];
            rest.append(buf[to_drop..]);
            buf.clear();
            buf.append(rest);
            sessions[i].dropped += to_drop;
        }
        buf.append(data);
    }
    if buf.len > sessions[i].data_cap {
        sess_data.free_slice(sess_data.items[sessions[i].data_at..sessions[i].data_at + sessions[i].data_cap]);
        var cap = sessions[i].data_cap;
        while cap < buf.len { cap *= 2; }
        let dr = sess_data.alloc_slice(cap);
        sessions[i].data_at = sess_data.items.range_index(dr);
        sessions[i].data_cap = cap;
    }
    for b, k in buf { sess_data.items[sessions[i].data_at + k] = b; }
    sessions[i].data_len = buf.len;
    readers_feed(uid);
}

// finalize: no more bytes; its readers' responses ended
fn sess_finalize(uid: i64) {
    let i = sess_at(uid);
    guard i >= 0 && !sessions[i].done else { return; }
    sessions[i].done = true;
    sessions[i].completed = unix_time();
    readers_feed(uid);
}

fn sess_drop(i: i64) {
    let e = sessions[i];
    sess_ids.free_slice(sess_ids.items[e.id_at..e.id_at + e.id_len]);
    sess_data.free_slice(sess_data.items[e.data_at..e.data_at + e.data_cap]);
    sessions.remove_at(i);
}

// the GC: sessions done for 300 s dropped, and those evicted once done and unread
fn sess_gc() {
    let now = unix_time();
    if sess_gc_at == 0 { sess_gc_at = now + STREAM_GC_INTERVAL; }
    guard now >= sess_gc_at else { return; }
    sess_gc_at = now + STREAM_GC_INTERVAL;
    var i = 0;
    while i < sessions.len {
        let e = sessions[i];
        var read = false;
        for r in readers { if r.sess == e.uid { read = true; } }
        if e.done && (e.completed <= now - STREAM_TTL || (e.evicted && !read)) { sess_drop(i); } else { i++; }
    }
}

// Sends data to reader k, its response begun first; false once its client is gone.
fn reader_send(k: i64, data: const u8[:], last: bool) -> bool {
    let to = reply_to;
    let pc = reply_piece;
    let jb = reply_job;
    let bg = begun;
    var hm: u8[>..] = [];
    hm.append(head_msg);
    reply_to = readers[k].reply;
    reply_piece = readers[k].piece;
    reply_job = readers[k].job;
    if readers[k].begun { begun = true; } else { reply_head(200, "text/event-stream", -1); }
    let ok = reply_part(data, last);
    readers[k].begun = true;
    reply_to = to;
    reply_piece = pc;
    reply_job = jb;
    begun = bg;
    head_msg.clear();
    head_msg.append(hm);
    return ok;
}

// The readers of session uid sent what it has past their offset; those of a
// session done ended, those whose client is gone dropped.
fn readers_feed(uid: i64) {
    let i = sess_at(uid);
    var k = 0;
    while k < readers.len {
        guard readers[k].sess == uid else { k++; continue; }
        var ok = http::mail_live(readers[k].reply);
        var end = !ok;
        if ok && i >= 0 {
            let e = sessions[i];
            let total = e.dropped + e.data_len;
            let from = readers[k].offset;
            let chunk = if from >= e.dropped && from < total { sess_bytes(e)[from - e.dropped..] } else { sess_bytes(e)[..0] };
            if chunk.len > 0 || e.done || !readers[k].begun {
                ok = reader_send(k, chunk, e.done);
                readers[k].offset = from + chunk.len;
            }
            end = !ok || e.done;
        }
        if i < 0 && ok { reader_send(k, "", true); }
        if end || i < 0 { readers.remove_at(k); } else { k++; }
    }
}

// a conversation id of a query string, as httplib decodes it
fn url_decode(v: const u8[:]) -> u8[>..] {
    var o: u8[>..] = [];
    var i = 0;
    fn hexv(c: u8) -> i64 {
        return if c >= '0' && c <= '9' { c - '0' } else if c >= 'a' && c <= 'f' { c - 'a' + 10 } else if c >= 'A' && c <= 'F' { c - 'A' + 10 } else { -1 };
    }
    while i < v.len {
        if v[i] == '%' && i + 2 < v.len && hexv(v[i + 1]) >= 0 && hexv(v[i + 2]) >= 0 {
            o.push((hexv(v[i + 1]) * 16 + hexv(v[i + 2])) as! u8);
            i += 3;
        } else {
            o.push(if v[i] == '+' { ' ' } else { v[i] });
            i++;
        }
    }
    return o;
}

// GET /v1/stream?conv_id=<id>&from=N: the bytes from N, then the live ones until the session ends
fn route_stream_get() {
    let conv = url_decode(query_param("conv_id"));
    guard conv.len > 0 else { fail(ErrorKind.InvalidRequest, "Missing conversation id in path"); }
    let i = sess_find(conv);
    // its 404's body is the HTTP server's, as every 404's ("Stream not found or expired" is not seen)
    guard i >= 0 else { fail(ErrorKind.NotFound, "File Not Found"); }
    var from = 0;
    let from_str = query_param("from");
    if from_str.len > 0 {
        let v, ok = stoull(from_str);
        guard ok else { fail(ErrorKind.InvalidRequest, "Invalid 'from' offset"); }
        from = v;
    }
    guard from >= sessions[i].dropped else { fail(ErrorKind.InvalidRequest, "Stream offset lost, please restart"); }
    readers.push(Reader { sess: sessions[i].uid, reply: reply_to, piece: reply_piece, job: reply_job, offset: from, begun: false });
    readers_feed(sessions[i].uid);
}

// std::stoull: leading spaces, a sign, the digits; a negative one wraps (here: the largest)
fn stoull(v: const u8[:]) -> i64, bool {
    var i = 0;
    while i < v.len && (v[i] == ' ' || v[i] == '\t' || v[i] == '\n' || v[i] == '\r') { i++; }
    var neg = false;
    if i < v.len && (v[i] == '-' || v[i] == '+') { neg = v[i] == '-'; i++; }
    guard i < v.len && v[i] >= '0' && v[i] <= '9' else { return 0, false; }
    var n = 0;
    while i < v.len && v[i] >= '0' && v[i] <= '9' {
        let d: i64 = v[i] - '0';
        if n > (I64_MAX - d) / 10 { return 0, false; }
        n = n * 10 + d;
        i++;
    }
    return (if neg && n > 0 { I64_MAX } else { n }), true;
}

// POST /v1/streams/lookup {"conversation_ids": [...]}: the sessions of the ids
// given (an id's own and those "<id>::<model>")
fn route_streams_lookup() {
    jdoc::reset();
    let e = jdoc::parse_error_of(net::body);
    if e.len > 0 {
        var o: u8[>..] = [];
        o.append("{\"error\":{\"message\":");
        jdoc::put_str(o, str("invalid body: ", e));
        o.append(",\"type\":\"invalid_request_error\"}}");
        respond_with(400, "application/json; charset=utf-8", o);
        return;
    }
    let body = jdoc::parse(net::body);
    var o: u8[>..] = [];
    o.push('[');
    let ids = jdoc::get(body, "conversation_ids");
    if jdoc::is_obj(body) && jdoc::is_arr(ids) {
        for j in jdoc::len(ids) {
            let v = jdoc::at(ids, j);
            guard jdoc::is_str(v) && jdoc::str_of(v).len > 0 else { continue; }
            let rid = jdoc::str_of(v);
            for se in sessions {
                guard !se.evicted else { continue; }
                let sid = sess_id_of(se);
                guard sid == rid || (sid.len >= rid.len + 2 && sid[..rid.len] == rid && sid[rid.len..rid.len + 2] == "::") else { continue; }
                if o.len > 1 { o.push(','); }
                o.push('{');
                ks(o, "conversation_id", sid);
                kb(o, "is_done", se.done);
                ki(o, "total_bytes", se.dropped + se.data_len);
                ki(o, "started_at", se.started);
                ki(o, "completed_at", se.completed);
                o.push('}');
            }
        }
    }
    o.push(']');
    respond_with(200, "application/json; charset=utf-8", o);
}

// DELETE /v1/stream?conv_id=<id>: the session evicted and its generation cancelled; 204 even without one
fn route_stream_delete() {
    let conv = url_decode(query_param("conv_id"));
    guard conv.len > 0 else { fail(ErrorKind.InvalidRequest, "Missing conversation id in path"); }
    let i = sess_find(conv);
    if i >= 0 {
        sessions[i].evicted = true;
        sessions[i].cancelled = true;
    }
    respond_with(204, "application/json", "");
}

// prompt_clear: the slot's tokens forgotten, their cells free.
fn forget(s: i64) {
    keep_first(s, 0);
    slots[s].shares_cells = false;
    drop_checkpoints(s);
    drop_media(s, 0);
    slots[s].n = 0;
    slots[s].n_kv = 0;
}

fn any_busy() -> bool {
    for sl in slots { if sl.busy { return true; } }
    return false;
}

fn any_free() -> bool {
    for sl in slots { if !sl.busy { return true; } }
    return false;
}

// a new request would take the cells a paused one needs to resume, so it waits
fn any_paused() -> bool {
    for sl in slots { if sl.paused { return true; } }
    return false;
}

// a request that runs, able to give back its cells when it ends (can_release_cells)
fn can_release_cells(s: i64) -> bool { slots[s].busy && (!slots[s].paused || slots[s].n_kv > 0) }

// can_resume: a paused request recomputes its tokens when the others leave
// room for them, after a release since it was paused
fn can_resume(s: i64) -> bool {
    if slots[s].n_kv > 0 { return true; }   // the recompute is under way
    // the cells of the requests at work, each one's next token too; a paused one holds all its tokens again
    var n_others = 0;
    for o in slots.len {
        guard o != s && can_release_cells(o) else { continue; }
        n_others += (if slots[o].paused { slots[o].preempt_n } else { slots[o].n_kv }) + 1;
    }
    if n_others == 0 { return true; }
    // a recompute that would fill the cache again pauses a request again, the work wasted
    return slots[s].preempt_epoch != n_slot_release && n_others + slots[s].preempt_n + 1 <= c.n_ctx;
}

// preempt_slot: the unified KV cache is full at the batch's token i. The
// newest request that holds cells and can be recomputed (select_preempt_victim:
// text only, at work) is paused: its tokens of the batch from i on dropped,
// its cells freed, its tokens kept to decode again. False when none can.
fn preempt_slot(i: i64, tokens: i32[>..]&, pos: i64[>..]&, seqs: u64[>..]&, want: i64[>..]&) -> bool {
    let failed = ctz(seqs[i]);
    var victim = -1;
    var n_cached_victim = 0;
    var n_candidates = 0;
    for s in slots.len {
        guard slots[s].busy else { continue; }
        // a paused request only while it recomputes, else it holds no cells; images are not replayed
        guard (if slots[s].paused { slots[s].n_kv > 0 } else { slots[s].generating || slots[s].n_kv > 0 }) else { continue; }
        guard !has_media(s) else { continue; }
        // the tokens before an aLoRA's invocation go without it, a recompute would not
        guard !lora_all_alora(lora_of(s)) else { continue; }
        let bit: u64 = 1 << s;
        var n_undecoded = 0;
        for j in i..seqs.len { if seqs[j] == bit { n_undecoded++; } }
        let n_cached = slots[s].n_kv - n_undecoded;
        guard n_cached > 0 else { continue; }
        n_candidates++;
        if victim < 0 || slots[s].task > slots[victim].task { victim = s; n_cached_victim = n_cached; }
    }
    guard victim >= 0 else { return false; }
    // the request that cannot get a cell is the only one that can be paused: it waits for the others,
    // unless there are none, and then it does not fit on its own
    if n_candidates == 1 && victim == failed {
        var has_others = false;
        for o in slots.len { if o != victim && can_release_cells(o) { has_others = true; } }
        if !has_others { return false; }
    }
    log(str("slot select_preem: id  ", victim, " | task ", slots[victim].task, " | KV cache is full, pausing the request to recompute it later, n_tokens = ",
            n_cached_victim, ", n_slots_busy = ", n_candidates));
    // the victim's entries from i on dropped, the others' output indices moved back
    let vbit: u64 = 1 << victim;
    var n_removed = 0;
    var keep = i;
    for j in i..tokens.len {
        if seqs[j] == vbit {
            n_removed++;
            continue;
        }
        for s in slots.len { if slots[s].out == j { slots[s].out = keep; } }
        tokens[keep] = tokens[j];
        pos[keep] = pos[j];
        seqs[keep] = seqs[j];
        keep++;
    }
    tokens.resize(keep, 0);
    pos.resize(keep, 0);
    seqs.resize(keep, 0);
    slots[victim].out = -1;
    slots[victim].n_draft = 0;      // drafted again once it goes on
    slots[victim].replay = false;
    var w = 0;
    for s in want { if s != victim { want[w] = s; w++; } }
    want.resize(w, 0);
    slots[victim].n_kv -= n_removed;
    metrics.n_kv_preempted++;
    metrics.n_kv_preempted_tokens += slots[victim].n_kv;
    if !slots[victim].paused { slots[victim].preempt_n = slots[victim].n_kv; }
    // its cells freed, its tokens and checkpoints kept
    keep_first(victim, 0);
    slots[victim].n_kv = 0;
    slots[victim].paused = true;
    slots[victim].preempt_epoch = n_slot_release;
    return true;
}

// get_available_slot: of the slots free, the one whose tokens start most
// like the prompt, if more than a tenth of it; else one with no tokens, or
// the one used longest ago.
//
// context checkpoints (common_prompt_checkpoint): what a slot's cache cannot
// get back by forgetting its last positions, the cells of the sliding-window
// layers' cache and the recurrent state (llama_state_seq_get_data with
// LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY), saved while a prompt is evaluated; a
// later prompt that starts as it did evaluates from one of them on.
//

struct Checkpoint {
    slot: i64,
    task: i64,                      // the request that made it
    n_tokens: i64,                  // the prompt's tokens in the cache then
    pos_min: i64,                   // the positions of the slot's sequence then
    pos_max: i64,
    data: Blob,                     // its state
    dft: Blob,                      // the draft context's (data_dft), empty without one or with no window
}
var ckpts: Checkpoint[>..] = [];    // oldest first
var n_ctx_checkpoints = 32;         // a slot's most (--ctx-checkpoints)
var checkpoint_min_step = 8192;      // the fewest tokens between two (-cms)
var n_tasks = 0;
var t_id = -1;          // the request's task id, which start gives its slot
// the request's tasks posted: an error cancels them (server_response_reader::stop),
// a CANCEL task for each, numbered too
var t_n_posted = 0;

// server_queue::get_new_id: every task has the next number, a request's, a
// slot action's, GET /slots', and the NEXT_RESPONSE each step posts.
fn new_id() -> i64 {
    let id = n_tasks;
    n_tasks++;
    return id;
}

// The task of the request whose state is in the globals is now slot s's
// (launch_slot_with_task): its number and parameters, for GET /slots.
fn remember_task(s: i64) {
    slots[s].task = t_id;
    if slots[s].has_task { slot_params.free_slice(slot_params.items[slots[s].params_at..slots[s].params_at + slots[s].params_len]); }
    var p: u8[>..] = [];
    params_json(p, true);
    let run = slot_params.alloc_copy(p);
    slots[s].params_at = slot_params.items.range_index(run);
    slots[s].params_len = run.len;
    slots[s].has_task = true;
}
var user_starts: i64[>..] = [];     // slot * n_ctx + the position of a user message's start, in the slots' prompts

// A model whose cache a slot cannot cut back is checkpointed: one with
// sliding-window layers, or a recurrent state.
// (the sliding-window cache's: not with --swa-full, which can remove part of a sequence, but
// deepseek4's, which cannot)
fn checkpointing() -> bool {
    let swa = c.n_swa_cells > 0 && (!c.swa_full || m.hp.arch == model::Arch.Deepseek4 || m.hp.arch == model::Arch.Deepseek41);
    return n_ctx_checkpoints > 0 && (swa || context::any_recurrent(m));
}

// llama_model_n_swa: deepseek4's window cannot roll back, as if it had none
fn model_n_swa() -> i64 {
    guard m.hp.arch != model::Arch.Deepseek4 && m.hp.arch != model::Arch.Deepseek41 else { return 0; }
    return m.hp.n_swa as i64;
}

// the server's n_swa: 0 with --swa-full, as a model without a sliding window
fn server_n_swa() -> i64 { if c.swa_full { 0 } else { model_n_swa() } }

// A state kept in a ggml CPU buffer, off the data stack, which holds 2 GB
// at most (ADR 0016).
struct Blob { ctx: ggml::Ctx, buf: ggml::Buffer, t: ggml::Tensor, len: i64 }

fn blob_alloc(len: i64) -> Blob {
    // nothing: no tensor of no bytes (an empty draft state)
    guard len > 0 else { return Blob { ctx: ggml::Ctx { p: 0 }, buf: ggml::Buffer { p: 0 }, t: ggml::Tensor { p: 0 }, len: 0 }; }
    let ctx = ggml::init(ggml::tensor_overhead(), true);
    let t = ggml::new_tensor_1d(ctx, ggml::TYPE_I32, (len + 3) / 4);
    let buf = ggml::backend_alloc_ctx_tensors_from_buft(ctx, ggml::backend_get_default_buffer_type(m.backend));
    return Blob { ctx: ctx, buf: buf, t: t, len: len };
}
fn blob_new(data: const u8[:]) -> Blob {
    let b = blob_alloc(data.len);
    if b.len > 0 { ggml::backend_set_bytes(b.t, data, 0); }
    return b;
}
fn blob_copy(b: Blob) -> Blob {
    let r = blob_alloc(b.len);
    if b.len > 0 { ggml::backend_tensor_copy(b.t, r.t); }
    return r;
}
// its bytes appended to out
fn blob_get(b: Blob, out: u8[>..]&) {
    guard b.len > 0 else { return; }
    let at = out.len;
    out.resize(at + b.len, 0);
    ggml::backend_get_bytes(b.t, out[at..], 0);
}
fn blob_free(b: Blob) {
    guard b.len > 0 else { return; }
    ggml::backend_buffer_free(b.buf);
    ggml::free(b.ctx);
}

fn drop_checkpoint(i: i64) {
    blob_free(ckpts[i].data);
    blob_free(ckpts[i].dft);
    for j in i..ckpts.len - 1 { ckpts[j] = ckpts[j + 1]; }
    ckpts.pop();
}

fn drop_checkpoints(s: i64) {
    var i = ckpts.len - 1;
    while i >= 0 {
        if ckpts[i].slot == s { drop_checkpoint(i); }
        i--;
    }
}

fn n_checkpoints(s: i64) -> i64 {
    var n = 0;
    for ck in ckpts { if ck.slot == s { n++; } }
    return n;
}

// The newest checkpoint of slot s, or -1.
fn last_checkpoint(s: i64) -> i64 {
    var i = ckpts.len - 1;
    while i >= 0 && ckpts[i].slot != s { i--; }
    return i;
}

fn is_user_start(s: i64, pos: i64) -> bool {
    for x in user_starts { if x == s * c.n_ctx_seq + pos { return true; } }
    return false;
}

// create_checkpoint: before the batch, whose last n_cur tokens are slot s's, is decoded.
fn create_checkpoint(s: i64, n_cur: i64, pos_min: i64, pos_max: i64) {
    let task = slots[s].task;
    // kept: this request's, those of the last min-step tokens and the oldest; before the last
    // min-step tokens, only the newest of every min-step span
    {
        let n_tokens_new = slots[s].n_kv - n_cur;
        var mine: i64[>..] = [];
        for i in ckpts.len { if ckpts[i].slot == s { mine.push(i); } }
        var next = n_tokens_new;
        var gone: i64[>..] = [];     // from the newest back, so dropping them in this order keeps the rest's places
        var q = mine.len;
        while q > 0 {
            q--;
            let ck = ckpts[mine[q]];
            let keep = ck.task == task || q == 0 || ck.n_tokens + checkpoint_min_step >= n_tokens_new ||
                       ck.n_tokens + checkpoint_min_step <= next;
            if !keep { gone.push(mine[q]); continue; }
            next = ck.n_tokens;
        }
        for i in gone { drop_checkpoint(i); }
    }
    while n_checkpoints(s) >= n_ctx_checkpoints {
        var j = 0;
        while ckpts[j].slot != s { j++; }
        drop_checkpoint(j);
    }
    // one at the same point replaced
    let n_tokens = slots[s].n_kv - n_cur;
    var k = ckpts.len - 1;
    while k >= 0 {
        if ckpts[k].slot == s && ckpts[k].n_tokens == n_tokens { drop_checkpoint(k); }
        k--;
    }
    var data: u8[>..] = [];
    context::state_seq_get_data(c, m, s, data, true);
    var dft: u8[>..] = [];
    draft_state_get(s, dft, true);
    ckpts.push(Checkpoint { slot: s, task: task, n_tokens: n_tokens, pos_min: pos_min, pos_max: pos_max,
                            data: blob_new(data), dft: blob_new(dft) });
}

// Where the user messages of a chat prompt start (common_chat_msg_spans), for slot s.
fn find_user_starts(s: i64, prompt: const i32[:]) {
    var i = user_starts.len - 1;
    while i >= 0 {
        if user_starts[i] / c.n_ctx_seq == s {
            for j in i..user_starts.len - 1 { user_starts[j] = user_starts[j + 1]; }
            user_starts.pop();
        }
        i--;
    }
    slots[s].last_user = -1;
    slots[s].n_system = -1;
    guard t_chat && checkpointing() && chat_render::delim_roles.len > 0 else { return; }
    // common_chat_msg_delimiters::split: at each position the first delimiter
    // whose tokens start there gives the role of the message that starts there
    var toks: i32[>..] = [];
    var ends: i64[>..] = [];
    var start = 0;
    for ch0, k in chat_render::delim_texts {
        guard ch0 == 0 else { continue; }
        vocab::tokenize(chat_render::delim_texts[start..k], false, true, toks);
        ends.push(toks.len);
        start = k + 1;
    }
    for p in prompt.len {
        var from = 0;
        for r, j in chat_render::delim_roles {
            let d = toks[from..ends[j]];
            from = ends[j];
            guard p + d.len <= prompt.len && prompt[p..p + d.len] == d else { continue; }
            if r == chat_render::Role.User {
                user_starts.push(s * c.n_ctx_seq + p);
                slots[s].last_user = p;
                if slots[s].n_system < 0 { slots[s].n_system = p; }
            }
            break;
        }
    }
}

//
// prompt sharing (server_slot_sched::select_donor, start_waiting_slots): a
// request waits for a busy slot whose prompt starts as its own, until that
// slot has processed the start they share, then takes it: its sequence gets
// the same cells. Only with a unified cache whose attention reads each
// sequence's cells as rows, so that the cells can be shared; not across
// images, nor with a sliding window. A memory that cannot forget a
// sequence's last tokens (a recurrent state, in the model or the draft) is
// shared exactly: the donor stops its prompt where the shared tokens end, and
// the waiting slot copies the whole sequence and its checkpoints from there.
//
var can_share_prompt = false;
var share_prompt_exact = false;
let N_DONOR_MIN = 256;              // the fewest tokens a donor must give past those the slot has
var wait_prompts = slice_pool<i32> {};

fn waiting_prompt(s: i64) -> i32[:] { wait_prompts.items[slots[s].wait_at..slots[s].wait_at + slots[s].wait_len] }
// A waiting slot's images: the request's t_media, of owner s, their chunks in its stash.
var wait_media: Media[>..] = [];
var wait_chunks = slice_pool<u8> {};
fn waiting_chunks(s: i64) -> u8[:] { wait_chunks.items[slots[s].wchunks_at..slots[s].wchunks_at + slots[s].wchunks_len] }

// The images of the request's chunks (mtmd's), stashed or brought back.
fn chunks_state(st: stash::Stash&) {
    stash::keep(st, mtmd::chunks);
    stash::keep(st, mtmd::chunk_tokens);
    stash::keep(st, mtmd::chunk_pixels);
}

// Slot s waits for a donor: its request's images kept, with their chunks.
fn wait_keep_media(s: i64) {
    for md in t_media {
        var mine = md;
        mine.slot = s;
        wait_media.push(mine);
    }
    var st = stash::Stash { .. };
    chunks_state(st);
    let run = wait_chunks.alloc_copy(st.bytes);
    slots[s].wchunks_at = wait_chunks.items.range_index(run);
    slots[s].wchunks_len = run.len;
}

// Slot s waits no more: its images forgotten, into t_media and mtmd's chunks first if take.
fn wait_drop_media(s: i64, take: bool) {
    if take {
        t_media.clear();
        for md in wait_media {
            guard md.slot == s else { continue; }
            var r = md;
            r.slot = -1;
            t_media.push(r);
        }
        var st = stash::Stash { loading: true, .. };
        st.bytes.append(waiting_chunks(s));
        chunks_state(st);
    }
    wait_chunks.free_slice(waiting_chunks(s));
    slots[s].wchunks_len = 0;
    var j = 0;
    for i in wait_media.len {
        let md = wait_media[i];
        guard md.slot != s else { continue; }
        wait_media[j] = md;
        j++;
    }
    while wait_media.len > j { wait_media.pop(); }
}
// the prompt of slot o's request
fn task_tokens(o: i64) -> const i32[:] {
    if slots[o].donor >= 0 { return waiting_prompt(o); }
    return slot_tokens[o * c.n_ctx_seq..o * c.n_ctx_seq + slots[o].n_task];
}
// The images of task_tokens(o), of owner o.
fn task_media(o: i64) -> const Media[:] { if slots[o].donor >= 0 { wait_media } else { medias } }

// find_donor: the busy slot with the longest start of prompt in common, past
// the tokens slot s has by N_DONOR_MIN (the furthest along of two); -1 none.
// server_prompt::get_shareable_prefix: the start of prompt slot o's cache
// has in common with it; shared exactly, the part of it a state can be had
// for: all of it when the state is there (its last token, the prompt going
// on), else that of its newest checkpoint that ends before the split
// (get_reuse, with no state of use).
fn shareable_prefix(o: i64, prompt: const i32[:], lp: const Media[:], op: i64) -> i64 {
    let n = media_prefix(slot_cached(o), medias, o, prompt, lp, op);
    let has_new = n < prompt.len;
    guard share_prompt_exact && n > 0 && !(n == slots[o].n_kv && has_new) else { return n; }
    let pos_next = pos_of(o, n);
    let thold = max(0, pos_next - (if has_new { 0 } else { 1 }));
    var i = ckpts.len - 1;
    while i >= 0 {
        let ck = ckpts[i];
        if ck.slot == o && ck.pos_max <= pos_next && (ck.pos_min < thold || ck.pos_min == 0) {
            return min(idx_of(o, min(pos_next, max(ck.pos_min + 1, ck.pos_max))), ck.n_tokens);
        }
        i--;
    }
    return 0;
}

fn find_donor(s: i64, prompt: const i32[:], lora_kept: bool) -> i64, i64 {
    guard slots[s].can_donate && !lora_all_alora(t_lora) else { return -1, 0; }
    let n_have = if lora_kept { shareable_prefix(s, prompt, t_media, -1) } else { 0 };
    var best = -1;
    var n_best = 0;
    var n_done_best = 0;
    for o in slots.len {
        guard o != s && slots[o].busy && slots[o].can_donate && lora_eq(lora_of(o), t_lora) else { continue; }
        // what the slot has now, and what it has once its prompt is processed
        let n_done = shareable_prefix(o, prompt, t_media, -1);
        var n_cur = media_prefix(task_tokens(o), task_media(o), o, prompt, t_media, -1);
        if share_prompt_exact {
            // the request needs a token of its own to evaluate, not in an image
            if n_cur > 0 && n_cur == prompt.len {
                n_cur--;
                if prompt[n_cur] == vocab::TOKEN_NULL { n_cur = 0; }
            }
            // the slot is already past the shared tokens (n_task_done: none before its prompt starts)
            if slots[o].donor < 0 && slots[o].n_kv > n_cur { n_cur = 0; }
        }
        n_cur = max(n_cur, n_done);
        guard n_cur >= n_have + N_DONOR_MIN else { continue; }
        if n_cur > n_best || (n_cur == n_best && n_done > n_done_best) {
            best = o;
            n_best = n_cur;
            n_done_best = n_done;
        }
    }
    return best, n_best;
}

// start_waiting_slots: each waiting slot whose donor has the tokens it waits
// for, or no longer works on that request, copies what the donor has of its
// prompt, if more than its own, and starts.
fn start_waiting_slots() {
    for s in slots.len { slots[s].n_split = -1; }
    for s in slots.len {
        guard slots[s].busy && slots[s].donor >= 0 else { continue; }
        let d = slots[s].donor;
        var prompt: i32[>..] = [];
        prompt.append(waiting_prompt(s));
        let same_task = slots[d].busy && slots[d].task == slots[s].donor_task;
        let n_donor = if same_task && lora_eq(lora_of(d), lora_of(s)) { shareable_prefix(d, prompt, wait_media, s) } else { 0 };
        // the donor processing its prompt past the tokens waited for: nothing more to wait for
        let past_split = slots[d].donor < 0 && !slots[d].generating && slots[d].n_kv > slots[s].n_donor;
        if same_task && !slots[d].generating && n_donor < slots[s].n_donor && !past_split {
            // the nearest split first, the donor goes on to the next one after the copy
            if share_prompt_exact && (slots[d].n_split == -1 || slots[d].n_split > slots[s].n_donor) { slots[d].n_split = slots[s].n_donor; }
            continue;
        }
        let n_have = shareable_prefix(s, prompt, wait_media, s);
        if n_donor > n_have {
            log(str("slot start_waitin: id  ", s, " | task ", slots[s].task, " | copying the first ", n_donor, " tokens of the prompt from slot ",
                    d, " (n_have = ", n_have, ", n_wait = ", slots[s].n_donor, ")"));
            // copy_prefix_to: the donor's tokens and cells, no data copied; exactly, all of
            // them and its checkpoints, from which the slot's prompt goes on
            forget(s);
            let n_all = slots[d].n_kv;
            let n_copy = if share_prompt_exact { n_all } else { n_donor };
            for k in n_copy { slot_tokens[s * c.n_ctx_seq + k] = slot_tokens[d * c.n_ctx_seq + k]; }
            // its images, decoded all of them
            let n_md = medias.len;
            for k in n_md {
                var md = medias[k];
                guard md.slot == d && md.at < n_copy else { continue; }
                md.slot = s;
                medias.push(md);
            }
            if share_prompt_exact || n_donor == n_all { seq_cp(d, s, -1, -1); } else { seq_cp(d, s, 0, n_donor); }
            slots[s].shares_cells = true;
            slots[d].shares_cells = true;
            if share_prompt_exact {
                for i in ckpts.len {
                    guard ckpts[i].slot == d else { continue; }
                    var ck = ckpts[i];
                    ck.slot = s;
                    ck.data = blob_copy(ck.data);
                    ck.dft = blob_copy(ck.dft);
                    ckpts.push(ck);
                }
            }
            slots[s].n = n_copy;
            slots[s].n_kv = n_copy;
        } else {
            log(str("slot start_waitin: id  ", s, " | task ", slots[s].task, " | nothing to copy from slot ", d, " (n_donor = ", n_donor,
                    ", n_have = ", n_have, ", n_wait = ", slots[s].n_donor, ")"));
        }
        wait_prompts.free_slice(waiting_prompt(s));
        wait_drop_media(s, true);
        slots[s].donor = -1;
        load(s);
        begin_prompt(s, prompt, true);
    }
}

// And whether the slot's prompt goes to the prompt cache, and a better one
// comes from it (server_slot_plan's update_cache): when the request keeps
// less than half of it, when the slot was the least recently used, or when
// the cache holds a better start.
var pick_update_cache = false;

// json_value(data, "id_slot", -1): -1 unless it is a number
fn requested_slot(data: i64) -> i64 {
    let v = jdoc::get(data, "id_slot");
    return if v >= 0 && jdoc::is_num(v) { int_val(v) } else { -1 };
}

// The slot a request's id_slot names, wrapped around (C's %), -1 none
fn slot_by_id(id: i64) -> i64 {
    guard id != -1 && slots.len > 0 else { return -1; }
    let k = id % slots.len;
    return if k >= 0 { k } else { -1 };
}

fn pick_slot(prompt: const i32[:]) -> i64 {
    // a specific slot asked for: it, through the cache's checks below (serve defers a request for a busy one)
    var ret = slot_by_id(t_id_slot);
    var sim_best: f32 = 0.0;
    let sim_min = arg::params.slot_prompt_similarity;     // -sps, 0: not by similarity
    pick_update_cache = false;
    for sl, s in slots {
        guard sim_min != 0.0 else { break; }
        guard t_id_slot == -1 || s == t_id_slot else { continue; }
        guard !sl.busy && sl.n > 0 else { continue; }
        // the task would clear it: its state is of another LoRA config
        guard !lora_should_clear(prompt_lora_of(s), t_lora) else { continue; }
        let lcp = common_prefix(s, prompt);
        let sim = lcp as f32 / prompt.len;
        if sim > sim_best && sim > sim_min { sim_best = sim; ret = s; }
    }
    if ret >= 0 {
        if sim_min != 0.0 {
            let f_keep: f32 = if slots[ret].n > 0 { (sim_best * prompt.len) / slots[ret].n } else { 0.0 };
            if f_keep < 0.5 { pick_update_cache = true; }
        }
    } else {
        for sl, s in slots {
            guard !sl.busy else { continue; }
            if ret < 0 || (sl.n == 0 && slots[ret].n > 0) ||
               ((sl.n == 0) == (slots[ret].n == 0) && sl.used_at < slots[ret].used_at) { ret = s; }
        }
        pick_update_cache = true;
    }
    if cache_on { pick_update_cache = pick_update_cache || has_better(ret, prompt); }
    return ret;
}

// launch_slot_with_task: the request, its prompt's tokens, takes a slot,
// which the steps to come run: what the slot's cache lacks of the prompt,
// then a token at a time until a stop. Its state stays in the globals.
// handle_completions_impl's has_cap_chat: a TTS model without a chat template only speaks
fn no_chat_check() {
    if !tts_chat { fail(ErrorKind.NotSupported, "this server does not support chat/completions"); }
}

fn start(prompt: const i32[:]) {
    no_chat_check();
    generated.clear();
    gen_itok.clear();
    gen_tokens.clear();
    gen_probs.clear();
    gen_top.clear();
    gen_prob_text.clear();
    fed.clear();
    n_sent = 0;
    stop_type = Stop.None;
    stopping_word.clear();
    has_new_line = false;
    has_new_line_now = false;
    last_nl_pos = 0;
    truncated = false;
    n_gen = 0;
    n_prompt = prompt.len;
    reset_chat_state();
    if t_cmpl_id.len == 0 { t_cmpl_id.append("chatcmpl-"); t_cmpl_id.append(random_string()); }
    if t_res_type == ResponseKind.OaiResp {
        resp_id.clear();
        resp_id.append(str("resp_", random_string()));
        resp_rs_id.clear();
        resp_rs_id.append(str("rs_", random_string()));
        resp_msg_id.clear();
        resp_msg_id.append(str("msg_", random_string()));
    }

    task_lora();
    if t_kind == TaskKind.Completion || t_kind == TaskKind.Infill { t_conv.append(net::header("X-Conversation-Id")); }
    let s = pick_slot(prompt);
    if pick_update_cache && cache_on { update_prompt_cache(s, prompt); }
    // find_donor keeps the slot's tokens if its config was the task's already
    let lora_kept = lora_eq(lora_of(s), t_lora);
    // launch_slot_with_task: a state of another LoRA config cleared, the task's taken
    if lora_should_clear(prompt_lora_of(s), t_lora) { forget(s); }
    for v, k in t_lora { slot_lora[s * n_lora() + k] = v; }
    // an aLoRA, one only, from the last start of its invocation tokens in the prompt; off without one
    slots[s].alora_start = -1;
    if lora_all_alora(lora_of(s)) {
        var en: i64[>..] = [];
        lora_enabled(lora_of(s), en);
        if en.len != 1 { fail(ErrorKind.InvalidRequest, "Cannot run multiple aLoRAs in a single request"); }
        let inv = lora::alora_tokens[lora::alora_at[en[0]]..lora::alora_at[en[0]] + lora::alora_n[en[0]]];
        var start = prompt.len;
        var match_idx = inv.len - 1;
        var i = prompt.len - 1;
        while i >= 0 {
            if prompt[i] == inv[match_idx] {
                if match_idx == 0 { start = i; break; }
                match_idx--;
            } else {
                match_idx = inv.len - 1;
            }
            i--;
        }
        if start == prompt.len { slot_lora[s * n_lora() + en[0]] = 0.0; } else { slots[s].alora_start = start; }
    }
    for v, k in lora_of(s) { slot_prompt_lora[s * n_lora() + k] = v; }
    // launch_slot_with_task: the prompt's tokens checked, then the sampler
    for t in prompt {
        guard t_media.len == 0 || t != vocab::TOKEN_NULL else { continue; }
        if t < 0 || t >= vocab::n_tokens() { fail(ErrorKind.InvalidRequest, "Prompt contains invalid tokens"); }
    }
    // the sampler (common_sampler_init) and the grammar
    sampler::init(ch, t_sp);
    ch.has_grammar = false;
    if t_grammar.len > 0 {
        // ignore_eos bans the end-of-generation tokens as llama.cpp's logit biases do
        var banned = false;
        for lb in t_logit_bias { if lb.bias == -F_INF && vocab::is_eog(lb.token) { banned = true; } }
        if banned { fail(ErrorKind.InvalidRequest, "Failed to initialize samplers: EOG tokens cannot be banned when a grammar is set"); }
    }
    if t_grammar.len > 0 {
        if !sampler::set_grammar(ch, t_grammar, "root") {
            fail(ErrorKind.InvalidRequest, str("Failed to initialize samplers: failed to parse grammar: ", grammar::err));
        }
        if t_grammar_lazy {
            grammar::make_lazy();
            for ty, i in t_trig_types {
                if ty == chat_render::Trigger.Token && t_trig_tokens[i] >= 0 { grammar::add_trigger_token(t_trig_tokens[i]); }
                else if ty == chat_render::Trigger.Word { grammar::add_trigger_word(nth(t_trig_values, i)); }
                else {
                    // a pattern; a full one anchored at both ends (common_sampler_init)
                    let pat = nth(t_trig_values, i);
                    var p: u8[>..] = [];
                    if ty == chat_render::Trigger.PatternFull {
                        if pat.len == 0 { p.append("^$"); }
                        else { p.append(str(if pat[0] != '^' { "^" } else { "" }, pat, if pat[pat.len - 1] != '$' { "$" } else { "" })); }
                    } else {
                        p.append(pat);
                    }
                    let rx_err = trigger_regex::error_of(p);
                    if rx_err.len > 0 { fail(ErrorKind.InvalidRequest, str("Failed to initialize samplers: ", rx_err)); }
                    grammar::add_trigger_pattern(p);
                }
            }
        } else if needs_prefill(t_grammar_type) && t_gen_prompt.len > 0 {
            // the generation prompt is in the prompt already: the grammar goes past it
            // a piece the grammar refuses fails the request (common_sampler_init's catch)
            grammar::soft_fail = true;
            grammar::refused = false;
            for id in prefill_tokens() { grammar::accept_impl(id); }
            grammar::soft_fail = false;
            if grammar::refused {
                write_stderr(str("common_sampler_init: error initializing grammar sampler for grammar:\n", t_grammar, "\n"));
                fail(ErrorKind.InvalidRequest, "Failed to initialize samplers: std::exception");
            }
        }
    }
    // the reasoning budget, with its tags, when there is a budget, a lazy
    // grammar (which waits out a reasoning block) or reasoning_control
    ch.grammar_lazy = t_grammar_lazy;
    if t_rb_start.len > 0 && t_rb_end_lens.len > 0 && (t_grammar_lazy || t_rb_tokens >= 0 || t_rb_control) {
        if !sampler::budget_init(ch, t_rb_start, t_rb_ends, t_rb_end_lens, t_rb_forced, t_rb_tokens, prefill_tokens()) {
            fail(ErrorKind.InvalidRequest, "Failed to initialize samplers: the reasoning budget's tags or message are too long");
        }
    }

    // after the launch, before the prompt is processed (and refused if it exceeds the context)
    cache_idle_slots(s);
    slots[s].kind = t_kind;
    remember_task(s);
    log(str("slot launch_slot_: id ", if s < 10 { " " } else { "" }, s, " | task ", t_id, " | processing task, is_child = 0"));
    // an embedding keeps no cache (is_stateless), and is read from the prompt's one ubatch
    // (can_split), but with last pooling, which reads the last token's
    let stateless = t_kind == TaskKind.Embedding || t_kind == TaskKind.Rerank;
    if stateless { t_cache_prompt = false; }
    // a causal reranker reads its last token too
    if stateless && c.pooling != context::Pooling.Last && c.pooling != context::Pooling.Rank {
        if prompt.len > c.n_ubatch {
            slots[s].used_at = clock_ns();
            n_tasks++;      // update_slots' NEXT_RESPONSE, before it refuses the prompt
            fail(ErrorKind.InvalidRequest, str("input (", prompt.len, " tokens) is too large to process. increase the physical batch size (current batch size: ", c.n_ubatch, ")"));
        }
        if prompt.len > n_ctx_slot() {
            slots[s].used_at = clock_ns();
            n_tasks++;
            exceed_n_prompt = prompt.len;
            exceed_n_ctx = n_ctx_slot();
            fail(ErrorKind.ExceedContext, str("input (", prompt.len, " tokens) is larger than the max context size (", n_ctx_slot(), " tokens). skipping"));
        }
    }
    // an empty prompt: the slot answers with nothing and is released, its cache as it was
    if prompt.len == 0 {
        log(str("slot update_slots: id  ", s, " | task ", slots[s].task, " | empty prompt - releasing slot"));
        slots[s].reply = reply_to;
        slots[s].busy = true;
        n_tasks++;      // update_slots' NEXT_RESPONSE
        loaded = s;
        stats = Stats { cache_n: 0, prompt_n: 0, prompt_ms: 0.0, predicted_n: 0, predicted_ms: 0.0, .. };
        prompt_text.clear();
        t_prompt_start = now_us();
        t_gen_start = t_prompt_start;
        t_last = t_prompt_start;
        finish_stats();
        send_final();
        finish(s);
        return;
    }
    // a model without memory (an encoder, a diffusion model) gives no logits to sample from
    if (t_kind == TaskKind.Completion || t_kind == TaskKind.Infill) && model::no_memory(m) {
        slots[s].used_at = clock_ns();
        n_tasks++;
        fail(ErrorKind.Server, "the current context does not support logits computation. skipping");
    }
    if prompt.len >= n_ctx_slot() {
        slots[s].used_at = clock_ns();      // the slot took the request, and released it
        n_tasks++;
        exceed_n_prompt = prompt.len;
        exceed_n_ctx = n_ctx_slot();
        fail(ErrorKind.ExceedContext, str("request (", prompt.len, " tokens) exceeds the available context size (", n_ctx_slot(), " tokens), try increasing it"));
    }
    slots[s].n_task = prompt.len;
    slots[s].can_donate = can_share_prompt && t_cache_prompt && !stateless;
    // only completions give or take the start of a prompt (can_share_task)
    var donor = -1;
    var n_donor = 0;
    if !stateless {
        let d, nd = find_donor(s, prompt, lora_kept);
        donor = d;
        n_donor = nd;
    }
    if donor >= 0 {
        let run = wait_prompts.alloc_copy(prompt);
        slots[s].wait_at = wait_prompts.items.range_index(run);
        slots[s].wait_len = run.len;
        wait_keep_media(s);
        slots[s].donor = donor;
        slots[s].donor_task = slots[donor].task;
        slots[s].n_donor = n_donor;
        slots[s].generating = false;
        slots[s].reply = reply_to;
        slots[s].busy = true;
        loaded = s;
        log(str("slot process_sing: id  ", s, " | task ", slots[s].task, " | waiting for slot ", donor, " to process the first ", n_donor, " tokens of the prompt"));
        return;
    }
    begin_prompt(s, prompt, true);
}

// --cache-reuse: past the common prefix, each chunk of the slot's cached tokens of at
// least n_cache_reuse that the prompt has next moved there (its cells shifted), the
// new n_past; not with images, nor for cells another slot shares
fn reuse_chunks(s: i64, prompt: const i32[:], n_past0: i64) -> i64 {
    var n_past = n_past0;
    // has_mtmd: a server with an mmproj
    let can_reuse = context::can_shift(c, m) && !mm && !slots[s].shares_cells;
    if !can_reuse && t_n_cache_reuse > 0 {
        log(str("slot update_slots: id  ", s, " | task ", slots[s].task, " | cache reuse is not supported",
                if slots[s].shares_cells { " for a prompt shared with another slot" } else { "" }, " - ignoring n_cache_reuse = ", t_n_cache_reuse));
    }
    guard can_reuse && t_n_cache_reuse > 0 else { return n_past; }
    let at = s * c.n_ctx_seq;
    let n_cached = slots[s].n;
    var head_c = n_past;
    var head_p = n_past;
    while head_c < n_cached && head_p < prompt.len {
        var n_match = 0;
        while head_c + n_match < n_cached && head_p + n_match < prompt.len && slot_tokens[at + head_c + n_match] == prompt[head_p + n_match] { n_match++; }
        if n_match >= t_n_cache_reuse {
            let kv_shift = head_p - head_c;
            seq_rm(s, head_p, head_c);
            seq_add(s, head_c, head_c + n_match, kv_shift);
            for i in n_match { slot_tokens[at + head_p + i] = slot_tokens[at + head_c + i]; }
            n_past += n_match;
            head_c += n_match;
            head_p += n_match;
        } else {
            head_c += 1;
        }
    }
    return n_past;
}

// The prompt of slot s's request against what its cache holds (update_slots'
// start of a prompt): the common prefix kept, from a checkpoint if need be,
// the rest to process in the steps to come; with_media: its images encoded.
fn begin_prompt(s: i64, prompt: const i32[:], with_media: bool) {
    // the cache: the common prefix kept, at least one token to evaluate
    var n_past = 0;
    // an encoder-decoder model's cache is never reused: its cross attention reads the last encode
    let reuse = t_cache_prompt && !model::has_encoder(m);
    if reuse { n_past = common_prefix(s, prompt); }
    // an aLoRA's: the cache kept up to the start of its invocation
    if reuse && slots[s].alora_start > 0 { n_past = min(n_past, slots[s].alora_start - 1); }
    if reuse { n_past = reuse_chunks(s, prompt, n_past); }
    // server_prompt::get_reuse: the cache is of use when it starts before the window of the
    // first token to evaluate (a SWA model), or before that token (others); else the newest
    // checkpoint that does, from which the prompt is evaluated
    let n_prefix = n_past;
    var pos_next = pos_of(s, n_past);
    if n_past > 0 {
        // n_swa_reuse: 0 with a recurrent state, which holds one position only
        let n_swa = if m.hp.swa_type != model::Swa.None && !context::any_recurrent(m) { server_n_swa() } else { 0 };
        let pos_eval = pos_next - (if n_past < prompt.len { 0 } else { 1 });
        let thold = max(0, if n_swa > 0 { pos_eval - n_swa + 2 } else { pos_eval });
        if context::memory_seq_pos_min(c, m, s) >= thold {
            var i = ckpts.len - 1;
            while i >= 0 {
                let ck = ckpts[i];
                if ck.slot == s && ck.pos_max <= pos_next && (ck.pos_min < thold || ck.pos_min == 0) { break; }
                i--;
            }
            if i < 0 {
                n_past = 0;
                pos_next = 0;
            } else {
                let ck = ckpts[i];
                pos_next = min(pos_next, max(ck.pos_min + 1, ck.pos_max));
                n_past = min(idx_of(s, pos_next), ck.n_tokens);
                var st: u8[>..] = [];
                blob_get(ck.data, st);
                if context::state_seq_set_data(c, m, s, st, true) == 0 { abort("failed to restore context checkpoint"); }
                // and the draft context's (load_dft)
                if has_draft && ck.dft.len > 0 {
                    var dst: u8[>..] = [];
                    blob_get(ck.dft, dst);
                    if draft_state_set(s, dst, true) != dst.len { abort("failed to restore context checkpoint"); }
                }
            }
        }
    }
    // those past the prompt's start in common, or past where it is evaluated from, go
    var i = ckpts.len - 1;
    while i >= 0 {
        if ckpts[i].slot == s && (ckpts[i].pos_max > pos_next || ckpts[i].n_tokens > n_prefix) { drop_checkpoint(i); }
        i--;
    }
    if n_past == prompt.len && n_past > 0 { n_past--; }
    // not inside an image: from its start
    var n_keep = media_floor(n_past);
    while true {
        n_past = keep_first(s, n_keep);
        n_keep = media_floor(n_past);
        if n_keep == n_past { break; }
    }
    drop_media(s, n_past);
    if n_past == 0 { slots[s].shares_cells = false; }
    for t, i in prompt { slot_tokens[s * c.n_ctx_seq + i] = t; }
    slots[s].n = prompt.len;
    slots[s].n_kv = n_past;
    slots[s].generating = false;
    slots[s].reply = reply_to;
    slots[s].busy = true;
    find_user_starts(s, prompt);
    loaded = s;
    stats = Stats { cache_n: n_past, prompt_n: prompt.len - n_past, prompt_ms: 0.0, predicted_n: 0, predicted_ms: 0.0, .. };
    metrics.n_prompt_cached += n_past;
    prompt_text.clear();
    var text_tokens: i32[>..] = [];
    for t in prompt { if t != vocab::TOKEN_NULL { text_tokens.push(t); } }
    prompt_text.append(detokenize(text_tokens, true));
    t_prompt_start = now_us();
    // the images the cache lacks, encoded (process_mtmd_chunk encodes them
    // as the slot reaches them), to be decoded in the steps to come
    for md in t_media {
        guard with_media && md.at >= n_past else { continue; }
        // an embeddings task's, encoded as its request came
        if md.embd_len > 0 {
            var mine = md;
            mine.slot = s;
            medias.push(mine);
            continue;
        }
        let k = mtmd::chunks[md.chunk];
        var embd: f32[>..] = [];
        encode_media(md.audio, k.nx, k.ny, chunk_data(k), embd, k.viewsep);
        let run = media_embd.alloc_copy(embd);
        medias.push(Media { slot: s, at: md.at, n: md.n, id: md.id, chunk: -1, embd_at: media_embd.items.range_index(run), embd_len: run.len,
                            n_pos: md.n_pos, nx: md.nx, ny: md.ny, image: md.image, audio: md.audio, viewsep: md.viewsep });
    }
}

// update_slots: one batch for the slots at work, decoded: the token each
// generating one sampled last, then the prompts' next tokens, up to n_batch
// in all; and a token sampled for each slot whose logits the batch gives. A
// slot whose client has gone stops first.
fn step() {
    n_tasks++;      // update_slots' NEXT_RESPONSE, posted while a slot is at work
    for s in slots.len {
        // its client gone, or with a session, the session cancelled: its stream ended
        let gone = if slots[s].sess >= 0 { sess_cancelled(slots[s].sess) } else { !http::mail_live(slots[s].reply) };
        if slots[s].busy && gone {
            n_tasks++;      // the reader's CANCEL
            if slots[s].sess >= 0 {
                load(s);
                if streaming { reply_part("", true); }
                sess_finalize(slots[s].sess);
                slots[s].sess = -1;
            }
            slots[s].n = slots[s].n_kv;
            drop_media(s, slots[s].n);
            release(s);
        }
    }
    start_waiting_slots();
    // a paused request whose tokens are decoded again goes on where it was (pre_decode)
    for s in slots.len {
        guard slots[s].paused && slots[s].n_kv == slots[s].preempt_n else { continue; }
        log(str("slot   operator(): id  ", s, " | task ", slots[s].task, " | recomputed ", slots[s].n_kv, " tokens, resuming the request"));
        slots[s].paused = false;
        if slots[s].generating { begin_drafts(s); }
    }
    // context shift (pre_decode): a slot whose next token does not fit keeps
    // its n_keep first tokens and drops n_discard, half the rest by default, after them
    for s in slots.len {
        guard ctx_shift && slots[s].busy && slots[s].generating && !slots[s].paused && slots[s].n_kv + 1 >= n_ctx_slot() else { continue; }
        load(s);
        var n_keep = if t_n_keep < 0 { n_prompt } else { t_n_keep };
        if vocab::add_bos { n_keep += 1; }
        n_keep = min(n_ctx_slot() - 4, n_keep);
        let n_left = slots[s].n_kv - n_keep;
        let n_discard = clamp(if t_n_discard != 0 { t_n_discard } else { n_left / 2 }, 0, max(0, n_left - 1));
        write_stderr(str("slot context shift, id ", s, ", n_keep = ", n_keep, ", n_left = ", n_left, ", n_discard = ", n_discard, "\n"));
        seq_rm(s, n_keep, n_keep + n_discard);
        seq_add(s, n_keep + n_discard, slots[s].n_kv, -n_discard);
        // the tokens after those dropped moved back, the one to decode next with them
        let at = s * c.n_ctx_seq;
        for i in n_keep + n_discard..slots[s].n { slot_tokens[at + i - n_discard] = slot_tokens[at + i]; }
        slots[s].n -= n_discard;
        slots[s].n_kv -= n_discard;
        truncated = true;
    }
    make_drafts();
    var tokens: i32[>..] = [];
    var pos: i64[>..] = [];
    var seqs: u64[>..] = [];
    var want: i64[>..] = [];        // the slots to sample for, in the batch's order
    // the batch's task (slot_batched): a slot of another waits for a later step
    var has_kind = false;
    var batch_kind = TaskKind.Completion;
    var batch_slot = -1;            // and its LoRA config: the same in the whole batch (can_batch_with)
    var alora_scale: f32 = -1.0;    // an aLoRA turned off for the tokens before its invocation, to turn on after
    var alora_id = 0;
    fn batches_with(s: i64) -> bool { !has_kind || (slots[s].kind == batch_kind && lora_eq(lora_of(s), lora_of(batch_slot))) }
    // the slots whose tokens in the batch are their prompt's (is_prompt), for the metrics
    var in_prompt: bool[>..] = [];
    in_prompt.resize(slots.len, false);
    fn take_kind(s: i64) {
        if !has_kind { batch_kind = slots[s].kind; batch_slot = s; has_kind = true; }
    }
    for s in slots.len {
        guard slots[s].busy && slots[s].generating && !slots[s].paused && batches_with(s) else { continue; }
        take_kind(s);
        let bit: u64 = 1 << s;
        slots[s].out = tokens.len;
        want.push(s);
        for _ in 1 + slots[s].n_draft {
            tokens.push(slot_tokens[s * c.n_ctx_seq + slots[s].n_kv]);
            pos.push(pos_of(s, slots[s].n_kv));
            seqs.push(bit);
            slots[s].n_kv++;
        }
    }
    for s in slots.len {
        guard batches_with(s) else { continue; }
        if slots[s].busy && slots[s].paused {
            // the tokens it had, decoded again; not prompt tokens: no output, no checkpoint
            if can_resume(s) {
                let bit: u64 = 1 << s;
                while slots[s].n_kv < slots[s].preempt_n && tokens.len < n_batch {
                    tokens.push(slot_tokens[s * c.n_ctx_seq + slots[s].n_kv]);
                    pos.push(pos_of(s, slots[s].n_kv));
                    seqs.push(bit);
                    slots[s].n_kv++;
                }
            }
        } else if slots[s].busy && !slots[s].generating && slots[s].donor < 0 {
            let bit: u64 = 1 << s;
            in_prompt[s] = true;
            // an aLoRA's tokens before its invocation: processed without it, in a batch that ends there
            if lora_all_alora(lora_of(s)) && slots[s].alora_start - 1 > slots[s].n_kv {
                var en: i64[>..] = [];
                lora_enabled(lora_of(s), en);
                alora_scale = slot_lora[s * n_lora() + en[0]];
                slot_lora[s * n_lora() + en[0]] = 0.0;
                alora_id = en[0];
            }
            // only a completion's (not an infill's, an embedding's or a rerank's)
            var do_checkpoint = checkpointing() && slots[s].kind == TaskKind.Completion;
            // the images where the slot is, each decoded on its own first (process_mtmd_chunk)
            var has_mtmd = false;
            while slots[s].n_kv < slots[s].n && slot_tokens[s * c.n_ctx_seq + slots[s].n_kv] == vocab::TOKEN_NULL &&
                  slots[s].n_kv != slots[s].n_split {
                let j = media_at(medias, s, slots[s].n_kv);
                let md = medias[j];
                // add_mtmd_chunk's positions: under M-RoPE, the image's planes
                var mpos: i64[>..] = [];
                var planes: i64[>..] = [];
                mtmd::chunk_positions(clip, chunk_of(md), pos_of(s, md.at), mpos, planes);
                var mseqs: u64[>..] = [];
                for _ in md.n { mseqs.push(bit); }
                if !context::fits(c, m, mpos, mseqs) {
                    load(s);
                    send_error(ErrorKind.Server, "failed to process mtmd chunk");
                    finish(s);
                    break;
                }
                var media_logits: f32[>..] = [];   // none: a media chunk asks for no logits
                t_decode_start = now_us();
                if model::has_encoder(m) {
                    // encoder-decoder (mtmd_helper_decode_image_chunk): the embeddings go to the cross
                    // attention; the slot's positions still count the chunk's, as llama-server's pos_next does
                    if !context::encode_embd(c, m, embd_of(md), md.n) {
                        load(s);
                        send_error(ErrorKind.Server, "failed to process mtmd chunk");
                        finish(s);
                        break;
                    }
                } else {
                    context::decode_embd(c, m, embd_of(md), mpos, s, media_logits, c.n_ubatch, md.audio || !mtmd::use_non_causal(clip), planes, false);
                    draft_decode_media(s, embd_of(md), mpos);
                }
                media_embd.free_slice(embd_of(md));
                medias[j].embd_len = 0;
                slots[s].n_kv += md.n;
                metrics_queue_prompt(md.n);
                has_mtmd = true;
            }
            guard slots[s].busy else { continue; }
            let n_start = slots[s].n_kv;
            let n_prompt_s = slots[s].n;
            while slots[s].n_kv < n_prompt_s && tokens.len < n_batch {
                // the end of a text chunk: the image after it, in the next step
                guard slot_tokens[s * c.n_ctx_seq + slots[s].n_kv] != vocab::TOKEN_NULL else { break; }
                // a waiting slot copies the state from here in the next step
                if slots[s].n_kv == slots[s].n_split { break; }
                // the tokens before an aLoRA's invocation end the batch
                if alora_scale > 0.0 && slots[s].n_kv == slots[s].alora_start - 1 { break; }
                tokens.push(slot_tokens[s * c.n_ctx_seq + slots[s].n_kv]);
                pos.push(pos_of(s, slots[s].n_kv));
                seqs.push(bit);
                slots[s].n_kv++;
                guard do_checkpoint else { continue; }
                let n_kv = slots[s].n_kv;
                // a batch ends at the last user message, or at one a step past the last checkpoint
                if is_user_start(s, n_kv) {
                    let li = last_checkpoint(s);
                    if n_kv == slots[s].last_user || li < 0 || n_kv > ckpts[li].n_tokens + checkpoint_min_step { break; }
                }
                // and 4 + n_ubatch and 4 tokens before the prompt's end, for a checkpoint there
                if n_prompt_s == n_kv + min(n_batch, 4 + c.n_ubatch) || n_prompt_s == n_kv + min(n_batch, 4) { break; }
            }
            let n_cur = slots[s].n_kv - n_start;
            let near_end = n_prompt_s < slots[s].n_kv + c.n_ubatch;
            if slots[s].n_kv == n_prompt_s && slots[s].n_kv > n_start {
                slots[s].out = tokens.len - 1;
                want.push(s);
            } else if !is_user_start(s, n_start) && !near_end {
                do_checkpoint = false;
            }
            // a step that decoded an image cuts its batch as the others, but keeps no checkpoint
            do_checkpoint = do_checkpoint && !has_mtmd;
            if do_checkpoint {
                let pos_min = context::memory_seq_pos_min(c, m, s);
                let li = last_checkpoint(s);
                if pos_min >= 0 && (li < 0 || n_start == slots[s].last_user || near_end ||
                                    n_start > ckpts[li].n_tokens + checkpoint_min_step) {
                    create_checkpoint(s, n_cur, pos_min, context::memory_seq_pos_max(c, m, s));
                }
            }
        }
        if slots[s].busy && slots[s].donor < 0 { take_kind(s); }
        if tokens.len >= n_batch { break; }
    }
    // an embedding task's batch outputs every token's hidden state (llama_set_embeddings)
    let embd_batch = has_kind && (batch_kind == TaskKind.Embedding || batch_kind == TaskKind.Rerank);
    context::set_embeddings(c, m, embd_batch);
    // the batch's LoRA config, set once (common_set_adapter_lora), and an aLoRA turned off for it back on
    if has_kind {
        apply_lora(lora_of(batch_slot));
        if alora_scale > 0.0 { slot_lora[batch_slot * n_lora() + alora_id] = alora_scale; }
    }

    let n_vocab = vocab::n_tokens();
    var logits: f32[>..] = [];
    var outs: i32[>..] = [];
    var whose: i64[>..] = [];
    var nb = n_batch;
    var i = 0;
    while i < tokens.len {
        let n = min(nb, tokens.len - i);
        if !context::fits(c, m, pos[i..i + n], seqs[i..i + n]) {
            // llama_decode's 1: no room. With one token, a unified cache: a slot not at work gives up its
            // cells, else a request is paused; then the error. A slot not at work gives up its cells; else a smaller part is tried
            if nb == 1 && kv_preempt && unified_kv && (purge_idle_slot() || preempt_slot(i, tokens, pos, seqs, want)) { continue; }
            if nb == 1 { fail_all("Context size has been exceeded."); return; }
            if !purge_idle_slot() { nb /= 2; }
            continue;
        }
        outs.clear();
        whose.clear();
        for s in want {
            for j in slots[s].out..slots[s].out + 1 + slots[s].n_draft {
                if j >= i && j < i + n { outs.push((j - i) as! i32); }
            }
            if slots[s].out >= i && slots[s].out < i + n { whose.push(s); }
        }
        if embd_batch {
            outs.clear();
            for j in n { outs.push(j as! i32); }
        }
        t_decode_start = now_us();
        context::decode_seqs(c, m, tokens[i..i + n], pos[i..i + n], seqs[i..i + n], logits, outs, 512, false);
        var n_prompt_view = 0;
        for j in i..i + n {
            for s2 in slots.len {
                let bit: u64 = 1 << s2;
                if in_prompt[s2] && seqs[j] == bit { n_prompt_view++; }
            }
        }
        metrics_post_decode(n_prompt_view, outs.len > 0);
        // the draft model decodes the batch too (common_speculative_process)
        if has_draft {
            var cmd = DraftCmd { op: DraftOp.Decode, .. };
            for j in i..i + n { cmd.data.append([tokens[j] as i64, pos[j], seqs[j] as! i64]); }
            if !draft_cmd(cmd).ok {
                write_stderr("srv  update_slots: failed to process speculative batch\n");
                fail_all("decode() failed: failed to process speculative batch");
                return;
            }
        }
        // a draft is checked with all its logits at hand (post_decode)
        for s in want {
            let end = slots[s].out + slots[s].n_draft;
            if slots[s].out >= 0 && slots[s].n_draft > 0 && (slots[s].out < i || end >= i + n) {
                let j = if slots[s].out < i { slots[s].out } else { i + n };
                fail_all(str("post_decode() failed: speculative batch index ", j, " is not inside the current sub-batch [", i, ", ", i + n, ")"));
                return;
            }
        }
        var row = 0;
        for s in whose {
            slots[s].out = -1;
            if embd_batch {
                send_embedding(s, seqs[i..i + n]);
                continue;
            }
            let n_rows = 1 + slots[s].n_draft;
            sample_slot(s, logits[row * n_vocab..(row + n_rows) * n_vocab]);
            row += n_rows;
        }
        i += n;
        nb = n_batch;
    }
}

//
// the draft model of draft-simple (-md), in a worker thread with its own
// model, context and vocabulary (ADR 0020); the server asks and waits
//

enum DraftOp { Decode, DecodeEmbd, Draft, KeepFirst, SeqRm, SeqCp, SeqAdd, StateGet, StateSet, CompatId, Unload, Quit }
// Decode: (token, position, sequences) triples; Draft: (slot, last token, its position, longest draft)
// for each slot; StateGet: the sequence a's state, partial (PARTIAL_ONLY) if b; StateSet: the
// sequence a's state, b bytes packed in data, partial if c; the others: their arguments in a, b, c, d
struct DraftCmd { op: DraftOp, a: i64 = 0, b: i64 = 0, c: i64 = 0, d: i64 = 0, data: i64[>..] = [] }
// Draft: for each slot, the draft's length and its tokens; KeepFirst: what it kept; StateGet: the
// sequence's state, its length then its bytes packed; StateSet: the bytes it read; CompatId:
// llama_state_seq_compat_id
struct DraftDone { ok: bool = true, data: i64[>..] = [] }

// bytes eight to an i64, for a queue's message
fn pack_bytes(b: const u8[:], out: i64[>..]&) {
    var i = 0;
    while i < b.len {
        var v: u64 = 0;
        for k in min(8, b.len - i) { v |= (b[i + k] as u64) << (8 * k); }
        out.push(v as! i64);
        i += 8;
    }
}
fn unpack_bytes(w: const i64[:], n: i64, out: u8[>..]&) {
    for i in n { out.push((((w[i / 8] as! u64) >> (8 * (i % 8))) & 0xff) as! u8); }
}
struct DraftInit {
    path: u8[..1024], n_ctx: i64, n_seq: i64, unified: bool, n_ubatch: i64, n_threads: i32, ngl: i64,
    flash_attn: bool, flash_attn_auto: bool, v_trans: bool, n_max: i64, n_min: i64, p_min: f32, n_vocab_tgt: i64,
    stages: u8[..64], swa_full: bool, op_offload: bool, n_threads_batch: i32, rope_in: context::RopeOverrides,
}
// what the server checks the draft model with
struct DraftInfo {
    vtype: vocab::Type, add_bos: bool, bos: i32, add_eos: bool, eos: i32, n_vocab: i64, texts: u64,
    kv_rows: bool, recurrent: bool, swa: bool, n_embd: i64,
}

var has_draft = false;
var draft_kv_rows = true;
var draft_recurrent = false;
var draft_n_embd = 0;
var draft_zeros_warned = false;   // the zero rows reported once (zeros_warned)

fn draft_cmd(cmd: DraftCmd&) -> DraftDone {
    guard has_draft else { return DraftDone { .. }; }
    qput(copy(cmd));
    return qget<DraftDone>();
}

// A command of its arguments alone.
fn draft_op(op: DraftOp, a: i64, b: i64 = 0, c2: i64 = 0, d: i64 = 0) -> DraftDone {
    var cmd = DraftCmd { op: op, a: a, b: b, c: c2, d: d, .. };
    return draft_cmd(cmd);
}

// The draft context's state of sequence s (llama_state_seq_get_data_ext on ctx_dft), none without one.
fn draft_state_get(s: i64, out: u8[>..]&, partial: bool = false) {
    guard has_draft else { return; }
    let done = draft_op(DraftOp.StateGet, s, if partial { 1 } else { 0 });
    unpack_bytes(done.data[1..], done.data[0], out);
}

// The state into the draft context's sequence s: the bytes it read.
fn draft_state_set(s: i64, data: const u8[:], partial: bool = false) -> i64 {
    var cmd = DraftCmd { op: DraftOp.StateSet, a: s, b: data.len, c: if partial { 1 } else { 0 }, .. };
    pack_bytes(data, cmd.data);
    return draft_cmd(cmd).data[0];
}

// The image's rows, at pos, decoded by the draft model too (common_speculative_process from
// mtmd's decode callback): the target's embeddings when they are as wide as the draft's input,
// else zero rows of its width, which keep its positions contiguous.
fn draft_decode_media(s: i64, embd: const f32[:], pos: const i64[:]) {
    guard has_draft else { return; }
    let width = embd.len / pos.len;
    let same = width == draft_n_embd;
    if !same && !draft_zeros_warned {
        write_stderr(str("spec      process: target embeddings of size ", width, " do not fit the draft input width ", draft_n_embd,
                         ", the draft receives zero rows for them and drafts after multimodal input will be poor\n"));
        draft_zeros_warned = true;
    }
    var cmd = DraftCmd { op: DraftOp.DecodeEmbd, a: s, b: pos.len, c: if same { 1 } else { 0 }, .. };
    cmd.data.append(pos);
    if same { pack_bytes(bytes_of(embd), cmd.data); }
    draft_cmd(cmd);
}

// The memory operations, on the model's cache and the draft model's (server_slot_mem).
// (their n, p0 and p1 are slot s's token indices, the cells' positions are pos_of's)
fn keep_first(s: i64, n: i64) -> i64 {
    let p = pos_of(s, n);
    draft_op(DraftOp.KeepFirst, s, p);
    let kept = context::keep_first(c, m, s, p);
    return if kept == p { n } else if kept == 0 { 0 } else { idx_of(s, kept) };
}
fn seq_rm(s: i64, i0: i64, i1: i64) {
    let p0 = if i0 < 0 { i0 } else { pos_of(s, i0) };
    let p1 = if i1 < 0 { i1 } else { pos_of(s, i1) };
    draft_op(DraftOp.SeqRm, s, p0, p1);
    context::seq_rm(c, s, p0, p1);
}
fn seq_cp(src: i64, dst: i64, i0: i64, i1: i64) {
    let p0 = if i0 < 0 { i0 } else { pos_of(src, i0) };
    let p1 = if i1 < 0 { i1 } else { pos_of(src, i1) };
    draft_op(DraftOp.SeqCp, src, dst, p0, p1);
    context::seq_cp(c, src, dst, p0, p1);
}
fn seq_add(s: i64, p0: i64, p1: i64, delta: i64) {
    draft_op(DraftOp.SeqAdd, s, p0, p1, delta);
    context::seq_add(c, s, p0, p1, delta);
}

// FNV-1a of the texts of tokens 5 on (SPEC_VOCAB_CHECK_START_TOKEN_ID), up to n.
fn vocab_texts(n: i64) -> u64 {
    var h: u64 = 14695981039346656037;
    for i in 5..n {
        for b in vocab::token_text(i) { h = (h ^ b) * 1099511628211; }
        h = (h ^ 0xff) * 1099511628211;
    }
    return h;
}

thread_fn draft_worker() {
    loading_poll = false;       // the engine's box is the main thread's
    loop {
        let init = qget<DraftInit>();
        guard init.path.len > 0 else { return; }        // the server stops while it sleeps
        if draft_serve(init) { return; }
        trim_memory();
    }
}

// The draft model of init and its context, serving the server's commands
// until it quits (true) or the server goes to sleep (Unload: false, the
// worker then waits for the next DraftInit).
fn draft_serve(init: DraftInit) -> bool {
    var dm = model::Model { .. };
    model::n_gpu_layers = init.ngl;
    load_stages = init.stages;
    model::load_reporting(dm, init.path, spec_progress);
    var dc = context::Context { n_ubatch: init.n_ubatch, .. };
    dc.n_threads = init.n_threads;
    dc.n_threads_batch = init.n_threads_batch;
    dc.rope_in = init.rope_in;
    dc.unified = init.unified;
    dc.n_seq_max = init.n_seq;
    dc.n_outputs_max = init.n_seq;
    dc.flash_attn = init.flash_attn;
    dc.flash_attn_auto = init.flash_attn_auto;
    dc.v_trans = init.v_trans;
    dc.swa_full = init.swa_full;
    dc.op_offload = init.op_offload;
    context::init(dc, dm, init.n_ctx);
    qput(DraftInfo {
        vtype: vocab::vtype, add_bos: vocab::add_bos, bos: vocab::special_bos_id, add_eos: vocab::add_eos,
        eos: vocab::special_eos_id, n_vocab: vocab::n_tokens(), texts: vocab_texts(min(vocab::n_tokens(), init.n_vocab_tgt)),
        kv_rows: context::uses_kv_rows(dc, dm), recurrent: context::any_recurrent(dm), swa: dc.n_swa_cells > 0,
        n_embd: dm.hp.n_embd as i64,
    });
    // its sampler: top-k 10, whose first candidate is drafted
    var ch = sampler::Chain { .. };
    var sp = sampler::Params { top_k: 10, .. };
    sp.order.clear();
    sp.order.push(sampler::Kind.TopK);
    sampler::init(ch, sp);
    let n_vocab = vocab::n_tokens();
    loop {
        let cmd = qget<DraftCmd>();
        var done = DraftDone { .. };
        match cmd.op {
            Decode => {
                var toks: i32[>..] = [];
                var pos: i64[>..] = [];
                var seqs: u64[>..] = [];
                for j in cmd.data.len / 3 {
                    toks.push(cmd.data[3 * j] as! i32);
                    pos.push(cmd.data[3 * j + 1]);
                    seqs.push(cmd.data[3 * j + 2] as! u64);
                }
                if context::fits(dc, dm, pos, seqs) {
                    var logits: f32[>..] = [];
                    context::decode_seqs(dc, dm, toks, pos, seqs, logits, [(toks.len - 1) as! i32]);
                } else {
                    done.ok = false;
                }
            },
            DecodeEmbd => {
                // an image's rows for sequence a at the b positions in data: the target's embeddings
                // (packed after the positions) when c, else zeros of the draft's width
                let n = cmd.b;
                var pos: i64[>..] = [];
                pos.append(cmd.data[..n]);
                var embd: f32[>..] = [];
                if cmd.c != 0 {
                    var raw: u8[>..] = [];
                    unpack_bytes(cmd.data[n..], n * dm.hp.n_embd * 4, raw);
                    for i in n * dm.hp.n_embd {
                        let bits = (raw[4 * i] as u32) | ((raw[4 * i + 1] as u32) << 8) | ((raw[4 * i + 2] as u32) << 16) | ((raw[4 * i + 3] as u32) << 24);
                        embd.push(binary::f32_of_bits(bits));
                    }
                } else {
                    embd.resize(n * dm.hp.n_embd, 0.0);
                }
                var logits: f32[>..] = [];
                context::decode_embd(dc, dm, embd, pos, cmd.a, logits, dc.n_ubatch, true);
            },
            Draft => {
                // the last token of each slot, then a token at a time for those still drafting
                let n = cmd.data.len / 4;
                var drafts: i32[>..] = [];      // n_max tokens of room for each
                var lens: i64[>..] = [];
                var on: bool[>..] = [];
                var toks: i32[>..] = [];
                var pos: i64[>..] = [];
                var seqs: u64[>..] = [];
                for j in n {
                    lens.push(0);
                    on.push(true);
                    toks.push(cmd.data[4 * j + 1] as! i32);
                    pos.push(cmd.data[4 * j + 2]);
                    seqs.push(1 << cmd.data[4 * j]);
                }
                drafts.resize(n * init.n_max, 0);
                var i = 0;
                while toks.len > 0 {
                    var logits: f32[>..] = [];
                    var outs: i32[>..] = [];
                    for k in toks.len { outs.push(k as! i32); }
                    context::decode_seqs(dc, dm, toks, pos, seqs, logits, outs);
                    var row = 0;
                    toks.clear();
                    pos.clear();
                    seqs.clear();
                    for j in n {
                        guard on[j] else { continue; }
                        sampler::reset(ch);
                        var cands: sampler::Cand[>..] = [];
                        sampler::sample(ch, cands, logits[row * n_vocab..(row + 1) * n_vocab]);
                        row++;
                        let id = cands[0].id;
                        if cands[0].p < init.p_min { on[j] = false; continue; }
                        drafts[j * init.n_max + lens[j]] = id;
                        lens[j]++;
                        let n_max = cmd.data[4 * j + 3];
                        if init.n_max <= lens[j] || (n_max > 0 && n_max <= lens[j]) { on[j] = false; continue; }
                        toks.push(id);
                        pos.push(cmd.data[4 * j + 2] + i + 1);
                        seqs.push(1 << cmd.data[4 * j]);
                    }
                    i++;
                }
                for j in n {
                    let len = if lens[j] < init.n_min { 0 } else { lens[j] };
                    done.data.push(len);
                    for t in drafts[j * init.n_max..j * init.n_max + len] { done.data.push(t); }
                }
            },
            KeepFirst => { done.data.push(context::keep_first(dc, dm, cmd.a, cmd.b)); },
            SeqRm => { context::seq_rm(dc, cmd.a, cmd.b, cmd.c); },
            SeqCp => { context::seq_cp(dc, cmd.a, cmd.b, cmd.c, cmd.d); },
            SeqAdd => { context::seq_add(dc, cmd.a, cmd.b, cmd.c, cmd.d); },
            StateGet => {
                var st: u8[>..] = [];
                context::state_seq_get_data(dc, dm, cmd.a, st, cmd.b != 0);
                done.data.push(st.len);
                pack_bytes(st, done.data);
            },
            StateSet => {
                var st: u8[>..] = [];
                unpack_bytes(cmd.data, cmd.b, st);
                done.data.push(context::state_seq_set_data(dc, dm, cmd.a, st, cmd.c != 0));
            },
            CompatId => { done.data.push(context::state_seq_compat_id(dc, dm) as! i64); },
            Quit, Unload => {
                // its model and context freed, as the server's destroy() frees them
                context::free(dc);
                model::free(dm);
                return cmd.op == DraftOp.Quit;
            },
        }
        qput(done);
    }
}

// The draft model of -md, when draft-simple drafts (common_speculative_init_from_params):
// loaded after the model, and checked against it (common_speculative_are_compatible).
fn start_draft(n_slots: i64) {
    let p = arg::spec;
    guard p.draft_model.len > 0 && contains(p.types, speculative::Type.DraftSimple) else { return; }
    // what is not ported yet with a draft model
    if model::has_encoder(m) { die("-md with an encoder: not ported yet"); }
    log(str("common_speculative_init_result: loading draft model '", p.draft_model, "'"));
    var path: u8[..1024] = [];
    path.append(p.draft_model);
    var dl = DraftInit {
        path: path, n_ctx: c.n_ctx, n_seq: n_slots, unified: c.unified,
        n_ubatch: if p.draft_n_ubatch > 0 { min(n_batch, p.draft_n_ubatch) } else { c.n_ubatch },
        n_threads: if p.draft_threads > 0 { p.draft_threads as! i32 } else { c.n_threads }, ngl: p.draft_ngl,
        flash_attn: c.flash_attn, flash_attn_auto: c.flash_attn_auto, v_trans: c.v_trans,
        n_max: max(0, p.draft_n_max), n_min: p.draft_n_min, p_min: p.draft_p_min, n_vocab_tgt: vocab::n_tokens(),
        stages: load_stages, swa_full: c.swa_full, op_offload: c.op_offload,
        n_threads_batch: if p.draft_threads_batch > 0 { p.draft_threads_batch as! i32 } else { c.n_threads_batch },
        rope_in: c.rope_in,
    };
    spec_progress(0.0);
    qput(dl);
    let d = qget<DraftInfo>();
    spec_progress(1.0);
    has_draft = true;
    draft_kv_rows = d.kv_rows;
    draft_n_embd = d.n_embd;
    // a recurrent state in both, or in neither: one with it and the other without is not ported yet
    if d.recurrent != context::any_recurrent(m) {
        die("-md with a recurrent state in only one of the model and the draft model: not ported yet");
    }
    draft_recurrent = d.recurrent;
    let n = vocab::n_tokens();
    let ok = d.vtype == vocab::vtype &&
        d.add_bos == vocab::add_bos && (!d.add_bos || d.bos == vocab::special_bos_id) &&
        d.add_eos == vocab::add_eos && (!d.add_eos || d.eos == vocab::special_eos_id) &&
        abs(d.n_vocab - n) <= 128 && d.texts == vocab_texts(min(n, d.n_vocab));
    if !ok {
        write_stderr("spec common_specu: the target and draft vocabs are not compatible\n");
        log("srv    load_model: failed to initialize speculative decoding context: draft model vocab type must match target model to use speculation");
        qput(DraftCmd { op: DraftOp.Quit, .. });
        thread_wait(draft_thread);
        draft_thread = -1;
        has_draft = false;
    }
}
var draft_thread = -1;

fn wants_draft() -> bool { arg::spec.draft_model.len > 0 && contains(arg::spec.types, speculative::Type.DraftSimple) }

// Slot s starts to generate after the tokens in the cache (common_speculative_begin).
fn begin_drafts(s: i64) {
    guard speculative::impls.len > 0 else { return; }
    var text: i32[>..] = [];
    text_tokens(s, text);
    speculative::begin(s, text);
}

// get_text_tokens: slot s' tokens in the cache but the places of images.
fn text_tokens(s: i64, out: i32[>..]&) {
    for t in slot_tokens[s * c.n_ctx_seq..s * c.n_ctx_seq + slots[s].n_kv] { if t != vocab::TOKEN_NULL { out.push(t); } }
}

// The drafts of the slots that generate, each after its tokens in slot_tokens
// (common_speculative_draft: a drafter for all of them, the next one for those left without).
fn make_drafts() {
    var drafting: i64[>..] = [];
    var n_max: i64[>..] = [];
    guard speculative::impls.len > 0 else { return; }
    for s in slots.len {
        guard slots[s].busy && slots[s].generating && !slots[s].paused else { continue; }
        // get_n_draft_max: what fits in the context, with a token left for its shift
        var n = n_ctx_slot() - slots[s].n_kv - 2;
        if slots[s].n_remaining > 0 { n = min(n, slots[s].n_remaining - 1); }
        if n > 0 && !slots[s].replay { drafting.push(s); n_max.push(n); }
    }
    // a recurrent draft model's state before it drafts (the speculative checkpoint's data_dft):
    // drafting moves it on, and seq_rm cannot take it back
    if has_draft && draft_recurrent {
        var st: u8[>..] = [];
        for s in drafting {
            st.clear();
            draft_state_get(s, st, true);
            blob_put(spec_dstate, s, st);
        }
    }
    for i in speculative::impls.len {
        if speculative::impls[i] == speculative::Type.DraftSimple {
            draft_with_model(i, drafting, n_max);
            continue;
        }
        for s, k in drafting {
            guard slots[s].n_draft == 0 else { continue; }
            var text: i32[>..] = [];
            text_tokens(s, text);
            let at = s * c.n_ctx_seq + slots[s].n;
            var draft: i32[>..] = [];
            speculative::draft(i, s, text, slot_tokens[at - 1], n_max[k], draft);
            for t, j in draft { slot_tokens[at + j] = t; }
            slots[s].n_draft = draft.len;
            slots[s].n_drafted += draft.len;
            // the state to go back to if the draft is not all right (common_prompt_checkpoint)
            if context::any_recurrent(m) && draft.len > 0 { keep_spec_state(s); }
        }
    }
    // the draft model forgets what it drafted: it decodes the batch of the draft with the model's
    for s in drafting {
        if has_draft && draft_recurrent { restore_spec_dstate(s); }
        draft_op(DraftOp.SeqRm, s, pos_of(s, slots[s].n_kv), -1);
    }
}

// draft-simple's drafts for the slots of drafting still without one, made by the draft model.
fn draft_with_model(i: i64, drafting: const i64[:], n_max: const i64[:]) {
    var cmd = DraftCmd { op: DraftOp.Draft, .. };
    for s, k in drafting {
        guard slots[s].n_draft == 0 else { continue; }
        cmd.data.append([s, slot_tokens[s * c.n_ctx_seq + slots[s].n - 1], pos_of(s, slots[s].n_kv), n_max[k]]);
    }
    guard cmd.data.len > 0 else { return; }
    let done = draft_cmd(cmd);
    var at = 0;
    for j in cmd.data.len / 4 {
        let s = cmd.data[4 * j];
        let n = done.data[at];
        let to = s * c.n_ctx_seq + slots[s].n;
        for t, k in done.data[at + 1..at + 1 + n] { slot_tokens[to + k] = t as! i32; }
        at += 1 + n;
        slots[s].n_draft = n;
        slots[s].n_drafted += n;
        if n > 0 { speculative::last_impl[s] = i; }
        // the state to go back to if the draft is not all right (common_prompt_checkpoint)
        if context::any_recurrent(m) && n > 0 { keep_spec_state(s); }
    }
}

// Each slot's recurrent state before its draft; spec_dstate: the draft model's, when it
// is recurrent too (refused otherwise). Empty until the slot drafts.
var spec_state: Blob[>..] = [];
var spec_dstate: Blob[>..] = [];

// data into bs[s], whose buffer is kept while its size is the same
fn blob_put(bs: Blob[>..]&, s: i64, data: const u8[:]) {
    if bs[s].len != data.len {
        blob_free(bs[s]);
        bs[s] = blob_alloc(data.len);
    }
    if data.len > 0 { ggml::backend_set_bytes(bs[s].t, data, 0); }
}

fn keep_spec_state(s: i64) {
    var st: u8[>..] = [];
    context::state_seq_get_data(c, m, s, st, true);
    blob_put(spec_state, s, st);
}

// false if the state does not go back
fn restore_spec_state(s: i64) -> bool {
    var st: u8[>..] = [];
    blob_get(spec_state[s], st);
    return context::state_seq_set_data(c, m, s, st, true) != 0;
}

fn restore_spec_dstate(s: i64) -> bool {
    var st: u8[>..] = [];
    blob_get(spec_dstate[s], st);
    return draft_state_set(s, st, true) != 0;
}

// populate_token_probs: the probability of token tok and the n_probs most
// likely, in cur_prob: those of the model's logits row (get_token_probabilities),
// or with post, those the samplers left (their candidates, cands).
fn token_probs(tok: i32, row: const f32[:], post: bool, cands: sampler::Cand[>..]&) {
    cur_prob = TokProb { tok: tok, p: 1.0, at: 0, len: 0, top_at: gen_top.len, top_n: 0 };
    let n_req = t_sp.n_probs;
    var all: sampler::Cand[>..] = [];
    if post {
        all.append(sampler::candidates(cands));
    } else {
        for l, i in row { all.push(sampler::Cand { id: i as i32, logit: l, p: 0.0 }); }
        let n_top = min(n_req, all.len);
        if n_top > 0 { sampler::top_k_desc(all[..], n_top); }
        // the softmax, in the order the sort left them
        var max_l = all[0].logit;
        if n_top == 0 { for x in all { max_l = max(max_l, x.logit); } }
        var sum: f32 = 0.0;
        for &x in all {
            x.p = sampler::expf(x.logit - max_l);
            sum += x.p;
        }
        for &x in all { x.p /= sum; }
    }
    for x in all {
        if x.id == tok { cur_prob.p = x.p; break; }
    }
    for x in all[..min(all.len, n_req)] {
        // the samplers' zero probabilities are left out
        if post && x.p == 0.0 { break; }
        let text = piece(x.id, special_out);
        gen_top.push(TokProb { tok: x.id, p: x.p, at: gen_prob_text.len, len: text.len, top_at: 0, top_n: 0 });
        gen_prob_text.append(text);
        cur_prob.top_n++;
    }
}

// common_token_to_piece's special for the probabilities' texts: --special (params_base.special)
var special_out = false;

// completion_token_output::logarithm: log(p), the lowest float for 0 (the JSON library writes -inf as null)
fn logarithm(p: f32) -> f32 { if p == 0.0 { -F_MAX } else { sampler::logf(p) } }

// One text of a probability: its valid UTF-8, and all its bytes.
fn prob_text(o: u8[>..]&, at: i64, len: i64) {
    let t = gen_prob_text[at..at + len];
    ks(o, "token", t[..utf8_complete(t)]);
    k(o, "bytes");
    o.push('[');
    for b in t { ei(o, b); }
    o.push(']');
}

// completion_token_output::probs_vector_to_json of records recs.
fn probs_json(o: u8[>..]&, recs: const TokProb[:]) {
    o.push('[');
    for r, i in recs {
        if i > 0 { o.push(','); }
        o.push('{');
        ki(o, "id", r.tok);
        prob_text(o, r.at, r.len);
        kf(o, if t_post_probs { "prob" } else { "logprob" }, if t_post_probs { r.p } else { logarithm(r.p) });
        k(o, if t_post_probs { "top_probs" } else { "top_logprobs" });
        o.push('[');
        for t, j in gen_top[r.top_at..r.top_at + r.top_n] {
            if j > 0 { o.push(','); }
            o.push('{');
            ki(o, "id", t.tok);
            prob_text(o, t.at, t.len);
            kf(o, if t_post_probs { "prob" } else { "logprob" }, if t_post_probs { t.p } else { logarithm(t.p) });
            o.push('}');
        }
        o.push(']');
        o.push('}');
    }
    o.push(']');
}

// The final response's probabilities: without the stop word's tokens, as many as tokenizing it gives.
fn final_probs() -> const TokProb[:] {
    guard stop_type == Stop.Word && !t_stream else { return gen_probs[..]; }
    var toks: i32[>..] = [];
    vocab::tokenize(stopping_word, false, false, toks);
    return gen_probs[..gen_probs.len - min(gen_probs.len, toks.len)];
}

// A token sampled from its logits, or forced, one sampled before; false when
// the grammar refuses it, which fails the request (iterate's catch). With
// n_probs, its probabilities in cur_prob; spec: it verifies a draft, where
// post-sampling probabilities are not given.
fn sample_row(s: i64, row: const f32[:], forced: i32, spec: bool) -> i32, bool {
    var logits: f32[>..] = [];
    logits.append(row);
    // the logit-bias sampler's: a token outside the vocabulary (-l takes any) matches none
    for lb in t_logit_bias { if lb.token >= 0 && lb.token < logits.len { logits[lb.token] += lb.bias; } }
    var cands: sampler::Cand[>..] = [];
    grammar::soft_fail = true;
    grammar::refused = false;
    let tok = sampler::sample(ch, cands, logits, forced);
    grammar::soft_fail = false;
    cur_prob = TokProb { tok: tok, p: 1.0, at: 0, len: 0, top_at: gen_top.len, top_n: 0 };
    if t_sp.n_probs > 0 && !grammar::refused && !(spec && t_post_probs) { token_probs(tok, row, t_post_probs, cands); }
    if grammar::refused {
        log(str("slot      iterate: id  ", s, " | task ", slots[s].task, " | got exception: ", grammar::refused_msg));
        send_error(ErrorKind.Server, str("got exception: ", grammar::refused_msg));
    }
    return tok, !grammar::refused;
}

// The next token of slot s, sampled from the logits of its last one, and
// what it brings: a part of the response, or its end. With a draft, whose
// logits follow, the next ones too, up to the first that is not the draft's
// (common_sampler_sample_and_accept_n), or all of them in a replay
// (server_accept_replay).
fn sample_slot(s: i64, rows: const f32[:]) {
    load(s);
    if !slots[s].generating {
        // init_sampler: the prompt's tokens into the penalties' windows
        sampler::reset(ch);
        for t in tokens_of(s) { sampler::accept(ch, t); }
        slots[s].generating = true;
        slots[s].n_drafted = 0;
        slots[s].n_accepted = 0;
        slots[s].n_verif = 0;
        let n_max = speculative::n_max(arg::spec);
        for i in n_max { slot_acc_pos[s * n_max + i] = 0; }
        begin_drafts(s);
    }
    let n_draft = slots[s].n_draft;
    let replay = slots[s].replay;
    slots[s].replay = false;
    let has_ckpt = n_draft > 0 && !replay && context::any_recurrent(m);
    var before = stash::Stash { .. };
    if has_ckpt { sampler_state(before); }
    slots[s].n_draft = 0;
    let n_vocab = vocab::n_tokens();
    let at = s * c.n_ctx_seq + slots[s].n;
    var ids: i32[>..] = [];
    var id_probs: TokProb[>..] = [];    // each one's probabilities
    for i in n_draft + 1 {
        let forced = if replay && i < n_draft { slot_tokens[at + i] } else { vocab::TOKEN_NULL };
        let tok, ok = sample_row(s, rows[i * n_vocab..(i + 1) * n_vocab], forced, n_draft > 0);
        if !ok {
            slots[s].n = slots[s].n_kv;
            finish(s);
            return;
        }
        ids.push(tok);
        id_probs.push(cur_prob);
        // nothing accepted after the end of the text
        if i < n_draft && (tok != slot_tokens[at + i] || (contains(vocab::eog_ids, tok) && i + 1 < n_draft)) { break; }
    }
    if has_ckpt && ids.len < n_draft + 1 {
        // back to the state before the draft: what was right of it, and the token after, are the next one
        var after = stash::Stash { loading: true, .. };
        after.bytes.append(before.bytes);
        sampler_state(after);
        slots[s].n_kv = slots[s].n - 1;
        if !restore_spec_state(s) { abort("failed to restore the state before a draft"); }
        context::keep_first(c, m, s, pos_of(s, slots[s].n_kv));
        // the draft model's too (load_dft, then the memory's seq_rm of both)
        if has_draft {
            if draft_recurrent && !restore_spec_dstate(s) { abort("failed to restore the state before a draft"); }
            draft_op(DraftOp.SeqRm, s, pos_of(s, slots[s].n_kv), -1);
        }
        for tok, i in ids { slot_tokens[at + i] = tok; }
        slots[s].n_draft = ids.len;
        slots[s].replay = true;
        return;
    }
    t_last = now_us();
    if n_draft > 0 {
        let n_accepted = ids.len - 1;
        speculative::accept(s, n_accepted);
        let n_acc = if replay && n_accepted > 0 { n_accepted - 1 } else { n_accepted };    // its last one is not the draft's
        slots[s].n_accepted += n_acc;
        slots[s].n_verif++;
        let n_max = speculative::n_max(arg::spec);
        for k in min(n_acc, n_max) { slot_acc_pos[s * n_max + k]++; }
        slots[s].n += n_accepted;
        slots[s].n_kv = slots[s].n;
        keep_first(s, slots[s].n);
    }
    var more = false;
    for tok, k in ids {
        cur_prob = id_probs[k];
        n_gen++;
        slots[s].gen_n = n_gen;
        if n_gen == 1 {
            t_gen_start = t_last;
            stats.prompt_ms = (t_last - t_prompt_start) / 1000.0;
        }
        // t_gen_us: at least 1 us, the first token can land in the same us as the prompt's end
        slots[s].gen_us = max(1, t_last - t_gen_start);
        let text = piece(tok, is_preserved(tok));
        fn body() {
            more = process_token(tok, text);
            if !more { finish_stats(); send_final(); }
        }
        exception::try<Fail>(body) { f => send_error(f.kind, fail_msg); more = false; };
        if more && stopped() { n_tasks++; }     // the reader's CANCEL
        if !more || stopped() { finish(s); return; }
    }
    slot_tokens[s * c.n_ctx_seq + slots[s].n] = ids[ids.len - 1];
    slots[s].n++;
    slots[s].n_remaining = if t_n_predict == -1 { -1 } else { t_n_predict - n_gen };
}

// The batch cannot be decoded: every slot at work fails, and forgets its tokens.
fn fail_all(msg: const u8[:]) {
    for s in slots.len {
        guard slots[s].busy else { continue; }
        load(s);
        send_error(ErrorKind.Server, msg);
        finish(s);
        forget(s);
    }
}

// try_clear_idle_slots: the first slot not at work that has tokens forgets
// them, for room in the cache the slots share; false if there is none.
fn purge_idle_slot() -> bool {
    guard c.unified else { return false; }
    for s in slots.len {
        if !slots[s].busy && slots[s].n > 0 { forget(s); return true; }
    }
    return false;
}

fn stop_type_name(s: Stop) -> const u8[:] {
    return match s { None => "none", Eos => "eos", Word => "word", LimitToken, LimitContext, LimitIndent, LimitTime => "limit" };
}

// to_json_non_oaicompat of the final result.
fn final_json(o: u8[>..]&) {
    o.push('{');
    ki(o, "index", 0);
    ks(o, "content", if t_stream { "" } else { generated[..] });
    k(o, "tokens");
    o.push('[');
    if !t_stream { for t in gen_tokens { ei(o, t); } }
    o.push(']');
    ki(o, "id_slot", loaded);
    kb(o, "stop", true);
    ks(o, "model", model_name);
    ki(o, "tokens_predicted", n_gen);
    ki(o, "tokens_evaluated", n_prompt);
    k(o, "generation_settings");
    params_json(o, false);
    ks(o, "prompt", prompt_text);
    kb(o, "has_new_line", has_new_line);
    kb(o, "truncated", truncated);
    ks(o, "stop_type", stop_type_name(stop_type));
    ks(o, "stopping_word", stopping_word);
    ki(o, "tokens_cached", slots[loaded].n);
    k(o, "timings");
    stats_json(o);
    if t_sp.n_probs > 0 && !t_stream && final_probs().len > 0 {
        k(o, "completion_probabilities");
        probs_json(o, final_probs());
    }
    o.push('}');
}

// send_final_response, in the response's format.
fn send_final() {
    let finish = if stop_type == Stop.Word || stop_type == Stop.Eos { "stop" } else { "length" };
    var o: u8[>..] = [];
    if t_res_type == ResponseKind.None {
        final_json(o);
        if t_stream { send(o); } else { respond_with(200, "application/json; charset=utf-8", o); }
        return;
    }
    if t_res_type == ResponseKind.OaiCmpl {
        if t_stream {
            // the final chunk: its text is empty, it was streamed
            o.push('{');
            k(o, "choices");
            o.append("[{");
            ks(o, "text", "");
            ki(o, "index", 0);
            kraw(o, "logprobs", "null");
            ks(o, "finish_reason", finish);
            o.append("}]");
        } else {
            o.push('{');
            k(o, "choices");
            o.append("[{");
            ks(o, "text", generated);
            ki(o, "index", 0);
            if t_sp.n_probs > 0 && final_probs().len > 0 {
                k(o, "logprobs");
                o.append("{\"content\":");
                probs_json(o, final_probs());
                o.push('}');
            } else {
                kraw(o, "logprobs", "null");
            }
            ks(o, "finish_reason", finish);
            o.append("}]");
        }
        ki(o, "created", unix_time());
        ks(o, "model", model_name);
        ks(o, "system_fingerprint", BUILD_INFO);
        ks(o, "object", "text_completion");
        k(o, "usage");
        usage_json(o);
        ks(o, "id", t_cmpl_id);
        k(o, "timings");
        stats_json(o);
        o.push('}');
        if t_stream { send(o); send("[DONE]"); } else { respond_with(200, "application/json; charset=utf-8", o); }
        return;
    }
    // chat: the whole output parsed, not partial
    var deltas: u8[>..] = [];
    diffs.clear();
    if parse_chat(if t_stream { fed[..] } else { generated[..] }, false) { chat_diffs(deltas); }
    else if !t_stream && prev_content.len == 0 { prev_content.append(generated); }
    if t_res_type == ResponseKind.Anthropic {
        anth_final();
        return;
    }
    if t_res_type == ResponseKind.OaiResp {
        resp_final();
        return;
    }
    if t_res_type == ResponseKind.OaiAsr {
        asr_final();
        return;
    }
    let chat_finish = if stop_type == Stop.Word || stop_type == Stop.Eos { if n_prev_calls > 0 { "tool_calls" } else { "stop" } } else { "length" };
    if !t_stream {
        o.push('{');
        k(o, "choices");
        o.append("[{");
        ks(o, "finish_reason", chat_finish);
        ki(o, "index", 0);
        k(o, "message");
        chat_msg_json(o);
        if t_sp.n_probs > 0 && final_probs().len > 0 {
            k(o, "logprobs");
            o.append("{\"content\":");
            probs_json(o, final_probs());
            o.push('}');
        }
        o.append("}]");
        ki(o, "created", unix_time());
        ks(o, "model", model_name);
        ks(o, "system_fingerprint", BUILD_INFO);
        ks(o, "object", "chat.completion");
        k(o, "usage");
        usage_json(o);
        ks(o, "id", t_cmpl_id);
        k(o, "timings");
        stats_json(o);
        o.push('}');
        respond_with(200, "application/json; charset=utf-8", o);
        return;
    }
    for i in list_count(deltas) {
        var d: u8[>..] = [];
        chat_chunk(d, nth(deltas, i), "");
        d.push('}');
        send(d);
    }
    var last: u8[>..] = [];
    chat_chunk(last, "{}", chat_finish);
    if t_include_usage {
        last.push('}');
        send(last);
        last.clear();
        last.push('{');
        kraw(last, "choices", "[]");
        chunk_tail(last, "chat.completion.chunk");
        k(last, "usage");
        usage_json(last);
    }
    k(last, "timings");
    stats_json(last);
    last.push('}');
    send(last);
    send("[DONE]");
}

//
// routes
//

fn respond_json(data: const u8[:]) { respond_with(200, "application/json; charset=utf-8", data); }

fn respond_error(kind: ErrorKind, msg: const u8[:]) {
    // httplib's error handler: every 404's body replaced by this one
    if error_code(kind) == 404 {
        respond_with(404, "application/json; charset=utf-8", "{\"error\":{\"message\":\"File Not Found\",\"type\":\"not_found_error\",\"code\":404}}");
        return;
    }
    var o: u8[>..] = [];
    o.append("{\"error\":");
    error_json(o, kind, msg);
    o.push('}');
    respond_with(error_code(kind), "application/json; charset=utf-8", o);
}

// A request's failure: an event if its response is events begun already,
// else the whole response.
fn send_error(kind: ErrorKind, msg: const u8[:]) {
    guard streaming else { respond_error(kind, msg); return; }
    if t_res_type == ResponseKind.Anthropic {
        var e: u8[>..] = [];
        error_json(e, kind, msg);
        var ev: u8[>..] = [];
        sse_event(ev, "error", e);
        send_raw(ev);
        return;
    }
    var o: u8[>..] = [];
    o.append("{\"error\":");
    error_json(o, kind, msg);
    o.push('}');
    send(o);
}

// The request's body as JSON, or a 400.
fn body_json() -> i64 {
    jdoc::reset();
    // nlohmann's message for a text it does not parse
    let e = jdoc::parse_error_of(net::body);
    if e.len > 0 { fail(ErrorKind.InvalidRequest, e); }
    // past a UTF-8 BOM, as nlohmann's lexer skips it
    let bom = net::body.len >= 3 && net::body[0] == 0xEF && net::body[1] == 0xBB && net::body[2] == 0xBF;
    let v = jdoc::parse(net::body[if bom { 3 } else { 0 }..]);
    if v < 0 { fail(ErrorKind.InvalidRequest, str("[json.exception.parse_error.101] parse error: ", jdoc::err)); }
    return v;
}

//
// /slots/:id_slot?action=save|restore|erase (--slot-save-path): a slot's
// tokens and its sequence's state in a file (llama_state_seq_save_file),
// the slot's context checkpoints appended
//

// fs_validate_filename, without subdirectories.
fn filename_ok(f: const u8[:]) -> bool {
    guard f.len > 0 && f.len <= 255 else { return false; }
    var i = 0;
    while i < f.len {
        let cp, n = utf8::decode(f, i);
        guard n > 0 else { return false; }
        // overlong forms
        if (n == 2 && cp < 0x80) || (n == 3 && cp < 0x800) || (n == 4 && cp < 0x10000) { return false; }
        if cp <= 0x1F || cp == 0x7F || (cp >= 0x80 && cp <= 0x9F) || cp == 0xFF0E || cp == 0x2215 || cp == 0x2216 ||
           (cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF || cp == 0xFFFD || cp == 0xFEFF || cp == ':' || cp == '*' ||
           cp == '?' || cp == '"' || cp == '<' || cp == '>' || cp == '|' || cp == '/' || cp == '\\' {
            return false;
        }
        i += n;
    }
    if f[0] == ' ' || f[f.len - 1] == ' ' || f[f.len - 1] == '.' { return false; }
    return find(f, "..") < 0 && f != ".";
}

// A query parameter's value, "" when the query has none.
fn query_param(name: const u8[:]) -> const u8[:] {
    let q = net::query();
    var start = 0;
    for i in q.len + 1 {
        guard i == q.len || q[i] == '&' else { continue; }
        let kv = q[start..i];
        if kv.len > name.len && kv[..name.len] == name && kv[name.len] == '=' { return kv[name.len + 1..]; }
        start = i + 1;
    }
    return "";
}

// std::stoi: leading spaces, a sign and the digits that follow; -1 and
// false when there are none.
fn stoi(v: const u8[:]) -> i64, bool {
    var i = 0;
    while i < v.len && (v[i] == ' ' || v[i] == '\t' || v[i] == '\n' || v[i] == '\r') { i++; }
    var neg = false;
    if i < v.len && (v[i] == '-' || v[i] == '+') { neg = v[i] == '-'; i++; }
    guard i < v.len && v[i] >= '0' && v[i] <= '9' else { return -1, false; }
    var n: i64 = 0;
    while i < v.len && v[i] >= '0' && v[i] <= '9' { n = n * 10 + (v[i] - '0'); i++; }
    return if neg { -n } else { n }, true;
}

// The action of a request on a slot at work waits for it (queue_tasks.defer):
// its request, to be served again.
struct Deferred { reply: http::MailAddress, piece: i64, job: Job, slot: i64, at: i64, len: i64 }
var deferred: Deferred[>..] = [];
var deferred_raw = slice_pool<u8> {};

fn serve_deferred() {
    var i = 0;
    while i < deferred.len {
        let d = deferred[i];
        if slots[d.slot].busy { i++; continue; }
        for j in i..deferred.len - 1 { deferred[j] = deferred[j + 1]; }
        deferred.pop();
        var raw: u8[>..] = [];
        raw.append(deferred_raw.items[d.at..d.at + d.len]);
        deferred_raw.free_slice(deferred_raw.items[d.at..d.at + d.len]);
        guard http::mail_live(d.reply) else { continue; }
        unload();
        reply_to = d.reply;
        reply_piece = d.piece;
        reply_job = d.job;
        replaying = true;
        handle(raw);
        replaying = false;
    }
}
var replaying = false;      // a deferred slot action served again

// Whether a deferred request's slot is free, so that it can be served now
fn deferred_ready() -> bool {
    for d in deferred { if !slots[d.slot].busy { return true; } }
    return false;
}

// The filename of the request's body, checked.
fn slot_filename(body: i64) -> u8[>..] {
    let fv = jdoc::get(body, "filename");
    guard fv >= 0 else { fail(ErrorKind.InvalidRequest, "[json.exception.out_of_range.403] key 'filename' not found"); }
    guard jdoc::is_str(fv) else { fail(ErrorKind.InvalidRequest, str("[json.exception.type_error.302] type must be string, but is ", kind_name(fv))); }
    let f = str(jdoc::str_of(fv));
    guard filename_ok(f) else { fail(ErrorKind.InvalidRequest, "Invalid filename"); }
    return f;
}

fn route_slots(id_text: const u8[:], raw: const u8[:]) {
    guard slot_save_path.len > 0 else {
        fail(ErrorKind.NotSupported, "This server does not support slots action. Start it with `--slot-save-path`");
    }
    let id, ok = stoi(id_text);
    guard ok else { fail(ErrorKind.InvalidRequest, "Invalid slot ID"); }
    let action = query_param("action");
    guard action == "save" || action == "restore" || action == "erase" else { fail(ErrorKind.InvalidRequest, "Invalid action"); }
    var filename: u8[>..] = [];
    if action != "erase" { filename.append(slot_filename(body_json())); }
    // the action's task, numbered once: a deferred one is served again
    if !replaying { new_id(); }
    // get_slot_by_id: an id past the slots wraps around; the response names the one asked for
    let s = id % slots.len;
    guard s >= 0 else { fail(ErrorKind.InvalidRequest, "Invalid slot ID"); }
    if slots[s].busy {
        let r = deferred_raw.alloc_copy(raw);
        deferred.push(Deferred { reply: reply_to, piece: reply_piece, job: reply_job, slot: s,
                                 at: deferred_raw.items.range_index(r), len: raw.len });
        return;
    }
    if action == "save" { slot_save(s, id, filename); }
    else if action == "restore" { slot_restore(s, id, filename); }
    else { slot_erase(s, id); }
}

// GET /slots (SERVER_TASK_TYPE_SLOT_GET, server_slot::to_json with only_metrics,
// as LLAMA_SERVER_SLOTS_DEBUG is not ported): each slot, with its task's
// state, or its last task's once it is idle (task_prev, its stats reset).
// GET /lora-adapters (SERVER_TASK_TYPE_GET_LORA): each adapter with the
// server's scale, and an aLoRA's invocation tokens and their text.
fn route_lora_get() {
    new_id();
    var o: u8[>..] = [];
    o.push('[');
    for ad in n_lora() {
        if ad > 0 { o.push(','); }
        o.push('{');
        ki(o, "id", ad);
        ks(o, "path", nth(arg::params.lora_paths, ad));
        kf(o, "scale", lora_global[ad]);
        ks(o, "task_name", nth(lora::task_names, ad));
        ks(o, "prompt_prefix", nth(lora::prompt_prefixes, ad));
        let inv = lora::alora_tokens[lora::alora_at[ad]..lora::alora_at[ad] + lora::alora_n[ad]];
        if inv.len > 0 {
            var text: u8[>..] = [];
            for t in inv { text.append(piece(t, true)); }
            ks(o, "alora_invocation_string", text);
            k(o, "alora_invocation_tokens");
            o.push('[');
            for t, j in inv {
                if j > 0 { o.push(','); }
                jdoc::put_int(o, t);
            }
            o.push(']');
        }
        o.push('}');
    }
    o.push(']');
    respond_json(o);
}

// POST /lora-adapters (SERVER_TASK_TYPE_SET_LORA): the server's config, the
// adapters the body does not name at 0.
fn route_lora_post() {
    let v = body_json();
    guard jdoc::is_arr(v) else { fail(ErrorKind.InvalidRequest, "Request body must be an array"); }
    new_id();
    var ids: i64[>..] = [];
    var vals: f32[>..] = [];
    parse_lora(v, ids, vals);
    for k in n_lora() {
        var x: f32 = 0.0;
        for id, j in ids { if id == k { x = vals[j]; } }
        lora_global[k] = x;
    }
    respond_json("{\"success\":true}");
}

fn route_slots_get() {
    guard arg::params.endpoint_slots else {
        fail(ErrorKind.NotSupported, "This server does not support slots endpoint. Start it with `--slots`");
    }
    new_id();
    let to = reply_to;
    let piece0 = reply_piece;
    let job = reply_job;
    var o: u8[>..] = [];
    var n_idle = 0;
    o.push('[');
    for s in slots.len {
        let busy = slots[s].busy;
        if !busy { n_idle++; }
        sep(o);
        o.push('{');
        ki(o, "id", s);
        ki(o, "n_ctx", n_ctx_slot());
        kb(o, "speculative", speculative::impls.len > 0);
        kb(o, "is_processing", busy);
        if slots[s].has_task {
            if busy { load(s); }
            ki(o, "id_task", slots[s].task);
            // prompt.tokens: at work, with the token sampled last, which the next step decodes
            ki(o, "n_prompt_tokens", if busy { slots[s].n } else { slots[s].n_kv });
            ki(o, "n_prompt_tokens_processed", if busy { stats.prompt_n } else { 0 });
            ki(o, "n_prompt_tokens_cache", if busy { stats.cache_n } else { 0 });
            kraw(o, "params", slot_params.items[slots[s].params_at..slots[s].params_at + slots[s].params_len]);
            k(o, "next_token");
            o.append("[{");
            kb(o, "has_next_token", slots[s].has_next_token);
            kb(o, "has_new_line", busy && has_new_line);
            ki(o, "n_remain", if busy { slots[s].n_remaining } else { -1 });
            ki(o, "n_decoded", if busy { n_gen } else { 0 });
            o.append("}]");
        }
        o.push('}');
    }
    o.push(']');
    unload();
    reply_to = to;
    reply_piece = piece0;
    reply_job = job;
    streaming = false;
    client_gone = false;
    if query_param("fail_on_no_slot").len > 0 && n_idle == 0 { fail(ErrorKind.Unavailable, "no slot available"); }
    respond_json(o);
}

let SLOT_CKPT_MAGIC = 0x504b4353;      // "SCKP"
let SLOT_DRAFT_MAGIC = 0x54464453;     // "SDFT"
let SLOT_DRAFT_VERSION = 1;
let SLOT_CKPT_VERSION = 1;

//
// server_tokens' serialization: a marker, the version, the tokens, the
// start of each image, then each image's chunk as mtmd_input_chunk_save
// writes it (its fields, no pixels: a placeholder once read), padded to
// whole tokens
//

let MTMD_SERIALIZATION_VERSION = 5;
let MTMD_SERIALIZATION_VERSION_MIN = 2;
// mtmd_pos_type in the file, the ones here
let POS_NORMAL = 0;
let POS_MROPE = 1;
let POS_HUNYUANVL = 2;

// An entry of a chunk's batch (mtmd_image_f32::serialize): deepseekocr's
// overview flag, not tiled, its size nx by ny.
fn batch_entry_save(out: u8[>..]&, nx: i64, ny: i64, viewsep: bool = false) {
    out.push(if viewsep { 1 } else { 0 });    // add_viewsep
    out.push(0);                // add_newline
    put_u(out, 0, 4);           // lead_pad
    put_u(out, 0, 4);           // suffix_type
    for _ in 4 { put_u(out, 0, 4); }    // anyres: not tiled
    put_u(out, nx, 4);
    put_u(out, ny, 4);
    put_u(out, 0, 4);           // audio_n_ctx
}

// mtmd_input_chunk_save of an image of this projector: its tokens' grid
// under M-RoPE (HunyuanVL's too), their number else; one entry, its size.
// An audio chunk: its tokens, its id, its mel's size, no track.
fn media_chunk_save(md: Media, out: u8[>..]&) {
    if md.audio {
        put_u(out, MTMD_SERIALIZATION_VERSION, 8);
        put_u(out, 2, 4);       // MTMD_INPUT_CHUNK_TYPE_AUDIO
        put_u(out, 0, 8);       // no text tokens
        out.push(0);            // no tokens_image
        out.push(1);            // tokens_audio
        put_u(out, md.n, 4);
        put_u(out, md.id.len, 8);
        out.append(md.id);
        out.push(1);            // batch_f32: audio
        put_u(out, 1, 8);       // one entry
        batch_entry_save(out, md.nx, md.ny);
        out.push(0);            // no track
        return;
    }
    var nx = md.n;
    var ny = 1;
    var pos = POS_NORMAL;
    // mtmd_model::n_temporal_merge: the projectors that merge two frames
    let n_temporal_merge = match clip.proj { Qwen2vl, Qwen25vl, Qwen3vl, Lfm3vl => 2, _ => 1 };
    var image_idx = 0;
    if clip.proj == mtmd::Projector.HunyuanVl {
        nx = md.nx / clip.patch_size / clip.n_merge;
        ny = md.ny / clip.patch_size / clip.n_merge;
        pos = POS_HUNYUANVL;
        image_idx = md.image;
    } else if mtmd::use_mrope() && !mtmd::normal_image_pos(clip) {
        // the text model's RoPE decides (mtmd_context's pos_type): under M-RoPE the image's grid
        nx = mtmd::n_output_tokens_x(clip, md.nx);
        ny = mtmd::n_output_tokens_y(clip, md.ny);
        pos = POS_MROPE;
    }
    put_u(out, MTMD_SERIALIZATION_VERSION, 8);
    put_u(out, 1, 4);           // MTMD_INPUT_CHUNK_TYPE_IMAGE
    put_u(out, 0, 8);           // no text tokens
    out.push(1);                // tokens_image
    put_u(out, nx, 4);
    put_u(out, ny, 4);
    put_u(out, pos, 4);
    put_u(out, image_idx, 4);
    put_u(out, n_temporal_merge, 4);
    put_u(out, md.id.len, 8);
    out.append(md.id);
    out.push(0);                // batch_f32: not audio
    put_u(out, 1, 8);           // one entry
    batch_entry_save(out, md.nx, md.ny, md.viewsep);
    out.push(0);                // tokens_audio
}

// server_tokens::serialize: toks, whose images are those of ml of owner o.
fn tokens_serialize(toks: const i32[:], ml: const Media[:], o: i64, out: u8[>..]&) {
    let from = out.len;
    put_u(out, vocab::TOKEN_NULL, 4);
    put_u(out, 1, 4);
    put_u(out, toks.len, 4);
    for t in toks { put_u(out, t, 4); }
    var keys: i64[>..] = [];
    var i = 0;
    while i < toks.len {
        let j = if toks[i] == vocab::TOKEN_NULL { media_at(ml, o, i) } else { -1 };
        if j < 0 {
            i++;
            continue;
        }
        keys.push(j);
        i += ml[j].n;
    }
    put_u(out, keys.len, 4);
    for j in keys { put_u(out, ml[j].at, 4); }
    for j in keys {
        var cb: u8[>..] = [];
        media_chunk_save(ml[j], cb);
        put_u(out, cb.len, 4);
        out.append(cb);
    }
    while (out.len - from) % 4 != 0 { out.push(0); }
}

// The same as tokens.
fn tokens_packed(toks: const i32[:], ml: const Media[:], o: i64, out: i32[>..]&) {
    var b: u8[>..] = [];
    tokens_serialize(toks, ml, o, b);
    for i in b.len / 4 { out.push(get_u(b, 4 * i, 4) as! i32); }
}

// A reader of a buffer, ok until a read goes past its end.
struct Rd { at: i64, ok: bool }
fn rd(b: const u8[:], r: Rd&, n: i64) -> i64 {
    guard r.ok && n <= b.len - r.at else {
        r.ok = false;
        return 0;
    }
    let v = get_u(b, r.at, n);
    r.at += n;
    return v;
}

// The entries of a chunk's batch (mtmd_image_f32_batch::deserialize), the
// first one's size into md; false if they are not whole.
fn batch_load(b: const u8[:], r: Rd&, ver: i64, md: Media&) -> bool {
    let n_entries = rd(b, r, 8);
    guard r.ok && n_entries >= 1 && n_entries <= (b.len - r.at) / 10 else { return false; }
    for e in n_entries {
        let viewsep = rd(b, r, 1) != 0;
        rd(b, r, 1 + 4);        // add_newline, lead_pad
        if ver >= 3 { rd(b, r, 4 * 5); }        // suffix_type, anyres
        let enx = rd(b, r, 4);
        let eny = rd(b, r, 4);
        if ver >= 5 { rd(b, r, 4); }            // audio_n_ctx
        if e == 0 {
            md.nx = enx;
            md.ny = eny;
            md.viewsep = viewsep;
        }
    }
    return r.ok;
}

// mtmd_input_chunk_load of an image (MTMD_POS_TYPE_CANVAS and text chunks
// are of models not ported) or an audio chunk (without a track): its
// tokens, positions, size and id into md, or false.
fn media_chunk_load(b: const u8[:], md: Media&) -> bool {
    var r = Rd { at: 0, ok: true };
    let ver = rd(b, r, 8);
    guard r.ok && ver >= MTMD_SERIALIZATION_VERSION_MIN && ver <= MTMD_SERIALIZATION_VERSION else { return false; }
    let typ = rd(b, r, 4);
    guard (typ == 1 || typ == 2) && rd(b, r, 8) == 0 else { return false; }
    if typ == 2 {
        guard rd(b, r, 1) == 0 && rd(b, r, 1) != 0 else { return false; }
        let n_tokens = rd(b, r, 4);
        let id_len = rd(b, r, 8);
        guard r.ok && id_len <= 64 && id_len <= b.len - r.at else { return false; }
        md.id.clear();
        md.id.append(b[r.at..r.at + id_len]);
        r.at += id_len;
        guard rd(b, r, 1) != 0 && batch_load(b, r, ver, md) else { return false; }
        if ver >= 4 { guard rd(b, r, 1) == 0 else { return false; } }      // a track's piece: not here
        guard r.ok else { return false; }
        md.audio = true;
        md.n = n_tokens;
        md.n_pos = n_tokens;
        return true;
    }
    guard rd(b, r, 1) != 0 else { return false; }
    let nx = rd(b, r, 4);
    let ny = rd(b, r, 4);
    let pos = rd(b, r, 4);
    let image_idx = rd(b, r, 4);
    let n_temporal_merge = rd(b, r, 4);
    let id_len = rd(b, r, 8);
    guard r.ok && pos <= POS_HUNYUANVL && id_len <= 64 && id_len <= b.len - r.at else { return false; }
    md.id.clear();
    md.id.append(b[r.at..r.at + id_len]);
    r.at += id_len;
    guard rd(b, r, 1) == 0 else { return false; }        // an image's batch, not audio
    let at_entries = r.at;
    guard batch_load(b, r, ver, md) else { return false; }
    let n_entries = get_u(b, at_entries, 8);
    guard rd(b, r, 1) == 0 && r.ok else { return false; }
    // mtmd_image_tokens::n_tokens, mtmd_image_tokens_get_n_pos
    var nz = n_entries;
    if n_temporal_merge > 1 { nz = (nz + n_temporal_merge - 1) / n_temporal_merge; }
    md.n = if pos == POS_HUNYUANVL { (nx + 1) * ny + 2 } else { nx * ny * nz };
    md.n_pos = if pos == POS_MROPE { max(nx, ny) } else { md.n };
    md.image = image_idx;
    return true;
}

// server_tokens::deserialize: packed's tokens into out and its images into
// ml (of owner o), or why not.
fn tokens_deserialize(packed: const i32[:], out: i32[>..]&, ml: Media[>..]&, o: i64) -> const u8[:] {
    if packed.len == 0 || packed[0] != vocab::TOKEN_NULL {
        out.append(packed);
        return "";
    }
    var b: u8[>..] = [];
    for t in packed { put_u(b, t, 4); }
    let end = "Unexpected end of server tokens state";
    var r = Rd { at: 4, ok: true };
    let ver = rd(b, r, 4);
    guard r.ok else { return end; }
    if ver != 1 { return "Unsupported server tokens state version"; }
    let n = rd(b, r, 4);
    guard r.ok && n <= (b.len - r.at) / 4 else { return end; }
    for _ in n { out.push(rd(b, r, 4) as! i32); }
    let n_keys = rd(b, r, 4);
    guard r.ok && n_keys <= (b.len - r.at) / 4 else { return end; }
    if n_keys > 0 && !mm { return "Cannot restore media tokens without an mmproj"; }
    var keys: i64[>..] = [];
    for _ in n_keys { keys.push(rd(b, r, 4)); }
    var got: Media[>..] = [];
    for key in keys {
        let len = rd(b, r, 4);
        guard r.ok && len <= b.len - r.at else { return end; }
        var md = Media { slot: o, at: key, n: 0, id: "", chunk: -1, embd_at: 0, embd_len: 0, n_pos: 0, nx: 0, ny: 0 };
        if len == 0 || !media_chunk_load(b[r.at..r.at + len], md) { return "Cannot load media chunk from server tokens state"; }
        r.at += len;
        // a map by start: the last one of a start kept
        let j = media_at(got, o, key);
        if j >= 0 { got[j] = md; } else { got.push(md); }
    }
    if b.len - r.at >= 4 { return "Trailing data in server tokens state"; }
    ml.append(got);
    return "";
}

// server_tokens::validate: each image where its tokens are, all of them
// TOKEN_NULL, the text ones in the vocabulary, and no other image.
fn tokens_valid(toks: const i32[:], ml: const Media[:], o: i64) -> bool {
    var n_media = 0;
    var i = 0;
    while i < toks.len {
        if toks[i] == vocab::TOKEN_NULL {
            let j = media_at(ml, o, i);
            guard j >= 0 && ml[j].n > 0 && ml[j].n_pos > 0 && ml[j].n <= toks.len - i else { return false; }
            for t in toks[i..i + ml[j].n] { if t != vocab::TOKEN_NULL { return false; } }
            n_media++;
            i += ml[j].n;
            continue;
        }
        if toks[i] < 0 || toks[i] >= vocab::n_tokens() { return false; }
        i++;
    }
    var n_of = 0;
    for md in ml { if md.slot == o { n_of++; } }
    return n_media == n_of;
}

fn slot_tokens_packed(s: i64, out: i32[>..]&) { tokens_packed(slot_cached(s), medias, s, out); }

fn put_u(out: u8[>..]&, v: i64, n: i64) {
    for i in n { out.push(((v >> (8 * i)) & 0xff) as u8); }
}

fn slot_save(s: i64, id: i64, filename: const u8[:]) {
    let t0 = clock();
    var packed: i32[>..] = [];
    slot_tokens_packed(s, packed);
    var out: u8[>..] = [];
    context::state_seq_file(c, m, s, packed, out);
    // the context checkpoints, oldest first: their target states, no draft's
    if n_checkpoints(s) > 0 {
        let from = out.len;
        put_u(out, SLOT_CKPT_MAGIC, 4);
        put_u(out, SLOT_CKPT_VERSION, 4);
        put_u(out, n_checkpoints(s), 4);
        for ck in ckpts {
            guard ck.slot == s else { continue; }
            put_u(out, ck.n_tokens, 8);
            put_u(out, ck.pos_min, 4);
            put_u(out, ck.pos_max, 4);
            put_u(out, ck.data.len, 8);
            blob_get(ck.data, out);
            put_u(out, ck.dft.len, 8);
            blob_get(ck.dft, out);
            put_u(out, 0, 8);
        }
        log(str("slot save_slot_ch: id  ", s, " | task -1 | appended ", n_checkpoints(s), " context checkpoint(s) (",
                mib(out.len - from), " MiB) to '", str(slot_save_path, filename), "'"));
    }
    // save_slot_draft: the draft context's state after them (no speculative state: no type here keeps one)
    var dst: u8[>..] = [];
    draft_state_get(s, dst);
    if dst.len > 0 {
        let from = out.len;
        put_u(out, SLOT_DRAFT_MAGIC, 4);
        put_u(out, SLOT_DRAFT_VERSION, 4);
        put_u(out, dst.len, 8);
        out.append(dst);
        put_u(out, 0, 8);
        log(str("slot save_slot_dr: id  ", s, " | task -1 | appended the draft state (", mib(out.len - from), " MiB) to '",
                str(slot_save_path, filename), "'"));
    }
    guard write_file(str(slot_save_path, filename), out) else { fail(ErrorKind.Server, "Unable to save slot"); }
    var o: u8[>..] = [];
    o.push('{');
    ki(o, "id_slot", id);
    ks(o, "filename", filename);
    ki(o, "n_saved", slots[s].n_kv);
    ki(o, "n_written", out.len);
    k(o, "timings");
    o.push('{');
    kf(o, "save_ms", ((clock() - t0) * 1000.0) as f32);
    o.append("}}");
    respond_json(o);
}

fn slot_restore(s: i64, id: i64, filename: const u8[:]) {
    let t0 = clock();
    var data: u8[>..] = [];
    let path = str(slot_save_path, filename);
    var packed: i32[>..] = [];
    // the memory first, then the tokens: what is read back, or the slot emptied
    fn give_up(why: const u8[:]) {
        forget(s);
        fail(ErrorKind.InvalidRequest, str("Unable to restore slot: ", why));
    }
    if !read_file(path, data) {
        write_stderr(str("llama_state_seq_load_file: failed to open ", path, "\n"));
        give_up("No available space in KV cache or invalid slot save file");
    }
    let nread = context::state_seq_load(c, m, s, data, packed, data.len / 4);
    if nread == 0 { give_up("No available space in KV cache or invalid slot save file"); }
    // server_tokens::deserialize: a list of tokens, or a marked one with its version and media
    var tokens: i32[>..] = [];
    var got: Media[>..] = [];
    let why = tokens_deserialize(packed, tokens, got, s);
    if why.len > 0 { give_up(why); }
    if tokens.len > n_ctx_slot() { give_up("Restored prompt does not fit in the slot context"); }
    if !tokens_valid(tokens, got, s) { give_up("Invalid tokens in slot save file"); }
    drop_checkpoints(s);
    drop_media(s, 0);
    medias.append(got);
    for t, i in tokens { slot_tokens[s * c.n_ctx_seq + i] = t; }
    slots[s].n = tokens.len;
    slots[s].n_kv = tokens.len;
    // the context checkpoints after the state, if they are there and whole
    let n_ckpt = slot_restore_checkpoints(s, data, nread, path);
    let n_dft = slot_restore_draft(s, data, nread + n_ckpt, path);
    var o: u8[>..] = [];
    o.push('{');
    ki(o, "id_slot", id);
    ks(o, "filename", filename);
    ki(o, "n_restored", tokens.len);
    ki(o, "n_read", nread + n_ckpt + n_dft);
    k(o, "timings");
    o.push('{');
    kf(o, "restore_ms", ((clock() - t0) * 1000.0) as f32);
    o.append("}}");
    respond_json(o);
}

fn get_u(data: const u8[:], at: i64&, n: i64, v: i64&) -> bool {
    guard at + n <= data.len else { return false; }
    var x: i64 = 0;
    for i in n { x |= (data[at + i] as i64) << (8 * i); }
    v = x;
    at += n;
    return true;
}

// A llama_pos read as 4 unsigned bytes.
fn i32_of(v: i64) -> i64 { if v >= 0x80000000 { v - 0x100000000 } else { v } }

// load_slot_checkpoints: the bytes read from at, 0 when there is no whole appendix.
// load_slot_draft: the draft context's state after the checkpoints, the bytes it took; the draft
// starts empty unless the file holds one that fits it.
fn slot_restore_draft(s: i64, data: const u8[:], from: i64, path: const u8[:]) -> i64 {
    if has_draft { draft_op(DraftOp.SeqRm, s, -1, -1); }
    var at = from;
    var magic: i64 = 0;
    var version: i64 = 0;
    var n_dft: i64 = 0;
    var n_spec: i64 = 0;
    guard get_u(data, at, 4, magic) && magic == SLOT_DRAFT_MAGIC else { return 0; }
    var ok = get_u(data, at, 4, version) && version == SLOT_DRAFT_VERSION && get_u(data, at, 8, n_dft) && at + n_dft <= data.len;
    let dft_at = at;
    if ok {
        at += n_dft;
        ok = get_u(data, at, 8, n_spec) && at + n_spec <= data.len;
        if ok { at += n_spec; }
    }
    guard ok else {
        log(str("slot load_slot_dr: id  ", s, " | task -1 | invalid draft state in '", path, "' - ignored"));
        return 0;
    }
    let n_read = at - from;
    if n_dft > 0 && (!has_draft || draft_state_set(s, data[dft_at..dft_at + n_dft]) != n_dft) {
        if has_draft { draft_op(DraftOp.SeqRm, s, -1, -1); }
        log(str("slot load_slot_dr: id  ", s, " | task -1 | draft state in '", path, "' does not match the draft context - dropped"));
        return n_read;
    }
    log(str("slot load_slot_dr: id  ", s, " | task -1 | restored the draft state (", mib(n_read), " MiB) from '", path, "'"));
    return n_read;
}

fn slot_restore_checkpoints(s: i64, data: const u8[:], from: i64, path: const u8[:]) -> i64 {
    var at = from;
    var magic: i64 = 0;
    var version: i64 = 0;
    var count: i64 = 0;
    guard get_u(data, at, 4, magic) && magic == SLOT_CKPT_MAGIC else { return 0; }
    guard get_u(data, at, 4, version) && version == SLOT_CKPT_VERSION && get_u(data, at, 4, count) else {
        log(str("slot load_slot_ch: id  ", s, " | task -1 | invalid context checkpoint appendix in '", path, "' - ignored"));
        return 0;
    }
    var first = ckpts.len;
    for _ in count {
        var n_tokens: i64 = 0;
        var pos_min: i64 = 0;
        var pos_max: i64 = 0;
        var n_tgt: i64 = 0;
        var n_dft: i64 = 0;
        var n_spec: i64 = 0;
        let whole = get_u(data, at, 8, n_tokens) && get_u(data, at, 4, pos_min) && get_u(data, at, 4, pos_max) &&
                    get_u(data, at, 8, n_tgt) && at + n_tgt <= data.len;
        var tgt_at = at;
        if whole { at += n_tgt; }
        var spec_at = 0;
        var dft_at = 0;
        if whole && get_u(data, at, 8, n_dft) && at + n_dft <= data.len { dft_at = at; spec_at = at + n_dft; }
        guard whole && spec_at > 0 && get_u(data, spec_at, 8, n_spec) && spec_at + n_spec <= data.len && n_tgt > 0 else {
            while ckpts.len > first { drop_checkpoint(ckpts.len - 1); }
            log(str("slot load_slot_ch: id  ", s, " | task -1 | ", if whole && n_tgt == 0 { "invalid" } else { "truncated" },
                    " context checkpoint appendix in '", path, "' - ignored"));
            return 0;
        }
        at = spec_at + n_spec;
        ckpts.push(Checkpoint { slot: s, task: -1, n_tokens: n_tokens, pos_min: i32_of(pos_min), pos_max: i32_of(pos_max),
                                data: blob_new(data[tgt_at..tgt_at + n_tgt]), dft: blob_new(data[dft_at..dft_at + n_dft]) });
        if ckpts.len - first > n_ctx_checkpoints { drop_checkpoint(first); }
    }
    // the file does not check the draft context: one draft checkpoint test-loaded, and the draft's
    // data dropped from all if it does not fit
    if has_draft && ckpts.len > first && ckpts[ckpts.len - 1].dft.len > 0 {
        var dst: u8[>..] = [];
        blob_get(ckpts[ckpts.len - 1].dft, dst);
        let ok = draft_state_set(s, dst, true) == dst.len;
        draft_op(DraftOp.SeqRm, s, -1, -1);
        if !ok {
            log(str("slot load_slot_ch: id  ", s, " | task -1 | draft context checkpoint data in '", path, "' does not match the draft context - dropped"));
            for k in first..ckpts.len {
                blob_free(ckpts[k].dft);
                ckpts[k].dft = blob_new([]);
            }
        }
    }
    log(str("slot load_slot_ch: id  ", s, " | task -1 | restored ", ckpts.len - first, " context checkpoint(s) from '", path, "'"));
    return at - from;
}

fn slot_erase(s: i64, id: i64) {
    let n = slots[s].n_kv;
    forget(s);
    var o: u8[>..] = [];
    o.push('{');
    ki(o, "id_slot", id);
    ki(o, "n_erased", n);
    o.push('}');
    respond_json(o);
}

//
// the prompt cache in RAM (server_prompt_cache, --cache-ram): the states of
// the prompts slots gave up, each with its tokens and checkpoints, oldest
// first; a later request starts from the one that keeps most of it
//

// Its state is in a CPU buffer of ggml's: the states of models of a few GB
// together outgrow a data stack, which holds at most 2 GB.
// n_system and last_user: where its first and last user messages start, -1 if not known
// dstate: the draft context's (data.drft), empty without one
// lora_at: its LoRA config's scales in cache_loras (prompt.lora)
struct CacheEntry { id: i64, tok_at: i64, tok_len: i64, state: Blob, n_system: i64, last_user: i64, dstate: Blob, lora_at: i64 = 0 }
var cache: CacheEntry[>..] = [];
var cache_tokens = slice_pool<i32> {};
var cache_next_id = 0;
var cache_on = false;               // --cache-ram not 0
var cache_limit_size = 0;           // in bytes, 0 no limit
var cache_limit_tokens = 0;         // the context's cells, 0 no limit
var cache_idle = true;              // --cache-idle-slots
var kv_preempt = true;              // --kv-unified-preempt
var n_slot_release = 0;             // the requests ended, a paused one retries only after this changes
var unified_kv = false;

fn entry_tokens(e: CacheEntry) -> const i32[:] { cache_tokens.items[e.tok_at..e.tok_at + e.tok_len] }
// an entry's checkpoints are kept with the owner -1 - its id
fn entry_owner(e: CacheEntry) -> i64 { -1 - e.id }
fn slot_cached(s: i64) -> const i32[:] { slot_tokens[s * c.n_ctx_seq..s * c.n_ctx_seq + slots[s].n_kv] }

fn ckpts_size(owner: i64) -> i64 {
    var n = 0;
    for ck in ckpts { if ck.slot == owner { n += ck.data.len + ck.dft.len; } }
    return n;
}
fn entry_size(e: CacheEntry) -> i64 { e.state.len + e.dstate.len + ckpts_size(entry_owner(e)) }
fn cache_size() -> i64 {
    var n = 0;
    for e in cache { n += entry_size(e); }
    return n;
}
fn cache_n_tokens() -> i64 {
    var n = 0;
    for e in cache { n += e.tok_len; }
    return n;
}

fn lcp(a: const i32[:], b: const i32[:]) -> i64 {
    var i = 0;
    while i < a.len && i < b.len && a[i] == b[i] { i++; }
    return i;
}

// The tokens entry e shares with toks, whose images are lt's of owner ot.
// Its images are kept with its owner, as its checkpoints are.
fn entry_prefix(e: CacheEntry, toks: const i32[:], lt: const Media[:], ot: i64) -> i64 {
    return media_prefix(entry_tokens(e), medias, entry_owner(e), toks, lt, ot);
}

fn drop_entry(i: i64) {
    let e = cache[i];
    cache_tokens.free_slice(cache_tokens.items[e.tok_at..e.tok_at + e.tok_len]);
    lora_free(e);
    blob_free(e.state);
    blob_free(e.dstate);
    drop_checkpoints(entry_owner(e));
    drop_media(entry_owner(e), 0);
    for j in i..cache.len - 1 { cache[j] = cache[j + 1]; }
    cache.pop();
}

// server_slot::prompt_save and server_prompt_cache::alloc: slot s's tokens,
// state and checkpoints kept, unless the cache has them already or they
// exceed its size; the entries they hold whole go, and the oldest ones
// while there is no room.
fn prompt_save(s: i64) -> bool {
    let toks = slot_cached(s);
    guard toks.len > 0 else { return false; }
    var st: u8[>..] = [];
    context::state_seq_get_data(c, m, s, st);
    var dst: u8[>..] = [];
    draft_state_get(s, dst);
    for e in cache { if entry_prefix(e, toks, medias, s) == toks.len && lora_eq(entry_lora(e), prompt_lora_of(s)) { return false; } }
    let size_new = st.len + dst.len + ckpts_size(s);
    if cache_limit_size > 0 && size_new > cache_limit_size {
        log(str("srv         alloc:  - prompt state size ", mib(size_new), " MiB exceeds cache size limit ", mib(cache_limit_size), " MiB, skipping"));
        return false;
    }
    var i = 0;
    while i < cache.len {
        if entry_prefix(cache[i], toks, medias, s) == cache[i].tok_len && lora_eq(entry_lora(cache[i]), prompt_lora_of(s)) { drop_entry(i); } else { i++; }
    }
    if cache_limit_size > 0 {
        while cache.len > 0 && cache_size() + size_new > cache_limit_size { pop_oldest(); }
    }
    let tr = cache_tokens.alloc_copy(toks);
    let e = CacheEntry { id: cache_next_id, tok_at: cache_tokens.items.range_index(tr), tok_len: toks.len,
                         state: blob_new(st), n_system: slots[s].n_system, last_user: slots[s].last_user,
                         dstate: blob_new(dst), lora_at: lora_keep(prompt_lora_of(s)) };
    cache_next_id++;
    // the slot's checkpoints copied, in their order
    let n_ck = ckpts.len;
    for k in n_ck {
        let ck = ckpts[k];
        guard ck.slot == s else { continue; }
        ckpts.push(Checkpoint { slot: entry_owner(e), task: ck.task, n_tokens: ck.n_tokens, pos_min: ck.pos_min, pos_max: ck.pos_max,
                                data: blob_copy(ck.data), dft: blob_copy(ck.dft) });
    }
    // its images, decoded all of them
    let n_md = medias.len;
    for k in n_md {
        var md = medias[k];
        guard md.slot == s && md.at < toks.len else { continue; }
        md.slot = entry_owner(e);
        medias.push(md);
    }
    cache.push(e);
    return true;
}

// The oldest entry out, to the disk first (pop_oldest).
fn pop_oldest() {
    disk_save(0);
    drop_entry(0);
}

// is_better_match: a quarter at least of a cached prompt kept, and more of
// it and of the new prompt than the best so far.
fn is_better_match(n: i64, f_keep: f32, n_best: i64, f_keep_best: f32) -> bool {
    return f_keep >= 0.25 && f_keep > f_keep_best && n > n_best;
}

// server_prompt_cache::find_better: the entry that keeps more of itself and
// of the new prompt than slot s does, -1 none; lcp the prefix it shares
// with the new prompt and f_keep its fraction of it (slot s's if none).
fn find_better(s: i64, toks_new: const i32[:], lcp_best: i64&, f_keep_best: f32&) -> i64 {
    let have = slot_cached(s);
    let empty = have.len == 0 || lora_should_clear(prompt_lora_of(s), t_lora);
    lcp_best = if empty { 0 } else { media_prefix(have, medias, s, toks_new, t_media, -1) };
    f_keep_best = if empty { -1.0 } else { lcp_best as f32 / have.len };
    var best = -1;
    for e, i in cache {
        guard !lora_should_clear(entry_lora(e), t_lora) else { continue; }
        let l_cur = entry_prefix(e, toks_new, t_media, -1);
        let f_keep_cur: f32 = l_cur as f32 / e.tok_len;
        if is_better_match(l_cur, f_keep_cur, lcp_best, f_keep_best) {
            f_keep_best = f_keep_cur;
            lcp_best = l_cur;
            best = i;
        }
    }
    return best;
}

// server_prompt_cache::has_better: whether prompt_load finds a better
// start than slot s's prompt, in the RAM or among the files known.
fn has_better(s: i64, toks_new: const i32[:]) -> bool {
    var l = 0;
    var f_keep: f32 = -1.0;
    if find_better(s, toks_new, l, f_keep) >= 0 { return true; }
    return disk_on && !lora_should_clear(lora_disk, t_lora) && disk_find(toks_new, l, n_ctx_slot(), f_keep) >= 0;
}

// server_prompt_cache::load: the better entry's state, tokens and
// checkpoints become slot s's, from the disk when a file there is better
// still; false when its state does not load.
fn prompt_load(s: i64, toks_new: const i32[:]) -> bool {
    var l = 0;
    var f_keep: f32 = -1.0;
    var i = find_better(s, toks_new, l, f_keep);
    if disk_on && !lora_should_clear(lora_disk, t_lora) && disk_load(toks_new, l, n_ctx_slot(), f_keep) { i = cache.len - 1; }
    guard i >= 0 else { return true; }
    let e = cache[i];
    // a file saved with a draft context or without one, the other way round now
    if (e.dstate.len > 0) != has_draft {
        log("srv          load: cached prompt does not match the draft context, skipping");
        drop_entry(i);
        return true;
    }
    var st: u8[>..] = [];
    blob_get(e.state, st);
    if context::state_seq_set_data(c, m, s, st) != e.state.len {
        log(str("srv          load: failed to restore state with size ", e.state.len));
        return false;
    }
    if has_draft {
        var dst: u8[>..] = [];
        blob_get(e.dstate, dst);
        if draft_state_set(s, dst) != e.dstate.len {
            log(str("srv          load: failed to restore state with size ", e.dstate.len));
            return false;
        }
    }
    drop_checkpoints(s);
    drop_media(s, 0);
    for t, k in entry_tokens(e) { slot_tokens[s * c.n_ctx_seq + k] = t; }
    slots[s].n = e.tok_len;
    slots[s].n_kv = e.tok_len;
    for v, k in entry_lora(e) { slot_prompt_lora[s * n_lora() + k] = v; }
    for k in ckpts.len { if ckpts[k].slot == entry_owner(e) { ckpts[k].slot = s; } }
    for k in medias.len { if medias[k].slot == entry_owner(e) { medias[k].slot = s; } }
    drop_entry(i);
    return true;
}

// server_prompt_cache::update: the oldest entries out while the cache is
// over its size, then over its tokens (grown to what its size would hold
// at its bytes per token).
fn cache_update() {
    if cache_limit_size > 0 {
        while cache.len > 0 && cache_size() > cache_limit_size { pop_oldest(); }
    }
    let per_token: f32 = max(1.0, cache_size() as f32 / max(1, cache_n_tokens()));
    let limit_cur = if cache_limit_size > 0 { max(cache_limit_tokens, (cache_limit_size / per_token) as! i64) } else { cache_limit_tokens };
    if cache_limit_tokens > 0 {
        while cache.len > 0 && cache_n_tokens() > limit_cur { pop_oldest(); }
    }
}

// update_prompt_cache: slot s's prompt kept, and a better one for the
// request's tokens taken; failing that, the slot emptied (with a unified
// cache, once more after the idle slots free their cells).
fn update_prompt_cache(s: i64, toks: const i32[:]) {
    prompt_save(s);
    if !prompt_load(s, toks) {
        forget(s);
        if unified_kv && cache_idle {
            cache_idle_slots(s);
            if !prompt_load(s, toks) { forget(s); }
        }
    }
    cache_update();
}

// cache_idle_slots: the slots at rest but keep kept in the cache; with a
// unified KV cache, emptied too.
fn cache_idle_slots(keep: i64) {
    guard cache_on && cache_idle else { return; }
    for s in slots.len {
        guard s != keep && !slots[s].busy else { continue; }
        if prompt_save(s) { cache_update(); }
        if unified_kv { forget(s); }
    }
}

//
// the prompt cache on disk (server_prompt_cache_disk, --cache-disk): the
// prompts the RAM cache drops, one file each in a flat directory, named
// {compat}-{prompt hash}.cache, that holds a header, the tokens, the
// state, the draft's (none here) and the checkpoints. Several servers can
// share the directory: each operation holds a lock on it.
//

// tok_len 0: a file of another compat id, or one that cannot be read; it
// still counts towards the size limit
// mid: the owner of its images in disk_media
struct DiskEntry { name: u8[..64], size: i64, t_used: i64, tok_at: i64, tok_len: i64, mid: i64 = -1 }
var disk_on = false;
var disk_dir: u8[>..] = [];
var disk_compat: u8[>..] = [];        // 16 hex digits, other when the states saved can no longer be used
var disk_limit = 0;                   // in bytes, 0 no limit
var disk_min_tokens = 0;              // shorter prompts are not saved, nor a file read to gain fewer
var disk_entries: DiskEntry[>..] = [];    // the files at the last operation, oldest first
var disk_tokens = slice_pool<i32> {};
var disk_media: Media[>..] = [];
var disk_next_mid = 0;
let FILE_TIME_MIN: i64 = -9223372036854775807 - 1;   // file_time_type::min()
var disk_dir_mtime = FILE_TIME_MIN;

let DISK_MAGIC = 0x48434143;          // "CACH"
let DISK_VERSION = 2;
let DISK_HEADER_SIZE = 56;
let DISK_CKPT_HEADER_SIZE = 40;

fn disk_path(name: const u8[:]) -> u8[>..] { str(disk_dir, "/", name) }
fn disk_toks(e: DiskEntry) -> const i32[:] { disk_tokens.items[e.tok_at..e.tok_at + e.tok_len] }

// An entry's tokens kept, its images (those of ml of owner o) with them.
fn disk_keep_tokens(e: DiskEntry&, toks: const i32[:], ml: const Media[:], o: i64) {
    let tr = disk_tokens.alloc_copy(toks);
    e.tok_at = disk_tokens.items.range_index(tr);
    e.tok_len = toks.len;
    e.mid = disk_next_mid;
    disk_next_mid++;
    for md in ml {
        guard md.slot == o else { continue; }
        var x = md;
        x.slot = e.mid;
        disk_media.push(x);
    }
}

// And forgotten.
fn disk_free_tokens(e: DiskEntry) {
    guard e.tok_len > 0 else { return; }
    disk_tokens.free_slice(disk_tokens.items[e.tok_at..e.tok_at + e.tok_len]);
    var j = 0;
    for i in disk_media.len {
        let md = disk_media[i];
        guard md.slot != e.mid else { continue; }
        disk_media[j] = md;
        j++;
    }
    while disk_media.len > j { disk_media.pop(); }
}
fn disk_size() -> i64 {
    var n = 0;
    for e in disk_entries { n += e.size; }
    return n;
}
fn mib(n: i64) -> u8[>..] {
    var o: u8[>..] = [];
    format_flt(o, n / (1024.0 * 1024.0), 3);
    return o;
}

fn is_hex(ch: u8) -> bool { (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') }
// [0-9a-f]{16}-[0-9a-f]{32}\.cache, of any compat id
fn is_disk_name(n: const u8[:]) -> bool {
    guard n.len == 55 && n[16] == '-' && n[49..] == ".cache" else { return false; }
    for ch0, i in n[..49] { if i != 16 && !is_hex(ch0) { return false; } }
    return true;
}

// server_tokens::get_hash: the SHA-256 of the count, the tokens, then each
// image's start, tokens and id (those of ml of owner o)
fn disk_name_of(toks: const i32[:], ml: const Media[:], o: i64) -> u8[>..] {
    var b: u8[>..] = [];
    put_u(b, toks.len, 8);
    for t in toks { put_u(b, t, 4); }
    var i = 0;
    while i < toks.len {
        let j = if toks[i] == vocab::TOKEN_NULL { media_at(ml, o, i) } else { -1 };
        if j < 0 {
            i++;
            continue;
        }
        put_u(b, i, 8);
        put_u(b, ml[j].n, 8);
        put_u(b, ml[j].id.len, 8);
        b.append(ml[j].id);
        i += ml[j].n;
    }
    var h: u8[..32] = [];
    h.resize(32, 0);
    mtmd::c_sha256(b, h);
    let hex = "0123456789abcdef";
    var o: u8[>..] = [];
    o.append(disk_compat);
    o.push('-');
    // half of the hash is enough for a file name
    for x in h[..16] {
        o.push(hex[x >> 4]);
        o.push(hex[x & 0xf]);
    }
    o.append(".cache");
    return o;
}


fn get_u(data: const u8[:], at: i64, n: i64) -> i64 {
    var x: i64 = 0;
    for i in n { x |= (data[at + i] as i64) << (8 * i); }
    return x;
}

struct DiskHeader { n_tokens: i64, n_checkpoints: i64, size_tokens: i64, size_main: i64, size_drft: i64, size_checkpoints: i64 }

fn consume(rem: i64&, n: i64) -> bool {
    guard n >= 0 && n <= rem else { return false; }
    rem -= n;
    return true;
}

// read_header: the header, the tokens and their images (of owner -1) of
// file f, which is size bytes and named name, into h, toks and dm: 0 if
// read, 1 if it cannot be read (kept), 2 if it is not a cache file
// (removed); the reason in disk_why
var disk_why: u8[>..] = [];
fn disk_read_header(f: u64, size: i64, name: const u8[:], h: DiskHeader&, toks: i32[>..]&, dm: Media[>..]&) -> i64 {
    disk_why.clear();
    fn bad(why: const u8[:]) -> i64 {
        disk_why.append(why);
        return 2;
    }
    if f == 0 {
        disk_why.append("cannot read cache file: iostream error");
        return 1;
    }
    var hb: u8[>..] = [];
    hb.resize(DISK_HEADER_SIZE, 0);
    guard platform::file_read(f, 0, hb) else { return bad("unexpected end of file"); }
    if get_u(hb, 0, 4) != DISK_MAGIC || get_u(hb, 4, 4) != DISK_VERSION { return bad("unsupported file version"); }
    h = DiskHeader { n_tokens: get_u(hb, 8, 8), n_checkpoints: get_u(hb, 16, 8), size_tokens: get_u(hb, 24, 8),
                     size_main: get_u(hb, 32, 8), size_drft: get_u(hb, 40, 8), size_checkpoints: get_u(hb, 48, 8) };
    var rem = size;
    guard consume(rem, DISK_HEADER_SIZE) && consume(rem, h.size_tokens) && consume(rem, h.size_main) &&
          consume(rem, h.size_drft) else { return bad("invalid cache file size"); }
    if h.size_tokens % 4 != 0 || h.size_checkpoints != rem || h.n_checkpoints < 0 || h.n_checkpoints > rem / DISK_CKPT_HEADER_SIZE {
        return bad("invalid header");
    }
    var tb: u8[>..] = [];
    tb.resize(h.size_tokens, 0);
    guard platform::file_read(f, DISK_HEADER_SIZE, tb) else { return bad("unexpected end of file"); }
    var packed: i32[>..] = [];
    for i in h.size_tokens / 4 { packed.push(get_u(tb, 4 * i, 4) as! i32); }
    let why = tokens_deserialize(packed, toks, dm, -1);
    if why.len > 0 { return bad(why); }
    if toks.len != h.n_tokens || disk_name_of(toks, dm, -1) != name { return bad("the tokens do not match the file name"); }
    return 0;
}

// refresh: the directory read again, the lock held; the tokens of a file
// known by its name and size kept, not read again
fn disk_refresh() {
    var known = copy(disk_entries);
    disk_entries.clear();
    var listing: u8[>..] = [];
    list_dir(disk_dir, listing);
    var start = 0;
    for ch0, k in listing {
        guard ch0 == '\n' else { continue; }
        let name = listing[start..k];
        start = k + 1;
        // a file is written under the lock, so this one was left by a server that was killed
        if name.len == 59 && name[55..] == ".tmp" && is_disk_name(name[..55]) {
            delete_file(disk_path(name));
            continue;
        }
        guard is_disk_name(name) else { continue; }
        let path = disk_path(name);
        let size = platform::file_size(path);
        guard size >= 0 else { continue; }
        var e = DiskEntry { size: size, t_used: platform::file_mtime(path), .. };
        e.name.append(name);
        if name[..16] == disk_compat {
            var j = 0;
            while j < known.len && !(known[j].name == name && known[j].size == size) { j++; }
            if j < known.len && known[j].tok_len > 0 {
                e.tok_at = known[j].tok_at;
                e.tok_len = known[j].tok_len;
                e.mid = known[j].mid;
                known[j].tok_len = 0;
            } else {
                let f = platform::file_open(path, "rb");
                var h = DiskHeader { .. };
                var toks: i32[>..] = [];
                var dm: Media[>..] = [];
                let r = disk_read_header(f, size, name, h, toks, dm);
                if f != 0 { platform::file_close(f); }
                if r == 1 {
                    log(str("srv       refresh: skipping '", name, "': ", disk_why));
                } else if r == 2 {
                    log(str("srv       refresh: removing '", name, "': ", disk_why));
                    delete_file(path);
                    continue;
                } else if r == 0 {
                    disk_keep_tokens(e, toks, dm, -1);
                }
            }
        }
        disk_entries.push(e);
    }
    for e in known { disk_free_tokens(e); }
    // oldest first, a stable sort
    for i in 1..disk_entries.len {
        let e = disk_entries[i];
        var j = i;
        while j > 0 && disk_entries[j - 1].t_used > e.t_used {
            disk_entries[j] = disk_entries[j - 1];
            j--;
        }
        disk_entries[j] = e;
    }
    disk_dir_mtime = platform::file_mtime(disk_dir);
}

fn disk_remove(i: i64) {
    let e = disk_entries[i];
    delete_file(disk_path(e.name));
    disk_free_tokens(e);
    for j in i..disk_entries.len - 1 { disk_entries[j] = disk_entries[j + 1]; }
    disk_entries.pop();
}

// touch: the entry marked as the most recently used one
fn disk_touch(i: i64) {
    var e = disk_entries[i];
    e.t_used = platform::file_clock_now();
    platform::file_set_mtime(disk_path(e.name), e.t_used);
    for j in i..disk_entries.len - 1 { disk_entries[j] = disk_entries[j + 1]; }
    disk_entries[disk_entries.len - 1] = e;
}

fn disk_lock() -> i64 {
    let path = disk_path(".lock");
    let fd = platform::lock_acquire(path);
    if fd == -1 { log(str("try_lock: cannot open lock file: ", path)); }
    if fd == -2 { log("try_lock: file locking failed"); }
    return fd;
}

// The server's start: the files the directory holds.
fn disk_open() {
    let fd = disk_lock();
    guard fd >= 0 else { return; }
    disk_refresh();
    platform::lock_release(fd);
    var n_usable = 0;
    for e in disk_entries { if e.tok_len > 0 { n_usable++; } }
    log(str("srv  server_promp: disk prompt cache '", disk_dir, "': ", n_usable, " prompts, ", disk_entries.len - n_usable,
            " other files, ", mib(disk_size()), " MiB (limit: ", mib(disk_limit), " MiB)"));
}

// select_checkpoints: those of the entry's last request, and the newest
// at or before the start of its first and of its last user message; all of
// them if they were not made by a request (loaded from a file).
fn disk_checkpoints(owner: i64, n_system: i64, last_user: i64, out: i64[>..]&) {
    var last = -1;
    for ck, k in ckpts { if ck.slot == owner { last = k; } }
    guard last >= 0 else { return; }
    let task = ckpts[last].task;
    var ck_system = -1;
    var ck_user = -1;
    for ck, k in ckpts {
        guard ck.slot == owner else { continue; }
        if ck.n_tokens <= n_system { ck_system = k; }
        if ck.n_tokens <= last_user { ck_user = k; }
    }
    for ck, k in ckpts {
        guard ck.slot == owner else { continue; }
        if task == -1 || ck.task == task || k == ck_system || k == ck_user { out.push(k); }
    }
}

// server_prompt_cache_disk::save: RAM entry i's prompt to a file, unless
// it is short or the file would exceed the limit; the files of prompts it
// starts with go, and the oldest while there is no room.
fn disk_save(i: i64) {
    guard disk_on else { return; }
    let e = cache[i];
    let toks = entry_tokens(e);
    guard toks.len > 0 && e.state.len > 0 else { return; }
    guard lora_eq(entry_lora(e), lora_disk) else { disk_stats.n_skips_lora++; return; }
    guard toks.len >= disk_min_tokens else { disk_stats.n_skips_min_tokens++; return; }
    let t0 = now_us();
    var cks: i64[>..] = [];
    disk_checkpoints(entry_owner(e), e.n_system, e.last_user, cks);
    let name = disk_name_of(toks, medias, entry_owner(e));
    var td: u8[>..] = [];
    tokens_serialize(toks, medias, entry_owner(e), td);
    var size_cks = 0;
    for k in cks { size_cks += DISK_CKPT_HEADER_SIZE + ckpts[k].data.len + ckpts[k].dft.len; }
    let size_file = DISK_HEADER_SIZE + td.len + e.state.len + e.dstate.len + size_cks;
    if disk_limit > 0 && size_file > disk_limit {
        disk_stats.n_skips_quota++;
        log(str("srv          save:  - prompt size ", mib(size_file), " MiB exceeds disk cache size limit ", mib(disk_limit), " MiB, skipping"));
        return;
    }
    let fd = disk_lock();
    guard fd >= 0 else { return; }
    disk_refresh();
    for d, j in disk_entries {
        if d.name == name {
            disk_touch(j);
            platform::lock_release(fd);
            return;
        }
    }
    let path = disk_path(name);
    let path_tmp = str(path, ".tmp");
    let f = platform::file_open(path_tmp, "wb");
    var ok = f != 0;
    if ok {
        var hb: u8[>..] = [];
        put_u(hb, DISK_MAGIC, 4);
        put_u(hb, DISK_VERSION, 4);
        put_u(hb, toks.len, 8);
        put_u(hb, cks.len, 8);
        put_u(hb, td.len, 8);
        put_u(hb, e.state.len, 8);
        put_u(hb, e.dstate.len, 8);
        put_u(hb, size_cks, 8);
        ok = platform::file_write(f, hb) && platform::file_write(f, td);
        if ok {
            var st: u8[>..] = [];
            blob_get(e.state, st);
            ok = platform::file_write(f, st);
        }
        if ok && e.dstate.len > 0 {
            var dst: u8[>..] = [];
            blob_get(e.dstate, dst);
            ok = platform::file_write(f, dst);
        }
        for k in cks {
            guard ok else { break; }
            let ck = ckpts[k];
            var cb: u8[>..] = [];
            put_u(cb, ck.n_tokens, 8);
            put_u(cb, ck.pos_min, 4);
            put_u(cb, ck.pos_max, 4);
            put_u(cb, ck.data.len, 8);
            put_u(cb, ck.dft.len, 8);
            put_u(cb, 0, 8);
            blob_get(ck.data, cb);
            blob_get(ck.dft, cb);
            ok = platform::file_write(f, cb);
        }
        platform::file_close(f);
    }
    if !ok {
        log(str("srv          save: failed to write '", path_tmp, "'"));
        delete_file(path_tmp);
        platform::lock_release(fd);
        return;
    }
    // a reader never sees a half written file
    if !rename_file(path_tmp, path) {
        log(str("srv          save: failed to rename '", path_tmp, "'"));
        delete_file(path_tmp);
        platform::lock_release(fd);
        return;
    }
    var d = DiskEntry { size: size_file, t_used: platform::file_mtime(path), .. };
    d.name.append(name);
    disk_keep_tokens(d, toks, medias, entry_owner(e));
    var j = 0;
    while j < disk_entries.len {
        let dj = disk_entries[j];
        let n_cur = dj.tok_len;
        if 0 < n_cur && n_cur < toks.len && media_prefix(toks, medias, entry_owner(e), disk_toks(dj), disk_media, dj.mid) == n_cur {
            disk_remove(j);
        } else {
            j++;
        }
    }
    if disk_limit > 0 {
        while disk_entries.len > 0 && disk_size() > disk_limit - size_file { disk_remove(0); disk_stats.n_evictions++; }
    }
    disk_entries.push(d);
    disk_stats.n_saves++;
    disk_stats.size_saved += size_file;
    disk_stats.t_save += now_us() - t0;
    disk_dir_mtime = platform::file_mtime(disk_dir);
    log(str("srv          save: saved prompt with ", toks.len, " tokens to disk, ", mib(size_file), " MiB, '", name, "'"));
    platform::lock_release(fd);
}

// find: among the files known, the one that shares the longest prefix with
// toks, over n_prefix_min + min_tokens tokens and a larger fraction of
// itself than f_keep_min (a quarter at least); -1 none. No file is read.
fn disk_find(toks: const i32[:], n_prefix_min: i64, n_tokens_max: i64, f_keep_min: f32) -> i64 {
    var best = -1;
    var n_prefix_best = n_prefix_min + disk_min_tokens;
    for e, i in disk_entries {
        guard e.tok_len > 0 && e.tok_len <= n_tokens_max else { continue; }
        let n_prefix = media_prefix(toks, t_media, -1, disk_toks(e), disk_media, e.mid);
        if is_better_match(n_prefix, n_prefix as f32 / e.tok_len, n_prefix_best, f_keep_min) {
            n_prefix_best = n_prefix;
            best = i;
        }
    }
    return best;
}

// load: the file disk_find picks, after the directory is read again (when
// it changed, if none did), into a new RAM entry; false if none or it
// cannot be read.
fn disk_load(toks: const i32[:], n_prefix_min: i64, n_tokens_max: i64, f_keep_min: f32) -> bool {
    if disk_find(toks, n_prefix_min, n_tokens_max, f_keep_min) < 0 {
        let t = platform::file_mtime(disk_dir);
        if t == disk_dir_mtime && t != FILE_TIME_MIN { return false; }
    }
    let fd = disk_lock();
    guard fd >= 0 else { return false; }
    disk_refresh();
    let i = disk_find(toks, n_prefix_min, n_tokens_max, f_keep_min);
    let ok = i >= 0 && disk_read(i);
    platform::lock_release(fd);
    return ok;
}

// a checkpoint read from a file: its data at at..at + len of the bytes read
struct DiskCk { n_tokens: i64, pos_min: i64, pos_max: i64, at: i64, len: i64, dft_len: i64 }

// read: entry i's file into a new RAM entry, its checkpoints too
fn disk_read(i: i64) -> bool {
    let t0 = now_us();
    let d = disk_entries[i];
    let name: u8[..64] = d.name;
    let path = disk_path(name);
    let f = platform::file_open(path, "rb");
    var h = DiskHeader { .. };
    var toks: i32[>..] = [];
    var dm: Media[>..] = [];
    var r = disk_read_header(f, d.size, name, h, toks, dm);
    var st: u8[>..] = [];
    var dst: u8[>..] = [];      // the draft context's state
    var cks: DiskCk[>..] = [];
    var data: u8[>..] = [];
    if r == 0 {
        var at = DISK_HEADER_SIZE + h.size_tokens;
        st.resize(h.size_main, 0);
        if !platform::file_read(f, at, st) { r = 2; disk_why.append("unexpected end of file"); }
        at += h.size_main;
        dst.resize(h.size_drft, 0);
        if r == 0 && !platform::file_read(f, at, dst) { r = 2; disk_why.append("unexpected end of file"); }
        at += h.size_drft;
        var rem = h.size_checkpoints;
        for _ in h.n_checkpoints {
            guard r == 0 else { break; }
            var cb: u8[>..] = [];
            cb.resize(DISK_CKPT_HEADER_SIZE, 0);
            guard consume(rem, DISK_CKPT_HEADER_SIZE) else { r = 2; disk_why.append("invalid cache file size"); break; }
            guard platform::file_read(f, at, cb) else { r = 2; disk_why.append("unexpected end of file"); break; }
            at += DISK_CKPT_HEADER_SIZE;
            let n_tgt = get_u(cb, 16, 8);
            let n_dft = get_u(cb, 24, 8);
            let n_spec = get_u(cb, 32, 8);
            guard consume(rem, n_tgt) && consume(rem, n_dft) && consume(rem, n_spec) else { r = 2; disk_why.append("invalid cache file size"); break; }
            let from = data.len;
            data.resize(from + n_tgt + n_dft, 0);
            guard platform::file_read(f, at, data[from..]) else { r = 2; disk_why.append("unexpected end of file"); break; }
            at += n_tgt + n_dft + n_spec;
            var pmin = get_u(cb, 8, 4);
            var pmax = get_u(cb, 12, 4);
            if pmin >= 0x80000000 { pmin -= 0x100000000; }
            if pmax >= 0x80000000 { pmax -= 0x100000000; }
            cks.push(DiskCk { n_tokens: get_u(cb, 0, 8), pos_min: pmin, pos_max: pmax, at: from, len: n_tgt, dft_len: n_dft });
        }
        if r == 0 && rem != 0 { r = 2; disk_why.append("invalid checkpoint size"); }
    }
    if f != 0 { platform::file_close(f); }
    if r == 1 {
        log(str("srv          read: skipping '", name, "': ", disk_why));
        return false;
    }
    if r == 2 {
        log(str("srv          read: removing '", name, "': ", disk_why));
        disk_remove(i);
        return false;
    }
    log(str("srv          read: loaded prompt with ", toks.len, " tokens from disk, ", mib(d.size), " MiB, '", name, "'"));
    disk_stats.n_loads++;
    disk_stats.size_loaded += d.size;
    disk_stats.t_load += now_us() - t0;
    disk_touch(i);
    let tr = cache_tokens.alloc_copy(toks);
    let e = CacheEntry { id: cache_next_id, tok_at: cache_tokens.items.range_index(tr), tok_len: toks.len,
                         state: blob_new(st), n_system: -1, last_user: -1, dstate: blob_new(dst), lora_at: lora_keep(lora_disk) };
    cache_next_id++;
    for ck in cks {
        ckpts.push(Checkpoint { slot: entry_owner(e), task: -1, n_tokens: ck.n_tokens, pos_min: ck.pos_min, pos_max: ck.pos_max,
                                data: blob_new(data[ck.at..ck.at + ck.len]), dft: blob_new(data[ck.at + ck.len..ck.at + ck.len + ck.dft_len]) });
    }
    for md in dm {
        var x = md;
        x.slot = entry_owner(e);
        medias.push(x);
    }
    cache.push(e);
    return true;
}

// server_prompt_cache_disk_compat: the hash of what makes a saved state
// unusable when it changes: the context's (llama_state_seq_compat_id), the
// model's file and the mmproj's, known by their path, size and time; no
// draft, adapters or control vectors here.
fn disk_compat_of() -> u8[>..] {
    var b: u8[>..] = [];
    fn add_str(v: const u8[:]) {
        put_u(b, v.len, 8);
        b.append(v);
    }
    fn add_file(path: const u8[:]) {
        add_str(path);
        put_u(b, if path.len == 0 { 0 } else { platform::file_size(path) }, 8);
        put_u(b, if path.len == 0 { 0 } else { platform::file_mtime(path) }, 8);
    }
    let id = context::state_seq_compat_id(c, m);
    for k in 8 { b.push(((id >> (8 * k)) & 0xff) as! u8); }
    add_file(model_path);
    add_file(mmproj_path);
    add_file(arg::spec.draft_model);
    // the draft context's id, and the speculative types
    b.push(if has_draft { 1 } else { 0 });
    if has_draft {
        let did = draft_op(DraftOp.CompatId, 0).data[0];
        for k in 8 { b.push(((did >> (8 * k)) & 0xff) as! u8); }
        put_u(b, arg::spec.types.len, 8);
        for t in arg::spec.types { put_u(b, speculative::type_number(t), 4); }
    }
    // the LoRA adapters' files and scales (those of the start)
    var start = 0;
    var k = 0;
    for ch, i in arg::params.lora_paths {
        guard ch == 0 else { continue; }
        add_file(arg::params.lora_paths[start..i]);
        put_u(b, binary::bits_of_f32(arg::params.lora_scales[k]), 4);
        start = i + 1;
        k++;
    }
    // the control vectors' files and strengths, then their layer range
    start = 0;
    k = 0;
    for ch, i in arg::params.control_vectors {
        guard ch == 0 else { continue; }
        add_file(arg::params.control_vectors[start..i]);
        put_u(b, binary::bits_of_f32(arg::params.control_strengths[k]) as i64, 4);
        start = i + 1;
        k++;
    }
    put_u(b, arg::params.control_vector_layer_start, 4);
    put_u(b, arg::params.control_vector_layer_end, 4);
    b.push(if arg::params.swa_full { 1 } else { 0 });
    var h: u8[..32] = [];
    h.resize(32, 0);
    mtmd::c_sha256(b, h);
    let hex = "0123456789abcdef";
    var o: u8[>..] = [];
    for x in h[..8] {
        o.push(hex[x >> 4]);
        o.push(hex[x & 0xf]);
    }
    return o;
}

// flush_prompt_cache: the prompts kept for the next start, the idle
// slots' included (server_prompt_cache::flush_to_disk).
fn flush_prompt_cache() {
    guard disk_on else { return; }
    for s in slots.len { if !slots[s].busy { prompt_save(s); } }
    for i in cache.len { disk_save(i); }
}

fn route_props() {
    if sleeping { respond_json(cached_props); return; }
    var o: u8[>..] = [];
    props_json(o, false);
    respond_json(o);
}

// get_res_props
fn props_json(o: u8[>..]&, asleep: bool) {
    reset_task(ResponseKind.None);
    t_reasoning_format = chat_render::ReasoningFormat.None;
    o.push('{');
    k(o, "default_generation_settings");
    o.push('{');
    k(o, "params");
    params_json(o, true);
    ki(o, "n_ctx", n_ctx_slot());
    o.push('}');
    ki(o, "total_slots", slots.len);
    ks(o, "model_alias", model_name);
    ks(o, "model_ftype", ftype_name);
    ks(o, "model_path", model_path);
    kraw(o, "modalities", str("{\"vision\":", if mm_vision() { "true" } else { "false" }, ",\"video\":false,\"audio\":",
                              if mtmd::has_audio || tts_audio_in { "true" } else { "false" }, "}"));
    ks(o, "media_marker", media_marker);
    kb(o, "endpoint_slots", arg::params.endpoint_slots);
    kb(o, "endpoint_props", arg::params.endpoint_props);
    kb(o, "endpoint_metrics", arg::params.endpoint_metrics);
    kb(o, "ui", static_dir.len > 0);
    kraw(o, "ui_settings", "{}");
    ks(o, "chat_template", tmpl_src);
    k(o, "chat_template_caps");
    caps_json(o);
    ks(o, "bos_token", bos_text);
    ks(o, "eos_token", eos_text);
    ks(o, "build_info", BUILD_INFO);
    kb(o, "is_sleeping", asleep);
    kb(o, "cors_proxy_enabled", false);
    // the generator's predefined voices, the default first
    if tts_n_voices() > 0 {
        k(o, "voices");
        o.push('[');
        for i in tts_n_voices() { es(o, tts_voice_name(i)); }
        o.push(']');
    }
    if use_jinja && tmpl_tool_src.len > 0 { ks(o, "chat_template_tool_use", tmpl_tool_src); }
    o.push('}');
}

// common_chat_templates_get_caps: the caps' map (sorted by name) and the effort levels.
fn caps_json(o: u8[>..]&) {
    let caps = if ts.has_tool_use { ts.tool_use.caps } else { ts.main.caps };
    o.push('{');
    kb(o, "supports_object_arguments", caps.supports_object_arguments);
    kb(o, "supports_parallel_tool_calls", caps.supports_parallel_tool_calls);
    kb(o, "supports_preserve_reasoning", caps.supports_preserve_reasoning);
    kb(o, "supports_reasoning_effort", caps.supports_reasoning_effort);
    kb(o, "supports_string_content", caps.supports_string_content);
    kb(o, "supports_system_role", caps.supports_system_role);
    kb(o, "supports_tool_calls", caps.supports_tool_calls);
    kb(o, "supports_tools", caps.supports_tools);
    kb(o, "supports_typed_content", caps.supports_typed_content);
    k(o, "reasoning_effort_levels");
    o.push('[');
    for lv in caps.reasoning_effort_levels { es(o, jinja::effort_name(lv)); }
    o.push(']');
    k(o, "reasoning_effort_rejected");
    o.push('[');
    for lv in caps.reasoning_effort_rejected { es(o, jinja::effort_name(lv)); }
    o.push(']');
    o.push('}');
}

fn route_models() {
    if sleeping { respond_json(cached_models); return; }
    var o: u8[>..] = [];
    models_json(o);
    respond_json(o);
}

// get_res_models
fn models_json(o: u8[>..]&) {
    o.push('{');
    k(o, "models");
    o.append("[{");
    ks(o, "name", model_name);
    ks(o, "model", model_name);
    ks(o, "modified_at", "");
    ks(o, "size", "");
    ks(o, "digest", "");
    ks(o, "type", "model");
    ks(o, "description", "");
    kraw(o, "tags", "[\"\"]");
    kraw(o, "capabilities", if mm { "[\"completion\",\"multimodal\"]" } else { "[\"completion\"]" });
    ks(o, "parameters", "");
    kraw(o, "details", "{\"parent_model\":\"\",\"format\":\"gguf\",\"family\":\"\",\"families\":[\"\"],\"parameter_size\":\"\",\"quantization_level\":\"\"}");
    o.append("}]");
    ks(o, "object", "list");
    k(o, "data");
    o.push('[');
    model_info(o);
    o.append("]}");
}

// get_res_model_info: the model's entry of /v1/models, which a child gives
// the router when it is ready.
fn model_info(o: u8[>..]&) {
    o.push('{');
    ks(o, "id", model_name);
    // model_aliases: every --alias (a set), or the model's name without one
    k(o, "aliases");
    o.push('[');
    if arg::params.model_alias.len > 0 {
        each_split(arg::params.model_alias, 0) { if it.len > 0 { es(o, it); } };
    } else {
        es(o, model_name);
    }
    o.push(']');
    k(o, "tags");
    o.push('[');
    each_split(arg::params.model_tags, 0) { if it.len > 0 { es(o, it); } };
    o.push(']');
    ks(o, "object", "model");
    kraw(o, "architecture", str("{\"input_modalities\":[\"text\"", if mm_vision() { ",\"image\"" } else { "" },
                                if mtmd::has_audio || tts_audio_in { ",\"audio\"" } else { "" }, "],\"output_modalities\":",
                                output_modalities("none", tts_chat, tts_kind != TtsKind.None), "}"));
    ki(o, "created", unix_time());
    ks(o, "owned_by", "llamacpp");
    k(o, "meta");
    o.push('{');
    ki(o, "vocab_type", vocab::type_number(vocab::vtype));
    ki(o, "n_vocab", vocab::n_tokens());
    ki(o, "n_ctx", n_ctx_slot());
    ki(o, "n_ctx_train", m.hp.n_ctx_train);
    ki(o, "n_embd", m.hp.n_embd);
    ki(o, "n_params", n_params);
    ki(o, "size", model_size);
    ks(o, "ftype", ftype_name);
    o.push('}');
    o.push('}');
}

fn route_tokenize() {
    let body = body_json();
    var o: u8[>..] = [];
    o.append("{\"tokens\":[");
    let content = jdoc::get(body, "content");
    if content >= 0 {
        var tokens: i32[>..] = [];
        tokenize_mixed(content, jdoc::get_bool(body, "add_special", false), jdoc::get_bool(body, "parse_special", true), tokens);
        let with_pieces = jdoc::get_bool(body, "with_pieces", false);
        for t in tokens {
            if !with_pieces { ei(o, t); continue; }
            sep(o);
            o.push('{');
            ki(o, "id", t);
            let p = piece(t, true);
            k(o, "piece");
            if utf8::valid(p) { jdoc::put_str(o, p); }
            else {
                o.push('[');
                for b in p { ei(o, b); }
                o.push(']');
            }
            o.push('}');
        }
    }
    o.append("]}");
    respond_json(o);
}

fn route_detokenize() {
    let body = body_json();
    var content: u8[>..] = [];
    let tv = jdoc::get(body, "tokens");
    if tv >= 0 {
        var tokens: i32[>..] = [];
        for i in jdoc::len(tv) { tokens.push(jdoc::int_of(jdoc::at(tv, i)) as! i32); }
        for t in tokens {
            // llama_vocab's token_get_attr, which checks with .at()
            if t < 0 || t >= vocab::n_tokens() {
                fail(ErrorKind.Server, str("vector::_M_range_check: __n (which is ", t as! u64, ") >= this->size() (which is ", vocab::n_tokens(), ")"));
            }
            content.append(piece(t, true));
        }
    }
    var o: u8[>..] = [];
    o.push('{');
    ks(o, "content", content);
    o.push('}');
    respond_json(o);
}

fn route_apply_template() {
    let body = body_json();
    var prompt: u8[>..] = [];
    chat_prompt(body, prompt);
    var o: u8[>..] = [];
    o.push('{');
    ks(o, "prompt", prompt);
    o.push('}');
    respond_json(o);
}

fn route_completion(res_type: ResponseKind) {
    let body = body_json();
    reset_task(res_type);
    if res_type == ResponseKind.OaiCmpl {
        guard jdoc::contains(body, "prompt") else { fail(ErrorKind.InvalidRequest, "\"prompt\" is required"); }
        if jdoc::get_bool(body, "echo", false) { fail(ErrorKind.InvalidRequest, "Only no echo is supported"); }
        if jdoc::contains(body, "best_of") { fail(ErrorKind.InvalidRequest, "Unsupported param: best_of"); }
        if jdoc::contains(body, "suffix") { fail(ErrorKind.InvalidRequest, "Unsupported param: suffix"); }
    }
    no_chat_check();
    let pv = jdoc::get(body, "prompt");
    guard pv >= 0 else { fail(ErrorKind.InvalidRequest, "[json.exception.out_of_range.403] key 'prompt' not found"); }
    var tokens: i32[>..] = [];
    // an array of prompts: one, or an error
    if jdoc::is_arr(pv) && jdoc::len(pv) == 0 { fail(ErrorKind.InvalidRequest, "\"prompt\" must not be empty"); }
    if jdoc::is_arr(pv) && jdoc::len(pv) > 0 && !has_number(pv) {
        guard jdoc::len(pv) == 1 else { fail(ErrorKind.NotSupported, "several prompts in one request are not supported yet"); }
        let p = jdoc::at(pv, 0);
        if jdoc::is_obj(p) { subprompt_object(p, tokens); } else { tokenize_mixed(p, true, true, tokens); }
    } else if jdoc::is_obj(pv) {
        subprompt_object(pv, tokens);
    } else {
        tokenize_mixed(pv, true, true, tokens);
    }
    t_id = new_id();
    eval_params(body);
    t_n_posted = 1;
    start(tokens);
}

// /infill (post_infill): a fill-in-the-middle prompt (format_prompt_infill)
// from input_prefix, input_suffix, input_extra (other files) and prompt (the
// start of the middle), then a completion of it. llama-server's checks of
// prompt, input_prefix and input_suffix set an error that its completion's
// response replaces: a prompt not a string is taken as none, and a missing
// prefix or suffix fails when it is read.
fn route_infill() {
    var missing: u8[>..] = [];
    if vocab::special_fim_pre_id == vocab::TOKEN_NULL { missing.append("prefix token is missing. "); }
    if vocab::special_fim_suf_id == vocab::TOKEN_NULL { missing.append("suffix token is missing. "); }
    if vocab::special_fim_mid_id == vocab::TOKEN_NULL { missing.append("middle token is missing. "); }
    if missing.len > 0 { fail(ErrorKind.NotSupported, str("Infill is not supported by this model: ", missing)); }
    let body = body_json();
    reset_task(ResponseKind.None);
    t_kind = TaskKind.Infill;       // SERVER_TASK_TYPE_INFILL: no checkpoints, not batched with completions
    let extra = jdoc::get(body, "input_extra");
    if extra >= 0 && !jdoc::is_arr(extra) { fail(ErrorKind.InvalidRequest, "\"input_extra\" must be an array of {\"filename\": string, \"text\": string}"); }
    for i in jdoc::len(extra) {
        let chunk = jdoc::at(extra, i);
        if !jdoc::is_str(jdoc::get(chunk, "text")) { fail(ErrorKind.InvalidRequest, "extra_context chunk must contain a \"text\" field with a string value"); }
        let f = jdoc::get(chunk, "filename");
        if f >= 0 && !jdoc::is_str(f) { fail(ErrorKind.InvalidRequest, "extra_context chunk's \"filename\" field must be a string"); }
    }
    var prompt: i32[>..] = [];
    tokenize(jdoc::get_str(body, "prompt", ""), false, true, prompt);
    // format_prompt_infill's arguments, read last to first as GCC does
    let suffix_v = json_at(body, "input_suffix");
    let prefix_v = json_at(body, "input_prefix");
    // tokenize_mixed without the special tokens: a string, or an array of strings and token ids
    fn tokens_of(v: i64, out: i32[>..]&) {
        if !jdoc::is_arr(v) {
            tokenize(json_str(v), false, false, out);
            return;
        }
        for i in jdoc::len(v) {
            let e = jdoc::at(v, i);
            if jdoc::is_str(e) {
                var part: i32[>..] = [];
                tokenize(jdoc::str_of(e), false, false, part);
                out.append(part);
            } else {
                if !jdoc::is_num(e) && !jdoc::is_bool(e) { fail(ErrorKind.InvalidRequest, str("[json.exception.type_error.302] type must be number, but is ", kind_name(e))); }
                out.push(int_val(e) as! i32);
            }
        }
    }
    var prefix: i32[>..] = [];
    tokens_of(prefix_v, prefix);
    var suffix: i32[>..] = [];
    tokens_of(suffix_v, suffix);

    // the FIM repo-level pattern: [FIM_REP]myproject, then [FIM_SEP]filename
    // and the text of each extra chunk, then [FIM_SEP]filename and
    // [FIM_PRE]prefix[FIM_SUF]suffix[FIM_MID]prompt
    var extra_tokens: i32[>..] = [];
    fn add_text(t: const u8[:]) {
        var ids: i32[>..] = [];
        tokenize(t, false, false, ids);
        extra_tokens.append(ids);
    }
    let sep = vocab::special_fim_sep_id;
    if vocab::special_fim_rep_id != vocab::TOKEN_NULL {
        extra_tokens.push(vocab::special_fim_rep_id);
        add_text("myproject\n");
    }
    for i in jdoc::len(extra) {
        let chunk = jdoc::at(extra, i);
        if sep != vocab::TOKEN_NULL {
            extra_tokens.push(sep);
            add_text(str(jdoc::get_str(chunk, "filename", "tmp"), "\n"));
        } else {
            // the chunks' separator
            add_text("\n\n--- snippet ---\n\n");
        }
        add_text(jdoc::get_str(chunk, "text", ""));
    }
    if sep != vocab::TOKEN_NULL {
        extra_tokens.push(sep);
        add_text("filename\n");
    }
    // the prefix and suffix that fit a batch, 3:1, and extra chunks in the rest of the context
    let n_batch = arg::params.n_batch;
    let n_prefix_take = min(prefix.len, 3 * (n_batch / 4));
    let n_suffix_take = min(suffix.len, max(0, n_batch / 4 - (2 + prompt.len)));
    let n_extra_take = min(max(0, n_ctx_slot() - n_batch - 2 * base_n_predict), extra_tokens.len);
    var pre: i32[>..] = [];
    pre.push(vocab::special_fim_pre_id);
    pre.append(prefix[prefix.len - n_prefix_take..]);
    pre.append(prompt);
    var suf: i32[>..] = [];
    suf.push(vocab::special_fim_suf_id);
    suf.append(suffix[..n_suffix_take]);
    var tokens: i32[>..] = [];
    tokens.append(extra_tokens[extra_tokens.len - n_extra_take..]);
    if vocab::add_bos { tokens.push(vocab::special_bos_id); }
    tokens.append(if arg::params.spm_infill { suf[..] } else { pre[..] });
    tokens.append(if arg::params.spm_infill { pre[..] } else { suf[..] });
    tokens.push(vocab::special_fim_mid_id);
    t_id = new_id();
    eval_params(body);
    t_n_posted = 1;
    start(tokens);
}

// /embedding, /embeddings and /v1/embeddings (handle_embeddings_impl): the
// embedding of each input, a text, tokens or OAI content parts (a text and
// its images), as the server's pooling makes it, a task each.
fn route_embeddings(oai: bool) {
    if !arg::params.embedding { fail(ErrorKind.NotSupported, "This server does not support embeddings. Start it with `--embeddings`"); }
    if oai && c.pooling == context::Pooling.None { fail(ErrorKind.InvalidRequest, "Pooling type 'none' is not OAI compatible. Please use a different pooling type"); }
    if c.pooling == context::Pooling.Rank { fail(ErrorKind.InvalidRequest, "Pooling type 'rank' does not produce embeddings. Please use the /rerank endpoint instead"); }
    let body = body_json();
    reset_task(ResponseKind.None);
    var res_oai = oai;
    var prompt = -1;
    if jdoc::contains(body, "input") {
        prompt = jdoc::get(body, "input");
    } else if jdoc::contains(body, "content") {
        // "content" is not OAI's
        res_oai = false;
        prompt = jdoc::get(body, "content");
    } else {
        fail(ErrorKind.InvalidRequest, "\"input\" or \"content\" must be provided");
    }
    t_res_type = if res_oai { ResponseKind.OaiEmbd } else { ResponseKind.None };
    t_embd_b64 = false;
    let ef = jdoc::get(body, "encoding_format");
    if ef >= 0 {
        let f = json_str(ef);
        if f == "base64" { t_embd_b64 = true; }
        else if f != "float" { fail(ErrorKind.InvalidRequest, "The format to return the embeddings in. Can be either float or base64"); }
    }
    // the inputs: an array of them, unless it holds tokens
    var entries: i64[>..] = [];
    if jdoc::is_arr(prompt) && !has_number(prompt) {
        for i in jdoc::len(prompt) { entries.push(jdoc::at(prompt, i)); }
    } else {
        entries.push(prompt);
    }
    var all: i32[>..] = [];
    var lens: i64[>..] = [];
    // each input's images (t_media's, at their positions), with their pixels, encoded once the inputs pass
    var imgs: Media[>..] = [];
    var img_sizes: i64[>..] = [];       // nx, ny of each
    var img_pixels: f32[>..] = [];
    var img_from: i64[>..] = [];        // where each input's images start in imgs
    for e in entries {
        var tokens: i32[>..] = [];
        img_from.push(imgs.len);
        if jdoc::is_obj(e) && jdoc::contains(e, "content") {
            // tokenize_oai_content_array: the parts' texts, a marker for each image; a runtime_error is a 500 here
            let content = jdoc::get(e, "content");
            guard jdoc::is_arr(content) else { fail(ErrorKind.InvalidRequest, "\"content\" must be an array"); }
            clear_media();
            var text: u8[>..] = [];
            for k in jdoc::len(content) {
                let part = jdoc::at(content, k);
                let ty = jdoc::get_str(part, "type", "");
                if load_media_part(part, ty, ErrorKind.Server) { text.append(media_marker); continue; }
                guard ty == "text" || ty == "tool_reference" else { fail(ErrorKind.InvalidRequest, "unsupported content[].type"); }
                text.append(jdoc::get_str(part, "text", ""));
            }
            if media_ends.len == 0 {
                tokenize(text, true, true, tokens);
            } else {
                t_media.clear();
                mtmd_prompt(text, media_marker, tokens, ErrorKind.Server);
                for md in t_media {
                    let k = mtmd::chunks[md.chunk];
                    imgs.push(md);
                    img_sizes.append([k.nx, k.ny]);
                    img_pixels.append(chunk_data(k));
                }
                t_media.clear();
            }
        } else if jdoc::is_obj(e) {
            subprompt_object(e, tokens);
        } else {
            tokenize_mixed(e, true, true, tokens);
        }
        all.append(tokens);
        lens.push(tokens.len);
    }
    img_from.push(imgs.len);
    if entries.len == 0 { fail(ErrorKind.InvalidRequest, "\"input\" must not be empty"); }
    for n in lens { if n == 0 { fail(ErrorKind.InvalidRequest, "Input content cannot be empty"); } }
    t_embd_norm = arg::params.embd_normalize;
    let en = jdoc::get(body, "embd_normalize");
    if en >= 0 {
        if !jdoc::is_num(en) && !jdoc::is_bool(en) { fail(ErrorKind.InvalidRequest, str("[json.exception.type_error.302] type must be number, but is ", kind_name(en))); }
        t_embd_norm = int_val(en);
    }
    // the tasks (one for each input) numbered; what they would fail with, in their order,
    // before any is given a slot, cancels them all
    let id0 = n_tasks;
    n_tasks += lens.len;
    t_n_posted = lens.len;
    var at = 0;
    for n, i in lens {
        // an image's tokens are TOKEN_NULL
        let has_img = img_from[i + 1] > img_from[i];
        for t in all[at..at + n] {
            guard !has_img || t != vocab::TOKEN_NULL else { continue; }
            if t < 0 || t >= vocab::n_tokens() { fail(ErrorKind.InvalidRequest, "Prompt contains invalid tokens"); }
        }
        if c.pooling != context::Pooling.Last {
            if n > c.n_ubatch {
                fail(ErrorKind.InvalidRequest, str("input (", n, " tokens) is too large to process. increase the physical batch size (current batch size: ", c.n_ubatch, ")"));
            }
            if n > n_ctx_slot() {
                exceed_n_prompt = n;
                exceed_n_ctx = n_ctx_slot();
                fail(ErrorKind.ExceedContext, str("input (", n, " tokens) is larger than the max context size (", n_ctx_slot(), " tokens). skipping"));
            }
        } else if n >= n_ctx_slot() {
            exceed_n_prompt = n;
            exceed_n_ctx = n_ctx_slot();
            fail(ErrorKind.ExceedContext, str("request (", n, " tokens) exceeds the available context size (", n_ctx_slot(), " tokens), try increasing it"));
        }
        at += n;
    }
    // a task for each input (rd.post_tasks), given a slot as one is free
    let id = n_embd_reqs;
    n_embd_reqs++;
    var model: u8[>..] = [];
    model.append(jdoc::get_str(body, "model", model_name));
    let mrun = embd_text.alloc_copy(model);
    embd_reqs.push(EmbdReq { id: id, n: entries.len, oai: t_res_type == ResponseKind.OaiEmbd, b64: t_embd_b64, norm: t_embd_norm,
                             model_at: embd_text.items.range_index(mrun), model_len: mrun.len,
                             w: Waiting { reply: reply_to, piece: reply_piece, job: reply_job } });
    // the images encoded (each task's, which begin_prompt takes as they are)
    var px = 0;
    for md, j in imgs {
        let nx = img_sizes[2 * j];
        let ny = img_sizes[2 * j + 1];
        let n_data = data_len(md.audio, nx, ny);
        var embd: f32[>..] = [];
        encode_media(md.audio, nx, ny, img_pixels[px..px + n_data], embd, md.viewsep);
        px += n_data;
        let run = media_embd.alloc_copy(embd);
        embd_medias.push(Media { slot: -1, at: md.at, n: md.n, id: md.id, chunk: -1,
                                 embd_at: media_embd.items.range_index(run), embd_len: run.len,
                                 n_pos: md.n_pos, nx: md.nx, ny: md.ny, image: md.image, audio: md.audio, viewsep: md.viewsep });
    }
    let m0 = embd_medias.len - imgs.len;
    at = 0;
    for n, i in lens {
        let run = embd_tokens.alloc_copy(all[at..at + n]);
        embd_tasks.push(EmbdTask { req: id, index: i, at: embd_tokens.items.range_index(run), len: run.len, id: id0 + i,
                                   m_at: m0 + img_from[i], m_len: img_from[i + 1] - img_from[i] });
        at += n;
    }
    launch_embd_tasks();
}

// /rerank (handle_rerank_impl): each document's relevance to the query, a
// task each through the reranker (rank pooling), the model's rerank
// template filled with them, or the query and the document between the
// vocabulary's BOS, EOS and SEP; then the scores sorted, highest first, in
// Jina's format, or TEI's when the request has texts. Not yet: images.
fn route_rerank() {
    if !(arg::params.embedding && arg::params.pooling_type == 4) {
        fail(ErrorKind.NotSupported, "This server does not support reranking. Start it with `--reranking`");
    }
    let body = body_json();
    reset_task(ResponseKind.None);
    let tei = jdoc::contains(body, "texts");
    // a string, or {"text": a string or strings, "image": ...}: its text, and how many images
    fn parse_item(v: i64, out: u8[>..]&) -> i64 {
        if jdoc::is_str(v) {
            out.append(jdoc::str_of(v));
            return 0;
        }
        if !jdoc::is_obj(v) { fail(ErrorKind.InvalidRequest, "rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}"); }
        if jdoc::contains(v, "video") || jdoc::contains(v, "fps") || jdoc::contains(v, "max_frames") {
            fail(ErrorKind.InvalidRequest, "video/fps/max_frames are not supported for rerank input");
        }
        let t = jdoc::get(v, "text");
        if jdoc::is_str(t) { out.append(jdoc::str_of(t)); }
        else if jdoc::is_arr(t) {
            for i in jdoc::len(t) {
                let e = jdoc::at(t, i);
                if !jdoc::is_str(e) { fail(ErrorKind.InvalidRequest, "\"text\" array elements must be strings"); }
                out.append(jdoc::str_of(e));
            }
        } else if !jdoc::is_null(t) { fail(ErrorKind.InvalidRequest, "\"text\" must be a string or an array of strings"); }
        let img = jdoc::get(v, "image");
        var n_img = 0;
        if jdoc::is_str(img) { n_img = 1; }
        else if jdoc::is_arr(img) {
            for i in jdoc::len(img) {
                if !jdoc::is_str(jdoc::at(img, i)) { fail(ErrorKind.InvalidRequest, "\"image\" array elements must be strings"); }
            }
            n_img = jdoc::len(img);
        } else if !jdoc::is_null(img) { fail(ErrorKind.InvalidRequest, "\"image\" must be a string or an array of strings"); }
        return n_img;
    }
    var query: u8[>..] = [];
    if !jdoc::contains(body, "query") { fail(ErrorKind.InvalidRequest, "\"query\" must be provided"); }
    let q_img = parse_item(jdoc::get(body, "query"), query);
    var docs_v = jdoc::get(body, "documents");
    if jdoc::is_null(docs_v) { docs_v = jdoc::get(body, "texts"); }
    if !jdoc::is_arr(docs_v) || jdoc::len(docs_v) == 0 { fail(ErrorKind.InvalidRequest, "\"documents\" must be a non-empty array of strings or objects"); }
    var docs: u8[>..] = [];          // each document's text, NUL-ended
    var images = q_img > 0;
    for i in jdoc::len(docs_v) {
        var d: u8[>..] = [];
        if parse_item(jdoc::at(docs_v, i), d) > 0 { images = true; }
        docs.append(d);
        docs.push(0);
    }
    let n_docs = jdoc::len(docs_v);
    let tn = jdoc::get(body, "top_n");
    let top_n = if json_int_ok(tn) { int_val(tn) } else { n_docs };
    if top_n < 0 { fail(ErrorKind.InvalidRequest, "\"top_n\" must be >= 0"); }
    if images && !mm { fail(ErrorKind.InvalidRequest, "multimodal rerank input requires --mmproj"); }
    if images { fail(ErrorKind.NotSupported, "images in rerank input are not supported yet"); }
    // format_prompt_rerank for each document
    var tmpl: u8[>..] = [];
    let has_tmpl = sampler::meta_str(m.meta, "tokenizer.chat_template.rerank", tmpl);
    var all: i32[>..] = [];
    var lens: i64[>..] = [];
    for i in n_docs {
        let doc = nth(docs, i);
        var toks: i32[>..] = [];
        if has_tmpl {
            // format_rerank_template: each {query} and {document}, in one pass
            var prompt: u8[>..] = [];
            var k = 0;
            while k < tmpl.len {
                if k + 7 <= tmpl.len && tmpl[k..k + 7] == "{query}" { prompt.append(query); k += 7; }
                else if k + 10 <= tmpl.len && tmpl[k..k + 10] == "{document}" { prompt.append(doc); k += 10; }
                else { prompt.push(tmpl[k]); k++; }
            }
            tokenize(prompt, false, true, toks);
        } else {
            var qt: i32[>..] = [];
            tokenize(query, false, false, qt);
            var dt2: i32[>..] = [];
            tokenize(doc, false, false, dt2);
            let eos = if vocab::special_eos_id != vocab::TOKEN_NULL { vocab::special_eos_id } else { vocab::special_sep_id };
            if vocab::add_bos { toks.push(vocab::special_bos_id); }
            toks.append(qt);
            if vocab::add_eos { toks.push(eos); }
            if vocab::add_sep { toks.push(vocab::special_sep_id); }
            toks.append(dt2);
            if vocab::add_eos { toks.push(eos); }
        }
        // a causal reranker's task can be split: only the context bounds it
        if toks.len >= n_ctx_slot() {
            exceed_n_prompt = toks.len;
            exceed_n_ctx = n_ctx_slot();
            fail(ErrorKind.ExceedContext, str("request (", toks.len, " tokens) exceeds the available context size (", n_ctx_slot(), " tokens), try increasing it"));
        }
        all.append(toks);
        lens.push(toks.len);
    }
    let id = n_embd_reqs;
    n_embd_reqs++;
    var model: u8[>..] = [];
    model.append(jdoc::get_str(body, "model", model_name));
    let mrun = embd_text.alloc_copy(model);
    let drun = embd_text.alloc_copy(docs);
    embd_reqs.push(EmbdReq { id: id, n: n_docs, oai: false, b64: false, norm: -1,
                             model_at: embd_text.items.range_index(mrun), model_len: mrun.len,
                             w: Waiting { reply: reply_to, piece: reply_piece, job: reply_job },
                             rerank: true, tei: tei, return_text: tei && jdoc::get_bool(body, "return_text", false), top_n: top_n,
                             docs_at: embd_text.items.range_index(drun), docs_len: drun.len });
    var at = 0;
    for n, i in lens {
        let run = embd_tokens.alloc_copy(all[at..at + n]);
        embd_tasks.push(EmbdTask { req: id, index: i, at: embd_tokens.items.range_index(run), len: run.len, id: new_id() });
        at += n;
    }
    launch_embd_tasks();
}

// send_rerank: the rerank task of slot s, its score the first of its
// sequence's row (-1e6 without one); with all of its request's, the
// response (format_response_rerank).
fn send_rerank(s: i64) {
    let e = context::embeddings_seq(s);
    let score: f32 = if e.len > 0 { e[0] } else { -1e6 };
    let req = slots[s].embd_req;
    let idx = slots[s].embd_index;
    embd_outs.push(EmbdOut { req: req, index: idx, at: 0, len: 0, score: score, n_tokens: n_prompt });
    let ri = embd_req_at(req);
    embd_reqs[ri].n_done++;
    slots[s].embd_req = -1;
    forget(s);
    if embd_reqs[ri].n_done == embd_reqs[ri].n {
        let r = embd_reqs[ri];
        // the scores by index, then sorted, highest first
        var order: i64[>..] = [];
        var n_tokens = 0;
        for i in r.n {
            for k in embd_outs.len {
                guard embd_outs[k].req == req && embd_outs[k].index == i else { continue; }
                order.push(k);
                n_tokens += embd_outs[k].n_tokens;
            }
        }
        stable_sort(order) { a, b => embd_outs[a].score > embd_outs[b].score };
        let label = if r.tei { "score" } else { "relevance_score" };
        let docs = embd_text.items[r.docs_at..r.docs_at + r.docs_len];
        var results: u8[>..] = [];
        results.push('[');
        for oi, j in order {
            guard j < r.top_n else { break; }
            if j > 0 { results.push(','); }
            results.push('{');
            ki(results, "index", embd_outs[oi].index);
            k(results, label);
            jdoc::put_f32(results, embd_outs[oi].score);
            if r.return_text { ks(results, "text", nth(docs, embd_outs[oi].index)); }
            results.push('}');
        }
        results.push(']');
        var o: u8[>..] = [];
        if r.tei {
            o.append(results);
        } else {
            o.push('{');
            ks(o, "model", embd_text.items[r.model_at..r.model_at + r.model_len]);
            ks(o, "object", "list");
            k(o, "usage");
            o.push('{');
            ki(o, "prompt_tokens", n_tokens);
            ki(o, "total_tokens", n_tokens);
            o.push('}');
            kraw(o, "results", results);
            o.push('}');
        }
        respond_json(o);
        var j = embd_outs.len - 1;
        while j >= 0 {
            if embd_outs[j].req == req { embd_outs.remove_at(j); }
            j--;
        }
        embd_text.free_slice(embd_text.items[r.model_at..r.model_at + r.model_len]);
        embd_text.free_slice(embd_text.items[r.docs_at..r.docs_at + r.docs_len]);
        embd_reqs.remove_at(ri);
    }
    release(s);
}

// The embeddings requests whose tasks are at work, and their tasks that wait
// for a slot (process_single_task defers them), in order; the text of the
// requests' model names and of the answers, and the tasks' tokens.
struct EmbdReq { id: i64, n: i64, n_done: i64 = 0, n_tokens: i64 = 0, oai: bool, b64: bool, norm: i64,
                 model_at: i64, model_len: i64, w: Waiting,
                 // a rerank request: TEI's format (else Jina's), its documents' texts (NUL-ended) to return, top_n
                 rerank: bool = false, tei: bool = false, return_text: bool = false, top_n: i64 = 0,
                 docs_at: i64 = 0, docs_len: i64 = 0 }
// a task: its request, its input's index and tokens in embd_tokens, its number, and its
// images in embd_medias (encoded already, slot -1)
struct EmbdTask { req: i64, index: i64, at: i64, len: i64, id: i64, m_at: i64 = 0, m_len: i64 = 0 }
// an answer: its request, its index and its JSON in embd_text; a rerank's score and tokens
struct EmbdOut { req: i64, index: i64, at: i64, len: i64, score: f32 = 0.0, n_tokens: i64 = 0 }
var embd_reqs: EmbdReq[>..] = [];
var embd_tasks: EmbdTask[>..] = [];
var embd_outs: EmbdOut[>..] = [];
var embd_text = slice_pool<u8> {};
var embd_tokens = slice_pool<i32> {};
var embd_medias: Media[>..] = [];
var n_embd_reqs = 0;

fn embd_req_at(id: i64) -> i64 {
    for r, i in embd_reqs { if r.id == id { return i; } }
    return -1;
}

// The waiting tasks of embeddings requests, each given a free slot in their
// order, with its request's parameters and reply.
fn launch_embd_tasks() {
    while embd_tasks.len > 0 && any_free() {
        let et = embd_tasks[0];
        embd_tasks.remove_at(0);
        var tokens: i32[>..] = [];
        tokens.append(embd_tokens.items[et.at..et.at + et.len]);
        embd_tokens.free_slice(embd_tokens.items[et.at..et.at + et.len]);
        let ri = embd_req_at(et.req);
        if ri < 0 || !http::mail_live(embd_reqs[ri].w.reply) {
            for md in embd_medias[et.m_at..et.m_at + et.m_len] { media_embd.free_slice(embd_of(md)); }
            if embd_tasks.len == 0 { embd_medias.clear(); }
            continue;
        }
        let r = embd_reqs[ri];
        unload();
        reply_to = r.w.reply;
        reply_piece = r.w.piece;
        reply_job = r.w.job;
        streaming = false;
        client_gone = false;
        reset_task(if r.oai { ResponseKind.OaiEmbd } else { ResponseKind.None });
        t_embd_b64 = r.b64;
        t_embd_norm = r.norm;
        t_embd_model.clear();
        t_embd_model.append(embd_text.items[r.model_at..r.model_at + r.model_len]);
        t_kind = if r.rerank { TaskKind.Rerank } else { TaskKind.Embedding };
        // its parameters are task_params' defaults, not the command line's (GET /slots shows them)
        t_sp = sampler::Params { .. };
        t_n_predict = -1;
        t_n_keep = 0;
        t_reasoning_format = chat_render::ReasoningFormat.None;
        t_id = et.id;
        t_n_posted = r.n;
        t_media.append(embd_medias[et.m_at..et.m_at + et.m_len]);
        if embd_tasks.len == 0 { embd_medias.clear(); }
        start(tokens);
        slots[loaded].embd_req = et.req;
        slots[loaded].embd_index = et.index;
    }
}

// send_embedding: the embedding task of slot s, from the batch its prompt
// ended in (seqs_sub, the sub-batch's sequences): without pooling each of
// its tokens' hidden states, else its sequence's row, normalized; then the
// response, and the slot released with its cache forgotten (prompt_clear:
// no task reuses it).
fn send_embedding(s: i64, seqs_sub: const u64[:]) {
    load(s);
    if slots[s].kind == TaskKind.Rerank {
        send_rerank(s);
        return;
    }
    let n_embd = model::n_embd_out(m.hp);
    let bit: u64 = 1 << s as! u64;
    var vecs: u8[>..] = [];         // the vectors, JSON arrays joined by commas
    var first: f32[>..] = [];
    fn add_vec(v: const f32[:]) {
        if vecs.len > 0 { vecs.push(','); }
        vecs.push('[');
        for x, i in v {
            if i > 0 { vecs.push(','); }
            jdoc::put_f32(vecs, x);
        }
        vecs.push(']');
        if first.len == 0 { first.append(v); }
    }
    if c.pooling == context::Pooling.None {
        for bits, j in seqs_sub {
            guard bits & bit != 0 else { continue; }
            add_vec(context::embd_out[j * n_embd..(j + 1) * n_embd]);
        }
    } else {
        var v: f32[>..] = [];
        v.resize(n_embd, 0.0);
        let e = context::embeddings_seq(s);
        if e.len == n_embd { embd::normalize(e, v, t_embd_norm); }
        add_vec(v);
    }
    // its answer (server_task_result_embd), kept with its request's others
    let idx = slots[s].embd_index;
    var e: u8[>..] = [];
    e.push('{');
    if t_res_type == ResponseKind.OaiEmbd {
        if t_embd_b64 {
            var b: u8[>..] = [];
            base64::encode(b, bytes_of(first));
            ks(e, "embedding", b);
        } else {
            kraw(e, "embedding", str("[", vecs[1..vecs.len - 1], "]"));
        }
        ki(e, "index", idx);
        ks(e, "object", "embedding");
        if t_embd_b64 { ks(e, "encoding_format", "base64"); }
    } else {
        ki(e, "index", idx);
        kraw(e, "embedding", str("[", vecs, "]"));
    }
    e.push('}');
    let req = slots[s].embd_req;
    let run = embd_text.alloc_copy(e);
    embd_outs.push(EmbdOut { req: req, index: idx, at: embd_text.items.range_index(run), len: run.len });
    let ri = embd_req_at(req);
    embd_reqs[ri].n_done++;
    embd_reqs[ri].n_tokens += n_prompt;
    slots[s].embd_req = -1;
    forget(s);
    if embd_reqs[ri].n_done == embd_reqs[ri].n {
        // all of them: the response, the answers by index (wait_for_all, format_embeddings_response_oaicompat)
        let r = embd_reqs[ri];
        var items: u8[>..] = [];
        for i in r.n {
            for k in embd_outs.len {
                guard embd_outs[k].req == req && embd_outs[k].index == i else { continue; }
                if items.len > 0 { items.push(','); }
                items.append(embd_text.items[embd_outs[k].at..embd_outs[k].at + embd_outs[k].len]);
            }
        }
        var o: u8[>..] = [];
        if r.oai {
            o.push('{');
            ks(o, "model", t_embd_model);
            ks(o, "object", "list");
            k(o, "usage");
            o.push('{');
            ki(o, "prompt_tokens", r.n_tokens);
            ki(o, "total_tokens", r.n_tokens);
            o.push('}');
            kraw(o, "data", str("[", items, "]"));
            o.push('}');
        } else {
            o.append(str("[", items, "]"));
        }
        respond_json(o);
        var k = embd_outs.len - 1;
        while k >= 0 {
            if embd_outs[k].req == req {
                embd_text.free_slice(embd_text.items[embd_outs[k].at..embd_outs[k].at + embd_outs[k].len]);
                embd_outs.remove_at(k);
            }
            k--;
        }
        embd_text.free_slice(embd_text.items[r.model_at..r.model_at + r.model_len]);
        embd_reqs.remove_at(ri);
    }
    release(s);
}

// A prompt object: its prompt_string, and the images of its multimodal_data (base64).
fn subprompt_object(p: i64, out: i32[>..]&) {
    let ps = jdoc::get(p, "prompt_string");
    guard jdoc::contains(p, "multimodal_data") else { tokenize_mixed(ps, true, true, out); return; }
    if !mm { fail(ErrorKind.InvalidRequest, "Multimodal data provided, but model does not support multimodal requests."); }
    let md = jdoc::get(p, "multimodal_data");
    for i in jdoc::len(md) {
        var data: u8[>..] = [];
        base64::decode(data, jdoc::str_of(jdoc::at(md, i)));
        add_file(data);
    }
    mtmd_prompt(need_str(ps, "\"prompt_string\" must be a string: "), media_marker, out);
}

fn has_number(v: i64) -> bool {
    for i in jdoc::len(v) { if jdoc::is_num(jdoc::at(v, i)) { return true; } }
    return false;
}

// tokenize_chat_prompt without chat_input_special: each part of the
// rendered prompt on its own, the user's input without its special tokens;
// BOS and EOS around the whole sequence, not around each part.
fn tokenize_chat_parts(out: i32[>..]&) {
    if vocab::add_bos { out.push(vocab::special_bos_id); }
    var start = 0;
    for p in chat_render::prompt_parts {
        var part: i32[>..] = [];
        tokenize(chat_render::prompt[start..p.end], false, !chat_render::is_input(p), part);
        out.append(part);
        start = p.end;
    }
    if vocab::add_eos { out.push(vocab::special_eos_id); }
}

// /v1/chat/completions/control (post_control): {"id", "action":
// "reasoning_end"} ends the reasoning of the request with that completion id
// now, at its next token, through its reasoning budget
// (common_reasoning_budget_force), when the request armed it
// (reasoning_control).
fn route_control() {
    let body = body_json();
    let id = jdoc::get_str(body, "id", "");
    let action = jdoc::get_str(body, "action", "");
    if id.len == 0 { fail(ErrorKind.InvalidRequest, "missing completion id"); }
    if action != "reasoning_end" { fail(ErrorKind.InvalidRequest, "unknown control action"); }
    new_id();
    // each busy slot's request loaded in turn; this request's reply kept aside
    let to = reply_to;
    let piece0 = reply_piece;
    let job = reply_job;
    var found = false;
    var armed = false;
    for sl, s in slots {
        guard sl.busy && !found else { continue; }
        load(s);
        guard t_cmpl_id == id else { continue; }
        found = true;
        armed = t_rb_control;
        // only a budget counting down a reasoning block is forced
        if armed && ch.rb.on && ch.rb.state == sampler::BudgetState.Counting {
            sampler::budget_force(ch.rb);
            ch.rb.end.seen.clear();
        }
    }
    unload();
    reply_to = to;
    reply_piece = piece0;
    reply_job = job;
    streaming = false;
    client_gone = false;
    var o: u8[>..] = [];
    o.push('{');
    if !found {
        log(str("control 1 on unknown completion id=", id, ", no live slot"));
        kb(o, "success", false);
        ks(o, "message", "no active completion for this id");
    } else if !armed {
        kb(o, "success", false);
        ks(o, "message", "reasoning control not enabled for this completion");
    } else {
        kb(o, "success", true);
    }
    o.push('}');
    respond_json(o);
}

fn route_chat() {
    route_chat_body(body_json(), ResponseKind.OaiChat);
}

fn route_chat_body(body: i64, res_type: ResponseKind) {
    reset_task(res_type);
    var prompt: u8[>..] = [];
    chat_prompt(body, prompt);
    // the request as a completion's (the command line's grammar the default); the
    // template's grammar, when it has one, takes the place of the request's
    let chat_rb = list_count(chat_render::thinking_ends) > 0;
    t_id = new_id();
    eval_params(body, chat_rb);
    // the reasoning budget, when the template has reasoning tags (oaicompat_chat_params_parse)
    if chat_rb {
        var budget = -1;
        let rbt = jdoc::get(body, "reasoning_budget_tokens");
        let tbt = jdoc::get(body, "thinking_budget_tokens");
        if json_int_ok(tbt) { budget = int_val(tbt); }
        if json_int_ok(rbt) { budget = int_val(rbt); }
        if budget == -1 { budget = arg::params.reasoning_budget; }
        if budget < -1 || budget > I32_MAX { field_fail("reasoning_budget_tokens", str("Value must be between -1 <= value <= ", I32_MAX, ", but got ", budget)); }
        t_rb_tokens = budget;
        t_rb_start.clear();
        if chat_render::thinking_start.len > 0 { tokenize(chat_render::thinking_start, false, true, t_rb_start); }
        t_rb_ends.clear();
        t_rb_end_lens.clear();
        for i in list_count(chat_render::thinking_ends) { add_rb_end(nth(chat_render::thinking_ends, i)); }
        set_rb_forced(jdoc::get_str(body, "reasoning_budget_message", arg::params.reasoning_budget_message));
        t_rb_control = jdoc::get_bool(body, "reasoning_control", false);
    }
    // the session owns these
    t_grammar_lazy = false;
    t_trig_types.clear();
    t_trig_values.clear();
    t_trig_tokens.clear();
    t_preserved.clear();
    if jdoc::contains(body, "reasoning_format") { t_reasoning_format = reasoning_format_from_name(jdoc::get_str(body, "reasoning_format", "")); }
    apply_chat_session();
    var tokens: i32[>..] = [];
    if mm { mtmd_prompt(prompt, chat_marker, tokens, ErrorKind.InvalidRequest, true); }
    else if chat_input_special { tokenize(prompt, true, true, tokens); }
    else { tokenize_chat_parts(tokens); }
    t_n_posted = 1;
    start(tokens);
}

//
// the OpenAI transcriptions API (/v1/audio/transcriptions): a form's audio
// file and fields as a chat completion's request
// (convert_transcriptions_to_chatcmpl), the response as its events
//

var asr_started = false;            // the stream's transcript begun (task_result_state's asr_text_started)

// string_lstrip_space
fn lstrip_space(t: const u8[:]) -> const u8[:] {
    var i = 0;
    while i < t.len && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r') { i++; }
    return t[i..];
}

// server_http_context::post's callback: a multipart/form-data body (httplib's
// reading) becomes its text fields as a JSON object, a name given more than
// once an array of them; its files are kept for form_file. A body that is no
// valid form is a 400 with no content, as httplib answers it. False when
// answered.
fn take_form() -> bool {
    guard net::is_multipart_form_data() else { return true; }
    guard net::parse_form() else { respond_with(400, "", ""); return false; }
    // the fields as httplib's multimap keeps them: by name, those of a name in their order
    var fields: i64[>..] = [];
    for i in net::form_n() {
        guard net::form_filename(i).len == 0 else { continue; }
        fields.push(i);
        var at = fields.len - 1;
        while at > 0 && compare(net::form_name(i), net::form_name(fields[at - 1])) < 0 {
            fields[at] = fields[at - 1];
            at--;
        }
        fields[at] = i;
    }
    var o: u8[>..] = [];
    o.push('{');
    var k = 0;
    while k < fields.len {
        let name = net::form_name(fields[k]);
        var e = k + 1;
        while e < fields.len && net::form_name(fields[e]) == name { e++; }
        // common_json's dump: bad UTF-8 throws, outside the handler: httplib's exception handler, a 500
        var bad = jdoc::utf8_error(name);
        for j in k..e { if bad.len == 0 { bad = jdoc::utf8_error(net::form_content(fields[j])); } }
        if bad.len > 0 {
            srv_log("operator()", str("got exception: ", bad));
            respond_with(500, "text/plain", bad);
            return false;
        }
        if k > 0 { o.push(','); }
        jdoc::put_str(o, name);
        o.push(':');
        if e - k > 1 { o.push('['); }
        for j in k..e {
            if j > k { o.push(','); }
            jdoc::put_str(o, net::form_content(fields[j]));
        }
        if e - k > 1 { o.push(']'); }
        k = e;
    }
    o.push('}');
    net::body.clear();
    if net::method() == "POST" { net::body.append(o); }
    return true;
}

// The form's file of that name (the last one given), -1 for none.
fn form_file(name: const u8[:]) -> i64 {
    var found = -1;
    for i in net::form_n() {
        if net::form_filename(i).len > 0 && net::form_name(i) == name { found = i; }
    }
    return found;
}

fn transcriptions_body() -> i64 {
    guard mm && mtmd::has_audio else { fail(ErrorKind.NotSupported, "The current model does not support audio input."); return -1; }
    let body = body_json();
    form_file_at = if net::is_multipart_form_data() { form_file("file") } else { -1 };
    guard form_file_at >= 0 else { fail(ErrorKind.InvalidRequest, "No input file found for transcription"); return -1; }
    let prompt0 = jdoc::get_str(body, "prompt", "");
    let language = jdoc::get_str(body, "language", "");
    if jdoc::get_str(body, "response_format", "json") != "json" {
        fail(ErrorKind.InvalidRequest, "Only 'json' response_format is supported for transcription");
    }
    let src = chat_render::source(ts.main);
    var preset = chat_apply::AsrPreset {};
    chat_apply::asr_prompt(src, language, 0.0, prompt0, preset);
    if preset.needs_audio_length {
        let d = mtmd::audio_duration(net::form_content(form_file_at));
        guard d >= 0.0 else { fail(ErrorKind.InvalidRequest, "the input file is not a supported audio file"); return -1; }
        chat_apply::asr_prompt(src, language, d, prompt0, preset);
    }
    var prompt = str(prompt0);
    if prompt.len == 0 || preset.has_context { prompt.clear(); prompt.append(preset.user); }
    if language.len > 0 && !preset.has_language { prompt.append(str(" (language: ", language, ")")); }
    // the media marker part, accepted with marker_parts in chat_prompt
    var content: u8[>..] = [];
    fn add_media() {
        if content.len > 0 { content.push(','); }
        content.append(str("{\"type\":\"media_marker\",\"text\":", str_of_json(media_marker), "}"));
    }
    if preset.media_first { add_media(); }
    if prompt.len > 0 {
        if content.len > 0 { content.push(','); }
        content.append(str("{\"type\":\"text\",\"text\":", str_of_json(prompt), "}"));
    }
    if !preset.media_first { add_media(); }
    var msgs: u8[>..] = [];
    msgs.push('[');
    if preset.system.len > 0 { msgs.append(str("{\"role\":\"system\",\"content\":", str_of_json(preset.system), "},")); }
    msgs.append(str("{\"role\":\"user\",\"content\":[", content, "]}]"));
    var conv = Members {};
    members_load(conv, body);
    members_set(conv, "messages", msgs);
    // the form's fields are all text: the types put back
    let sv = jdoc::get(body, "stream");
    members_set(conv, "stream", if jdoc::is_str(sv) && jdoc::str_of(sv) == "true" { "true" } else { "false" });
    fn need_text(name: const u8[:]) -> const u8[:] {
        let v = jdoc::get(body, name);
        guard jdoc::is_str(v) else { fail(ErrorKind.InvalidRequest, str("[json.exception.type_error.302] type must be string, but is ", kind_name(v))); return ""; }
        return jdoc::str_of(v);
    }
    if jdoc::contains(body, "max_tokens") {
        var used = 0;
        let n = arg::c_stoul(need_text("max_tokens"), used);
        if used == 0 { fail(ErrorKind.InvalidRequest, "stoul"); }
        if used < 0 { fail(ErrorKind.Server, "stoul"); }
        members_set(conv, "max_tokens", str(n));
    }
    if jdoc::contains(body, "temperature") {
        var used = 0;
        let f = arg::c_stof(need_text("temperature"), used);
        if used == 0 { fail(ErrorKind.InvalidRequest, "stof"); }
        if used < 0 { fail(ErrorKind.Server, "stof"); }
        var t: u8[>..] = [];
        jdoc::put_num(t, f as f64);
        members_set(conv, "temperature", t);
    }
    marker_parts = true;
    var out: u8[>..] = [];
    members_dump(conv, out);
    let v = jdoc::parse(out);
    assert(v >= 0);
    return v;
}

// to_json_oaicompat_asr: the transcript, done
fn asr_final() {
    var o: u8[>..] = [];
    o.push('{');
    ks(o, "type", "transcript.text.done");
    ks(o, "text", lstrip_space(prev_content));
    k(o, "usage");
    o.push('{');
    ks(o, "type", "tokens");
    ki(o, "input_tokens", n_prompt);
    ki(o, "output_tokens", n_gen);
    ki(o, "total_tokens", n_gen + n_prompt);
    k(o, "input_tokens_details");
    o.push('{');
    ki(o, "cached_tokens", stats.cache_n);
    o.push('}');
    o.push('}');
    o.push('}');
    if t_stream { send(o); send("[DONE]"); } else { respond_with(200, "application/json; charset=utf-8", o); }
}

//
// the Anthropic Messages API (/v1/messages): the request converted to a chat
// completion's (server_chat_convert_anthropic_to_oai), the response in
// Anthropic's form, its stream as named events
//

var anth_thinking_started = false;  // the stream's blocks started (task_result_state)
var anth_text_started = false;

// normalize_anthropic_billing_header: Claude Code's changing cch=xxxxx, which defeats the prompt cache, as fffff
fn anthropic_billing(t: u8[>..]&) {
    let head = "x-anthropic-billing-header:";
    guard starts_with(t, head) else { return; }
    let at = find(t[head.len..], "cch=");
    guard at >= 0 else { return; }
    let i = head.len + at + 4;
    if i + 5 < t.len && t[i + 5] == ';' {
        for k in 5 { t[i + k] = 'f'; }
    } else {
        write_stderr(str("anthropic string not as expected: ", t));
    }
}

// A JSON object's members in their order, as common_json keeps them: a
// member set again keeps its place. Keys and values (as JSON) each end in a NUL.
root struct Members { keys: u8[>..] = [], vals: u8[>..] = [] }

fn members_find(m: Members&, key: const u8[:]) -> i64 {
    for i in list_count(m.keys) { if nth(m.keys, i) == key { return i; } }
    return -1;
}

fn members_get(m: Members&, key: const u8[:]) -> u8[>..] {
    let i = members_find(m, key);
    return if i >= 0 { str(nth(m.vals, i)) } else { str("") };
}

fn members_set(m: Members&, key: const u8[:], val: const u8[:]) {
    let found = members_find(m, key);
    if found < 0 {
        m.keys.append(key);
        m.keys.push(0);
        m.vals.append(val);
        m.vals.push(0);
        return;
    }
    var nv: u8[>..] = [];
    for i in list_count(m.vals) {
        nv.append(if i == found { val } else { nth(m.vals, i) });
        nv.push(0);
    }
    m.vals.clear();
    m.vals.append(nv);
}

fn members_erase(m: Members&, key: const u8[:]) {
    let found = members_find(m, key);
    guard found >= 0 else { return; }
    var nk: u8[>..] = [];
    var nv: u8[>..] = [];
    for i in list_count(m.keys) {
        guard i != found else { continue; }
        nk.append(nth(m.keys, i));
        nk.push(0);
        nv.append(nth(m.vals, i));
        nv.push(0);
    }
    m.keys.clear();
    m.keys.append(nk);
    m.vals.clear();
    m.vals.append(nv);
}

// The members of the object v, appended.
fn members_load(m: Members&, v: i64) {
    for i in jdoc::len(v) { members_set(m, jdoc::key(v, i), dumped(jdoc::at(v, i))); }
}

fn members_dump(m: Members&, out: u8[>..]&) {
    out.push('{');
    for i in list_count(m.keys) {
        if i > 0 { out.push(','); }
        jdoc::put_str(out, nth(m.keys, i));
        out.push(':');
        out.append(nth(m.vals, i));
    }
    out.push('}');
}

fn dumped(v: i64) -> u8[>..] {
    var d: u8[>..] = [];
    jdoc::dump(d, v);
    return d;
}

// The request's body as a chat completion's, parsed.
fn anthropic_body() -> i64 {
    let body = body_json();
    // the converted object's members, in their order
    var conv = Members {};
    fn set(key: const u8[:], val: const u8[:]) { members_set(conv, key, val); }
    fn image_part(src: i64) -> u8[>..] {
        let ty = jdoc::get_str(src, "type", "");
        var url: u8[>..] = [];
        if ty == "base64" {
            url.append(str("data:", jdoc::get_str(src, "media_type", "image/jpeg"), ";base64,", jdoc::get_str(src, "data", "")));
        } else if ty == "url" {
            url.append(jdoc::get_str(src, "url", ""));
        } else {
            return str("");
        }
        return str("{\"type\":\"image_url\",\"image_url\":{\"url\":", str_of_json(url), "}}");
    }

    var msgs: u8[>..] = [];             // the messages, each a JSON object, joined by commas
    fn add_msg(m: const u8[:]) {
        if msgs.len > 0 { msgs.push(','); }
        msgs.append(m);
    }
    let system = jdoc::get(body, "system");
    if !jdoc::is_null(system) {
        var text: u8[>..] = [];
        if jdoc::is_str(system) {
            text.append(jdoc::str_of(system));
            anthropic_billing(text);
        } else if jdoc::is_arr(system) {
            for i in jdoc::len(system) {
                let b = jdoc::at(system, i);
                guard jdoc::get_str(b, "type", "") == "text" else { continue; }
                var t: u8[>..] = [];
                t.append(jdoc::get_str(b, "text", ""));
                anthropic_billing(t);
                text.append(t);
            }
        }
        add_msg(str("{\"role\":\"system\",\"content\":", str_of_json(text), "}"));
    }
    let messages = jdoc::get(body, "messages");
    if messages < 0 { fail(ErrorKind.Server, "'messages' is required"); }
    if jdoc::is_arr(messages) {
        for mi in jdoc::len(messages) {
            let msg = jdoc::at(messages, mi);
            let role = jdoc::get_str(msg, "role", "");
            let content = jdoc::get(msg, "content");
            if content < 0 {
                if role != "assistant" { add_msg(dumped(msg)); }
                continue;
            }
            if !jdoc::is_arr(content) {
                add_msg(dumped(msg));
                continue;
            }
            var parts: u8[>..] = [];        // the converted content, each part a JSON object
            var n_parts = 0;
            var single_text: u8[>..] = [];  // the text of a lone text part
            var calls: u8[>..] = [];
            var results: u8[>..] = [];      // the tool messages, NUL-separated
            var reasoning: u8[>..] = [];
            var has_calls = false;
            fn add_part(p: const u8[:]) {
                if parts.len > 0 { parts.push(','); }
                parts.append(p);
                n_parts++;
            }
            for bi in jdoc::len(content) {
                let blk = jdoc::at(content, bi);
                let ty = jdoc::get_str(blk, "type", "");
                if ty == "text" {
                    let t = jdoc::get_str(blk, "text", "");
                    add_part(str("{\"type\":\"text\",\"text\":", str_of_json(t), "}"));
                    if n_parts == 1 { single_text.clear(); single_text.append(t); }
                } else if ty == "thinking" {
                    reasoning.append(jdoc::get_str(blk, "thinking", ""));
                } else if ty == "image" {
                    let part = image_part(jdoc::get(blk, "source"));
                    if part.len > 0 { add_part(part); }
                } else if ty == "tool_use" {
                    let input = jdoc::get(blk, "input");
                    let args: u8[>..] = if jdoc::is_null(input) { "{}" } else { dumped(input) };
                    if calls.len > 0 { calls.push(','); }
                    calls.append(str("{\"id\":", str_of_json(jdoc::get_str(blk, "id", "")), ",\"type\":\"function\",\"function\":{\"name\":",
                                     str_of_json(jdoc::get_str(blk, "name", "")), ",\"arguments\":",
                                     str_of_json(args), "}}"));
                    has_calls = true;
                } else if ty == "tool_result" {
                    let id = str_of_json(jdoc::get_str(blk, "tool_use_id", ""));
                    let rc = jdoc::get(blk, "content");
                    var tm: u8[>..] = [];
                    if jdoc::is_str(rc) {
                        tm.append(str("{\"role\":\"tool\",\"tool_call_id\":", id, ",\"content\":", str_of_json(jdoc::str_of(rc)), "}"));
                    } else if jdoc::is_arr(rc) {
                        var text: u8[>..] = [];
                        var cparts: u8[>..] = [];
                        var keep_parts = false;
                        for ci in jdoc::len(rc) {
                            let c = jdoc::at(rc, ci);
                            let cty = jdoc::get_str(c, "type", "");
                            var part: u8[>..] = [];
                            if cty == "text" {
                                text.append(jdoc::get_str(c, "text", ""));
                                part.append(str("{\"type\":\"text\",\"text\":", str_of_json(jdoc::get_str(c, "text", "")), "}"));
                            } else if cty == "image" {
                                keep_parts = true;
                                part.append(image_part(jdoc::get(c, "source")));
                            } else if cty == "tool_reference" {
                                keep_parts = true;
                                part.append(str("{\"type\":\"tool_reference\",\"name\":", str_of_json(jdoc::get_str(c, "tool_name", "")), "}"));
                            }
                            if part.len > 0 {
                                if cparts.len > 0 { cparts.push(','); }
                                cparts.append(part);
                            }
                        }
                        if keep_parts { tm.append(str("{\"role\":\"tool\",\"tool_call_id\":", id, ",\"content\":[", cparts, "]}")); }
                        else { tm.append(str("{\"role\":\"tool\",\"tool_call_id\":", id, ",\"content\":", str_of_json(text), "}")); }
                    } else {
                        tm.append(str("{\"role\":\"tool\",\"tool_call_id\":", id, ",\"content\":\"\"}"));
                    }
                    results.append(tm);
                    results.push(0);
                }
            }
            if n_parts > 0 || has_calls || reasoning.len > 0 {
                var m: u8[>..] = [];
                m.append(str("{\"role\":", str_of_json(role)));
                if n_parts == 1 && starts_with(parts, "{\"type\":\"text\"") { m.append(str(",\"content\":", str_of_json(single_text))); }
                else if n_parts > 0 { m.append(str(",\"content\":[", parts, "]")); }
                else { m.append(",\"content\":\"\""); }
                if calls.len > 0 { m.append(str(",\"tool_calls\":[", calls, "]")); }
                if reasoning.len > 0 { m.append(str(",\"reasoning_content\":", str_of_json(reasoning))); }
                m.push('}');
                add_msg(m);
            }
            for i in list_count(results) { add_msg(nth(results, i)); }
        }
    }
    set("messages", str("[", msgs, "]"));
    let tools = jdoc::get(body, "tools");
    if jdoc::is_arr(tools) {
        var ts: u8[>..] = [];
        for i in jdoc::len(tools) {
            let t = jdoc::at(tools, i);
            if ts.len > 0 { ts.push(','); }
            let schema = jdoc::get(t, "input_schema");
            let params: u8[>..] = if schema >= 0 { dumped(schema) } else { "{}" };
            ts.append(str("{\"type\":\"function\",\"function\":{\"name\":", str_of_json(jdoc::get_str(t, "name", "")),
                          ",\"description\":", str_of_json(jdoc::get_str(t, "description", "")),
                          ",\"parameters\":", params, "}"));
            let dl = jdoc::get(t, "defer_loading");
            if dl >= 0 { ts.append(str(",\"defer_loading\":", dumped(dl))); }
            ts.push('}');
        }
        set("tools", str("[", ts, "]"));
    }
    let tc = jdoc::get(body, "tool_choice");
    if jdoc::is_obj(tc) {
        let ty = jdoc::get_str(tc, "type", "");
        if ty == "auto" { set("tool_choice", "\"auto\""); }
        else if ty == "tool" {
            set("tool_choice", str("{\"type\":\"function\",\"function\":{\"name\":", dumped(json_at(tc, "name")), "}}"));
        }
        else if ty == "any" { set("tool_choice", "\"required\""); }
    }
    let ss = jdoc::get(body, "stop_sequences");
    if ss >= 0 { set("stop", dumped(ss)); }
    let mt = jdoc::get(body, "max_tokens");
    let max_tokens: u8[>..] = if mt >= 0 { dumped(mt) } else { "4096" };
    set("max_tokens", max_tokens);
    fn pass(key: const u8[:]) {
        let v = jdoc::get(body, key);
        if v >= 0 { set(key, dumped(v)); }
    }
    pass("temperature");
    pass("top_p");
    pass("top_k");
    pass("stream");
    pass("chat_template_kwargs");
    pass("id_slot");
    let thinking = jdoc::get(body, "thinking");
    if thinking >= 0 && jdoc::get_str(thinking, "type", "") == "enabled" {
        set("thinking_budget_tokens", str(jdoc::get_int(thinking, "budget_tokens", 10000)));
    }
    let oc = jdoc::get(body, "output_config");
    if oc >= 0 && jdoc::get_str(oc, "effort", "").len > 0 { set("reasoning_effort", str_of_json(jdoc::get_str(oc, "effort", ""))); }
    let md = jdoc::get(body, "metadata");
    if md >= 0 && jdoc::get_str(md, "user_id", "").len > 0 { set("__metadata_user_id", str_of_json(jdoc::get_str(md, "user_id", ""))); }
    let extra = jdoc::get(body, "extra_params");
    if jdoc::is_obj(extra) {
        for i in jdoc::len(extra) { set(jdoc::key(extra, i), dumped(jdoc::at(extra, i))); }
    }
    var out: u8[>..] = [];
    members_dump(conv, out);
    let v = jdoc::parse(out);
    assert(v >= 0);
    return v;
}

// /v1/messages/count_tokens, /v1/responses/input_tokens and
// /v1/chat/completions/input_tokens (handle_count_tokens): the converted
// request's prompt, its tokens
fn route_count_tokens(body: i64, res_type: ResponseKind) {
    reset_task(res_type);
    var prompt: u8[>..] = [];
    chat_prompt(body, prompt);
    var tokens: i32[>..] = [];
    if mm { mtmd_prompt(prompt, chat_marker, tokens, ErrorKind.InvalidRequest, true); }
    else if chat_input_special { tokenize(prompt, true, true, tokens); }
    else { tokenize_chat_parts(tokens); }
    var o: u8[>..] = [];
    o.push('{');
    ki(o, "input_tokens", tokens.len);
    if res_type != ResponseKind.Anthropic { ks(o, "object", "response.input_tokens"); }
    o.push('}');
    respond_json(o);
}

// One event: its name, and its data, a JSON object.
fn sse_event(ev: u8[>..]&, name: const u8[:], data: const u8[:]) {
    format(ev, "event: ", name, "\ndata: ", data, "\n\n");
}

fn anth_block_start(ev: u8[>..]&, idx: i64, cb: const u8[:]) {
    var d: u8[>..] = [];
    d.append("{\"type\":\"content_block_start\"");
    ki(d, "index", idx);
    kraw(d, "content_block", cb);
    d.push('}');
    sse_event(ev, "content_block_start", d);
}

fn anth_block_delta(ev: u8[>..]&, idx: i64, ty: const u8[:], field_name: const u8[:], text: const u8[:]) {
    var d: u8[>..] = [];
    d.append("{\"type\":\"content_block_delta\"");
    ki(d, "index", idx);
    k(d, "delta");
    d.append(str("{\"type\":\"", ty, "\""));
    ks(d, field_name, text);
    d.append("}}");
    sse_event(ev, "content_block_delta", d);
}

fn anth_block_stop(ev: u8[>..]&, idx: i64) {
    var d: u8[>..] = [];
    d.append("{\"type\":\"content_block_stop\"");
    ki(d, "index", idx);
    d.push('}');
    sse_event(ev, "content_block_stop", d);
}

fn anth_usage(o: u8[>..]&, output_tokens: i64) {
    o.push('{');
    ki(o, "cache_read_input_tokens", stats.cache_n);
    ki(o, "input_tokens", n_prompt - stats.cache_n);
    ki(o, "output_tokens", output_tokens);
    o.push('}');
}

fn anth_message_start(ev: u8[>..]&) {
    var d: u8[>..] = [];
    d.append("{\"type\":\"message_start\",\"message\":{");
    ks(d, "id", t_cmpl_id);
    ks(d, "type", "message");
    ks(d, "role", "assistant");
    kraw(d, "content", "[]");
    ks(d, "model", model_name);
    kraw(d, "stop_reason", "null");
    kraw(d, "stop_sequence", "null");
    k(d, "usage");
    anth_usage(d, 0);
    d.append("}}");
    sse_event(ev, "message_start", d);
}

// server_task_result_cmpl_partial::to_json_anthropic: the events of a
// chunk's diffs, with the blocks started before it and whether the message
// has reasoning so far
fn anth_events(ev: u8[>..]&, has_reasoning: bool, thinking0: bool, text0: bool, final_mode: bool) {
    var thinking_started = thinking0;
    var text_started = text0;
    let text_idx = if has_reasoning { 1 } else { 0 };
    for d in diffs {
        match d.kind {
            Reasoning => {
                if !thinking_started {
                    anth_block_start(ev, 0, "{\"type\":\"thinking\",\"thinking\":\"\"}");
                    thinking_started = true;
                }
                anth_block_delta(ev, 0, "thinking_delta", "thinking", dt(d.text));
            },
            Content => {
                if !text_started {
                    anth_block_start(ev, text_idx, "{\"type\":\"text\",\"text\":\"\"}");
                    text_started = true;
                }
                anth_block_delta(ev, text_idx, "text_delta", "text", dt(d.text));
            },
            Call => {
                let idx = text_idx + (if text_started { 1 } else { 0 }) + d.idx;
                if dt(d.name).len > 0 {
                    var b: u8[>..] = [];
                    b.append("{\"type\":\"tool_use\"");
                    ks(b, "id", dt(d.id));
                    ks(b, "name", dt(d.name));
                    b.push('}');
                    anth_block_start(ev, idx, b);
                }
                if dt(d.args).len > 0 { anth_block_delta(ev, idx, "input_json_delta", "partial_json", dt(d.args)); }
            },
        }
    }
}

// The final response (to_json_anthropic), or the stream's last events
// (to_json_anthropic_stream), with the whole message in prev_*.
fn anth_final() {
    let n_calls = n_prev_calls;
    let stop_reason = if stop_type == Stop.Word || stop_type == Stop.Eos { if n_calls > 0 { "tool_use" } else { "end_turn" } } else { "max_tokens" };
    var stop_seq: u8[>..] = [];
    if stopping_word.len > 0 { jdoc::put_str(stop_seq, stopping_word); } else { stop_seq.append("null"); }
    let has_thinking = prev_reasoning.len > 0;
    let has_text = prev_content.len > 0;
    if !t_stream {
        var o: u8[>..] = [];
        o.push('{');
        ks(o, "id", t_cmpl_id);
        ks(o, "type", "message");
        ks(o, "role", "assistant");
        k(o, "content");
        o.push('[');
        var first = true;
        fn add_block(b: const u8[:]) {
            if !first { o.push(','); }
            first = false;
            o.append(b);
        }
        if has_thinking { add_block(str("{\"type\":\"thinking\",\"thinking\":", str_of_json(prev_reasoning), ",\"signature\":\"\"}")); }
        if has_text { add_block(str("{\"type\":\"text\",\"text\":", str_of_json(prev_content), "}")); }
        for i in n_calls {
            var input: u8[>..] = [];
            let v = jdoc::parse(nth(prev_calls, 3 * i + 1));
            if v >= 0 { jdoc::dump(input, v); } else { input.append("{}"); }
            add_block(str("{\"type\":\"tool_use\",\"id\":", str_of_json(nth(prev_calls, 3 * i + 2)), ",\"name\":",
                      str_of_json(nth(prev_calls, 3 * i)), ",\"input\":", input, "}"));
        }
        o.push(']');
        ks(o, "model", model_name);
        ks(o, "stop_reason", stop_reason);
        kraw(o, "stop_sequence", stop_seq);
        k(o, "usage");
        anth_usage(o, n_gen);
        k(o, "timings");
        stats_json(o);
        o.push('}');
        respond_with(200, "application/json; charset=utf-8", o);
        return;
    }
    // the diffs left, each block started again where they have one, as llama-server does
    var ev: u8[>..] = [];
    var thinking_started = false;
    var text_started = false;
    var calls_started: i64[>..] = [];
    let text_idx = if has_thinking { 1 } else { 0 };
    for d in diffs {
        match d.kind {
            Reasoning => {
                if !thinking_started {
                    anth_block_start(ev, 0, "{\"type\":\"thinking\",\"thinking\":\"\"}");
                    thinking_started = true;
                }
                anth_block_delta(ev, 0, "thinking_delta", "thinking", dt(d.text));
            },
            Content => {
                if !text_started {
                    anth_block_start(ev, text_idx, "{\"type\":\"text\",\"text\":\"\"}");
                    text_started = true;
                }
                anth_block_delta(ev, text_idx, "text_delta", "text", dt(d.text));
            },
            Call => {
                let idx = text_idx + (if has_text { 1 } else { 0 }) + d.idx;
                if !contains(calls_started, d.idx) {
                    var b: u8[>..] = [];
                    b.append("{\"type\":\"tool_use\"");
                    ks(b, "id", nth(prev_calls, 3 * d.idx + 2));
                    ks(b, "name", nth(prev_calls, 3 * d.idx));
                    b.push('}');
                    anth_block_start(ev, idx, b);
                    calls_started.push(d.idx);
                }
                if dt(d.args).len > 0 { anth_block_delta(ev, idx, "input_json_delta", "partial_json", dt(d.args)); }
            },
        }
    }
    if has_thinking {
        anth_block_delta(ev, 0, "signature_delta", "signature", "");
        anth_block_stop(ev, 0);
    }
    if has_text { anth_block_stop(ev, text_idx); }
    for i in n_calls { anth_block_stop(ev, text_idx + (if has_text { 1 } else { 0 }) + i); }
    var d: u8[>..] = [];
    d.append("{\"type\":\"message_delta\",\"delta\":{");
    ks(d, "stop_reason", stop_reason);
    kraw(d, "stop_sequence", stop_seq);
    d.push('}');
    k(d, "usage");
    d.push('{');
    ki(d, "output_tokens", n_gen);
    d.push('}');
    k(d, "timings");
    stats_json(d);
    d.push('}');
    sse_event(ev, "message_delta", d);
    sse_event(ev, "message_stop", "{\"type\":\"message_stop\"}");
    send_raw(ev);
}

//
// the OpenAI Responses API (/v1/responses): the request converted to a chat
// completion's (server_chat_convert_responses_to_chatcmpl), the response as a
// Responses object (to_json_oaicompat_resp), its stream as named events
//

var resp_id: u8[>..] = [];          // the response's ids (oai_resp_id, ..._reasoning_id, ..._message_id)
var resp_rs_id: u8[>..] = [];
var resp_msg_id: u8[>..] = [];
var resp_created = false;           // the stream's response.created sent (task_result_state)
var resp_fc_id: u8[>..] = [];       // the id of the last tool call begun

// The request's body as a chat completion's, parsed.
fn responses_body() -> i64 {
    let body = body_json();
    let bad = ErrorKind.InvalidRequest;
    if !jdoc::contains(body, "input") { fail(bad, "'input' is required"); }
    if jdoc::get_str(body, "previous_response_id", "").len > 0 { fail(bad, "llama.cpp does not support 'previous_response_id'."); }
    let input = jdoc::get(body, "input");
    var conv = Members {};
    members_load(conv, body);
    members_erase(conv, "input");

    // the messages: those done, as JSON joined by commas, and the last, which
    // items may still merge into
    var msgs: u8[>..] = [];
    var last = Members {};
    var has_last = false;
    fn next_msg() {
        if has_last {
            if msgs.len > 0 { msgs.push(','); }
            members_dump(last, msgs);
        }
        last.keys.clear();
        last.vals.clear();
        has_last = true;
    }
    // the elements, joined by commas, appended to the array arr (another value becomes an array)
    fn array_plus(arr: const u8[:], elems: const u8[:]) -> u8[>..] {
        guard arr.len > 0 && arr[0] == '[' else { return str("[", elems, "]"); }
        if elems.len == 0 { return str(arr); }
        if arr == "[]" { return str("[", elems, "]"); }
        return str(arr[..arr.len - 1], ",", elems, "]");
    }
    fn text_part(t: const u8[:]) -> u8[>..] { str("{\"text\":", t, ",\"type\":\"text\"}") }

    if jdoc::contains(body, "instructions") {
        next_msg();
        members_set(last, "role", "\"system\"");
        members_set(last, "content", str_of_json(jdoc::get_str(body, "instructions", "")));
        members_erase(conv, "instructions");
    }

    if jdoc::is_str(input) {
        next_msg();
        members_set(last, "role", "\"user\"");
        members_set(last, "content", dumped(input));
    } else if jdoc::is_arr(input) {
        for ii in jdoc::len(input) {
            let item = jdoc::at(input, ii);
            let merge_prev = has_last && members_get(last, "role") == "\"assistant\"";
            let content = jdoc::get(item, "content");
            // a string content is one input_text part
            let str_content = jdoc::is_str(content);
            let arr_content = str_content || jdoc::is_arr(content);
            let n_content = if str_content { 1 } else { jdoc::len(content) };
            let role = jdoc::get(item, "role");
            let type_v = jdoc::get(item, "type");
            let ty = jdoc::str_of(type_v);
            fn is_str_member(name: const u8[:]) -> bool { jdoc::is_str(jdoc::get(item, name)) }
            if arr_content && jdoc::is_str(role) && (jdoc::str_of(role) == "user" || jdoc::str_of(role) == "system" || jdoc::str_of(role) == "developer") {
                var parts: u8[>..] = [];
                for ci in n_content {
                    if parts.len > 0 { parts.push(','); }
                    if str_content { parts.append(text_part(dumped(content))); continue; }
                    let part = jdoc::at(content, ci);
                    let pty = jdoc::get_str(part, "type", "");
                    if pty == "input_text" {
                        let t = jdoc::get(part, "text");
                        if t < 0 { fail(bad, "'Input text' requires 'text'"); }
                        parts.append(text_part(dumped(t)));
                    } else if pty == "input_image" {
                        let url = jdoc::get(part, "image_url");
                        if url < 0 { fail(bad, "'image_url' is required"); }
                        parts.append(str("{\"image_url\":{\"url\":", dumped(url), "},\"type\":\"image_url\"}"));
                    } else if pty == "input_file" {
                        fail(bad, "'input_file' is not supported by llamacpp at this moment");
                    } else {
                        fail(bad, "'type' must be one of 'input_text', 'input_image', or 'input_file'");
                    }
                }
                next_msg();
                members_load(last, item);
                members_erase(last, "type");
                members_erase(last, "status");
                members_set(last, "content", str("[", parts, "]"));
            } else if jdoc::is_str(role) && jdoc::str_of(role) == "assistant" && jdoc::is_str(type_v) && ty == "message" {
                var parts: u8[>..] = [];
                for ci in if arr_content { n_content } else { 0 } {
                    if parts.len > 0 { parts.push(','); }
                    if str_content { parts.append(text_part(dumped(content))); continue; }
                    let part = jdoc::at(content, ci);
                    let pty = jdoc::get_str(part, "type", "");
                    if pty == "output_text" || pty == "input_text" {
                        let t = jdoc::get(part, "text");
                        if !jdoc::is_str(t) { fail(bad, "'Output text' requires 'text'"); }
                        parts.append(text_part(dumped(t)));
                    } else if pty == "refusal" {
                        let r = jdoc::get(part, "refusal");
                        if !jdoc::is_str(r) { fail(bad, "'Refusal' requires 'refusal'"); }
                        parts.append(str("{\"refusal\":", dumped(r), ",\"type\":\"refusal\"}"));
                    } else {
                        fail(bad, "'type' must be one of 'output_text' or 'refusal'");
                    }
                }
                if merge_prev {
                    members_set(last, "content", array_plus(members_get(last, "content"), parts));
                } else {
                    next_msg();
                    members_load(last, item);
                    members_erase(last, "status");
                    members_erase(last, "type");
                    members_set(last, "content", str("[", parts, "]"));
                }
            } else if is_str_member("arguments") && is_str_member("call_id") && is_str_member("name") && jdoc::is_str(type_v) && ty == "function_call" {
                let call = str("{\"function\":{\"arguments\":", dumped(jdoc::get(item, "arguments")), ",\"name\":", dumped(jdoc::get(item, "name")),
                               "},\"id\":", dumped(jdoc::get(item, "call_id")), ",\"type\":\"function\"}");
                if merge_prev {
                    members_set(last, "tool_calls", array_plus(members_get(last, "tool_calls"), call));
                } else {
                    next_msg();
                    members_set(last, "role", "\"assistant\"");
                    members_set(last, "tool_calls", str("[", call, "]"));
                }
            } else if is_str_member("call_id") && (is_str_member("output") || jdoc::is_arr(jdoc::get(item, "output"))) && jdoc::is_str(type_v) && ty == "function_call_output" {
                let output = jdoc::get(item, "output");
                var out_content: u8[>..] = [];
                if jdoc::is_str(output) {
                    out_content.append(dumped(output));
                } else {
                    out_content.push('[');
                    for oi in jdoc::len(output) {
                        let o = jdoc::at(output, oi);
                        let oty = jdoc::get(o, "type");
                        if oty < 0 { fail(bad, "Output of tool call missing 'type' field"); }
                        let ot = jdoc::str_of(oty);
                        if !jdoc::is_str(oty) || (ot != "input_text" && ot != "input_image") { fail(bad, "Output of tool call should be 'Input text' or 'Input image'"); }
                        var om = Members {};
                        members_load(om, o);
                        if ot == "input_text" {
                            members_set(om, "type", "\"text\"");
                        } else {
                            let url = jdoc::get(o, "image_url");
                            if url < 0 { fail(bad, "'image_url' is required"); }
                            members_set(om, "type", "\"image_url\"");
                            members_set(om, "image_url", str("{\"url\":", dumped(url), "}"));
                        }
                        if oi > 0 { out_content.push(','); }
                        members_dump(om, out_content);
                    }
                    out_content.push(']');
                }
                next_msg();
                members_set(last, "content", out_content);
                members_set(last, "role", "\"tool\"");
                members_set(last, "tool_call_id", dumped(jdoc::get(item, "call_id")));
            } else if jdoc::is_arr(jdoc::get(item, "summary")) && jdoc::is_str(type_v) && ty == "reasoning" {
                if !arr_content { fail(bad, "item['content'] is not an array"); }
                if n_content == 0 { fail(bad, "item['content'] is empty"); }
                let text = if str_content { content } else { jdoc::get(jdoc::at(content, 0), "text") };
                if !jdoc::is_str(text) { fail(bad, "item['content']['text'] is not a string"); }
                if merge_prev {
                    members_set(last, "reasoning_content", dumped(text));
                } else {
                    next_msg();
                    members_set(last, "role", "\"assistant\"");
                    members_set(last, "content", "[]");
                    members_set(last, "reasoning_content", dumped(text));
                }
            } else {
                fail(bad, "Cannot determine type of 'item'");
            }
        }
    } else {
        fail(bad, "'input' must be a string or array of objects");
    }
    if has_last {
        if msgs.len > 0 { msgs.push(','); }
        members_dump(last, msgs);
    }
    members_set(conv, "messages", str("[", msgs, "]"));

    if jdoc::contains(body, "tools") {
        let tools = jdoc::get(body, "tools");
        if !jdoc::is_arr(tools) { fail(bad, "'tools' must be an array of objects"); }
        var ts: u8[>..] = [];
        for i in jdoc::len(tools) {
            let t = jdoc::at(tools, i);
            let tty = jdoc::get_str(t, "type", "");
            if tty != "function" {
                // non-function Responses tools have no Chat Completions equivalent
                log(str("unsupported Responses tool type '", tty, "' skipped"));
                continue;
            }
            var tm = Members {};
            members_load(tm, t);
            members_erase(tm, "type");
            if !jdoc::contains(t, "strict") { members_set(tm, "strict", "true"); }
            if ts.len > 0 { ts.push(','); }
            ts.append("{\"type\":\"function\",\"function\":");
            members_dump(tm, ts);
            ts.push('}');
        }
        members_erase(conv, "tools");
        if ts.len > 0 { members_set(conv, "tools", str("[", ts, "]")); }
    }
    let mot = jdoc::get(body, "max_output_tokens");
    if mot >= 0 {
        members_erase(conv, "max_output_tokens");
        members_set(conv, "max_tokens", dumped(mot));
    }
    let reasoning = jdoc::get(body, "reasoning");
    if reasoning >= 0 {
        // only the effort, so far
        let effort = jdoc::get(reasoning, "effort");
        if effort >= 0 { members_set(conv, "reasoning_effort", dumped(effort)); }
        members_erase(conv, "reasoning");
    }
    let text = jdoc::get(body, "text");
    if text >= 0 {
        if !jdoc::is_obj(text) { fail(bad, "'text' must be an object"); }
        members_erase(conv, "text");
        let format = jdoc::get(text, "format");
        if format >= 0 {
            if !jdoc::is_obj(format) { fail(bad, "'text.format' must be an object"); }
            let fty = jdoc::get_str(format, "type", "");
            if fty == "json_schema" {
                var fm = Members {};
                members_load(fm, format);
                members_erase(fm, "type");
                var schema: u8[>..] = [];
                members_dump(fm, schema);
                members_set(conv, "response_format", str("{\"type\":\"json_schema\",\"json_schema\":", schema, "}"));
            } else if fty == "json_object" || fty == "text" {
                members_set(conv, "response_format", dumped(format));
            } else if fty.len > 0 {
                fail(bad, "'text.format.type' must be one of 'text', 'json_object', or 'json_schema'");
            }
        }
    }
    // llama.cpp's parameters (seed, min_p...) under extra_params, merged into the body
    let extra = jdoc::get(body, "extra_params");
    if extra >= 0 {
        members_erase(conv, "extra_params");
        if jdoc::is_obj(extra) {
            for i in jdoc::len(extra) { members_set(conv, jdoc::key(extra, i), dumped(jdoc::at(extra, i))); }
        }
    }
    var out: u8[>..] = [];
    members_dump(conv, out);
    let v = jdoc::parse(out);
    assert(v >= 0);
    return v;
}

// responses_incomplete_reason: why the response is incomplete, or none
fn resp_incomplete_reason() -> const u8[:] {
    return match stop_type {
        LimitToken => "max_output_tokens",
        LimitContext => "context_limit",
        LimitIndent => "indentation_limit",
        LimitTime => "time_limit",
        None, Eos, Word => "",
    };
}

// server_task_result_cmpl_partial::to_json_oaicompat_resp: the events of a
// chunk, with the blocks started before it and whether the message has
// reasoning so far; the last event's data gets the timings
fn resp_events(ev: u8[>..]&, created0: bool, has_reasoning: bool, with_stats: bool) {
    var thinking_started = anth_thinking_started;
    var text_started = anth_text_started;
    var fc_id: u8[>..] = [];
    fc_id.append(resp_fc_id);
    let text_idx = if has_reasoning { 1 } else { 0 };
    // each event's name and data, ended by NULs
    var list: u8[>..] = [];
    fn add(name: const u8[:], data: const u8[:]) {
        list.append(name);
        list.push(0);
        list.append(data);
        list.push(0);
    }
    fn in_progress(name: const u8[:]) {
        var d: u8[>..] = [];
        d.push('{');
        ks(d, "type", name);
        k(d, "response");
        d.push('{');
        ks(d, "id", resp_id);
        ks(d, "object", "response");
        ks(d, "status", "in_progress");
        d.append("}}");
        add(name, d);
    }
    if !created0 {
        in_progress("response.created");
        in_progress("response.in_progress");
    }
    for df in diffs {
        match df.kind {
            Reasoning => {
                guard dt(df.text).len > 0 else { continue; }
                if !thinking_started {
                    var d: u8[>..] = [];
                    d.append("{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{");
                    ks(d, "id", resp_rs_id);
                    d.append(",\"summary\":[],\"type\":\"reasoning\",\"content\":[],\"encrypted_content\":\"\",\"status\":\"in_progress\"}}");
                    add("response.output_item.added", d);
                    thinking_started = true;
                }
                var d: u8[>..] = [];
                d.append("{\"type\":\"response.reasoning_text.delta\",\"output_index\":0,\"content_index\":0");
                ks(d, "delta", dt(df.text));
                ks(d, "item_id", resp_rs_id);
                d.push('}');
                add("response.reasoning_text.delta", d);
            },
            Content => {
                guard dt(df.text).len > 0 else { continue; }
                if !text_started {
                    var d: u8[>..] = [];
                    d.append("{\"type\":\"response.output_item.added\"");
                    ki(d, "output_index", text_idx);
                    d.append(",\"item\":{\"content\":[]");
                    ks(d, "id", resp_msg_id);
                    d.append(",\"role\":\"assistant\",\"status\":\"in_progress\",\"type\":\"message\"}}");
                    add("response.output_item.added", d);
                    var p: u8[>..] = [];
                    p.append("{\"type\":\"response.content_part.added\"");
                    ks(p, "item_id", resp_msg_id);
                    ki(p, "output_index", text_idx);
                    p.append(",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\"}}");
                    add("response.content_part.added", p);
                    text_started = true;
                }
                var d: u8[>..] = [];
                d.append("{\"type\":\"response.output_text.delta\"");
                ks(d, "item_id", resp_msg_id);
                ki(d, "output_index", text_idx);
                ki(d, "content_index", 0);
                ks(d, "delta", dt(df.text));
                d.push('}');
                add("response.output_text.delta", d);
            },
            Call => {
                let idx = text_idx + (if text_started { 1 } else { 0 }) + df.idx;
                if dt(df.name).len > 0 {
                    var d: u8[>..] = [];
                    d.append("{\"type\":\"response.output_item.added\"");
                    ki(d, "output_index", idx);
                    d.append(",\"item\":{");
                    d.append("\"id\":");
                    jdoc::put_str(d, str("fc_", dt(df.id)));
                    ks(d, "arguments", "");
                    ks(d, "call_id", str("call_", dt(df.id)));
                    ks(d, "name", dt(df.name));
                    ks(d, "type", "function_call");
                    ks(d, "status", "in_progress");
                    d.append("}}");
                    add("response.output_item.added", d);
                    fc_id.clear();
                    fc_id.append(dt(df.id));
                }
                if dt(df.args).len > 0 {
                    var d: u8[>..] = [];
                    d.append("{\"type\":\"response.function_call_arguments.delta\"");
                    ks(d, "delta", dt(df.args));
                    ks(d, "item_id", str("fc_", fc_id));
                    ki(d, "output_index", idx);
                    d.push('}');
                    add("response.function_call_arguments.delta", d);
                }
            },
        }
    }
    let n = list_count(list) / 2;
    for i in n {
        let name = nth(list, 2 * i);
        let data = nth(list, 2 * i + 1);
        if i == n - 1 && with_stats {
            var d: u8[>..] = [];
            d.append(data[..data.len - 1]);
            k(d, "timings");
            stats_json(d);
            d.push('}');
            sse_event(ev, name, d);
        } else {
            sse_event(ev, name, data);
        }
    }
}

fn resp_usage(o: u8[>..]&) {
    o.push('{');
    ki(o, "input_tokens", n_prompt);
    ki(o, "output_tokens", n_gen);
    ki(o, "total_tokens", n_gen + n_prompt);
    k(o, "input_tokens_details");
    o.push('{');
    ki(o, "cached_tokens", stats.cache_n);
    o.append("}}");
}

// The final response (to_json_oaicompat_resp), or the stream's last events
// (to_json_oaicompat_resp_stream), with the whole message in prev_*.
fn resp_final() {
    let reason = resp_incomplete_reason();
    let incomplete = reason.len > 0;
    let n_calls = n_prev_calls;
    let message_incomplete = incomplete && n_calls == 0;
    let reasoning_incomplete = message_incomplete && prev_content.len == 0;
    fn status_of(inc: bool) -> const u8[:] { if inc { "incomplete" } else { "completed" } }
    let t = unix_time();
    let details: u8[>..] = if incomplete { str("{\"reason\":\"", reason, "\"}") } else { "null" };
    let completed_at: u8[>..] = if incomplete { "null" } else { str(t) };
    let rs_id: u8[>..] = if t_stream { str(resp_rs_id) } else { str("rs_", random_string()) };
    var reasoning_item: u8[>..] = [];
    if prev_reasoning.len > 0 {
        reasoning_item.push('{');
        ks(reasoning_item, "id", rs_id);
        reasoning_item.append(",\"summary\":[],\"type\":\"reasoning\",\"content\":[{");
        ks(reasoning_item, "text", prev_reasoning);
        reasoning_item.append(",\"type\":\"reasoning_text\"}],\"encrypted_content\":\"\"");
        ks(reasoning_item, "status", status_of(reasoning_incomplete));
        reasoning_item.push('}');
    }
    var part: u8[>..] = [];
    part.append("{\"type\":\"output_text\",\"annotations\":[],\"logprobs\":[]");
    ks(part, "text", prev_content);
    part.push('}');
    fn call_item(i: i64) -> u8[>..] {
        let id = nth(prev_calls, 3 * i + 2);
        var c: u8[>..] = [];
        c.push('{');
        ks(c, "id", str("fc_", id));
        ks(c, "type", "function_call");
        ks(c, "status", status_of(incomplete && i + 1 == n_calls));
        ks(c, "arguments", nth(prev_calls, 3 * i + 1));
        ks(c, "call_id", str("call_", id));
        ks(c, "name", nth(prev_calls, 3 * i));
        c.push('}');
        return c;
    }
    var output: u8[>..] = [];
    fn add_output(item: const u8[:]) {
        if output.len > 0 { output.push(','); }
        output.append(item);
    }
    if !t_stream {
        if reasoning_item.len > 0 { add_output(reasoning_item); }
        if prev_content.len > 0 {
            var m: u8[>..] = [];
            m.append("{\"content\":[");
            m.append(part);
            m.push(']');
            ks(m, "id", str("msg_", random_string()));
            ks(m, "role", "assistant");
            ks(m, "status", status_of(message_incomplete));
            ks(m, "type", "message");
            m.push('}');
            add_output(m);
        }
        for i in n_calls { add_output(call_item(i)); }
        var o: u8[>..] = [];
        o.push('{');
        kraw(o, "completed_at", completed_at);
        ki(o, "created_at", t);
        ks(o, "id", resp_id);
        ks(o, "model", model_name);
        ks(o, "object", "response");
        kraw(o, "output", str("[", output, "]"));
        ks(o, "status", status_of(incomplete));
        kraw(o, "incomplete_details", details);
        k(o, "usage");
        resp_usage(o);
        o.push('}');
        respond_with(200, "application/json; charset=utf-8", o);
        return;
    }
    var ev: u8[>..] = [];
    fn item_done(idx: i64, item: const u8[:]) {
        var d: u8[>..] = [];
        d.append("{\"type\":\"response.output_item.done\"");
        ki(d, "output_index", idx);
        kraw(d, "item", item);
        d.push('}');
        sse_event(ev, "response.output_item.done", d);
    }
    var idx = 0;
    if reasoning_item.len > 0 {
        item_done(idx, reasoning_item);
        add_output(reasoning_item);
        idx++;
    }
    if prev_content.len > 0 {
        var d: u8[>..] = [];
        d.append("{\"type\":\"response.output_text.done\"");
        ks(d, "item_id", resp_msg_id);
        ki(d, "output_index", idx);
        ki(d, "content_index", 0);
        ks(d, "text", prev_content);
        d.push('}');
        sse_event(ev, "response.output_text.done", d);
        var p: u8[>..] = [];
        p.append("{\"type\":\"response.content_part.done\"");
        ks(p, "item_id", resp_msg_id);
        ki(p, "output_index", idx);
        ki(p, "content_index", 0);
        kraw(p, "part", part);
        p.push('}');
        sse_event(ev, "response.content_part.done", p);
        var m: u8[>..] = [];
        m.push('{');
        ks(m, "type", "message");
        ks(m, "status", status_of(message_incomplete));
        ks(m, "id", resp_msg_id);
        kraw(m, "content", str("[", part, "]"));
        ks(m, "role", "assistant");
        m.push('}');
        item_done(idx, m);
        add_output(m);
        idx++;
    }
    for i in n_calls {
        let c = call_item(i);
        if !(incomplete && i + 1 == n_calls) {
            var d: u8[>..] = [];
            d.append("{\"type\":\"response.function_call_arguments.done\"");
            ks(d, "item_id", str("fc_", nth(prev_calls, 3 * i + 2)));
            ki(d, "output_index", idx);
            ks(d, "arguments", nth(prev_calls, 3 * i + 1));
            d.push('}');
            sse_event(ev, "response.function_call_arguments.done", d);
        }
        item_done(idx, c);
        add_output(c);
        idx++;
    }
    let name = if incomplete { "response.incomplete" } else { "response.completed" };
    var d: u8[>..] = [];
    d.push('{');
    ks(d, "type", name);
    k(d, "response");
    d.push('{');
    ks(d, "id", resp_id);
    ks(d, "object", "response");
    ki(d, "created_at", t);
    kraw(d, "completed_at", completed_at);
    ks(d, "status", status_of(incomplete));
    kraw(d, "incomplete_details", details);
    ks(d, "model", model_name);
    kraw(d, "output", str("[", output, "]"));
    k(d, "usage");
    resp_usage(d);
    d.push('}');
    k(d, "timings");
    stats_json(d);
    d.push('}');
    sse_event(ev, name, d);
    send_raw(ev);
}

fn str_of_json(t: const u8[:]) -> u8[>..] {
    var d: u8[>..] = [];
    jdoc::put_str(d, t);
    return d;
}

// A file of --path, for a GET of path ("/" is index.html): false if there
// is none. Paths that climb out of the directory are refused.
fn serve_file(path: const u8[:]) -> bool {
    guard find(path, "..") < 0 && find(path, "\\") < 0 else { return false; }
    var file: u8[>..] = [];
    file.append(static_dir);
    file.append(if path == "/" { "/index.html" } else { path });
    var data: u8[>..] = [];
    guard read_file(file, data) else { return false; }
    respond_with(200, content_type_of(file), data);
    return true;
}

fn content_type_of(file: const u8[:]) -> const u8[:] {
    if ends_with(file, ".html") { return "text/html; charset=utf-8"; }
    if ends_with(file, ".js") || ends_with(file, ".mjs") { return "text/javascript; charset=utf-8"; }
    if ends_with(file, ".css") { return "text/css; charset=utf-8"; }
    if ends_with(file, ".json") { return "application/json; charset=utf-8"; }
    if ends_with(file, ".webmanifest") { return "application/manifest+json"; }
    if ends_with(file, ".svg") { return "image/svg+xml"; }
    if ends_with(file, ".png") { return "image/png"; }
    if ends_with(file, ".ico") { return "image/x-icon"; }
    if ends_with(file, ".woff2") { return "font/woff2"; }
    if ends_with(file, ".txt") { return "text/plain; charset=utf-8"; }
    return "application/octet-stream";
}

// middleware_validate_api_key's 401, its body as the middleware writes it
fn respond_unauthorized() {
    respond_with(401, JSON_TYPE, "{\"error\":{\"message\":\"Invalid API Key\",\"type\":\"authentication_error\",\"code\":401}}");
}

// A request's path under --api-prefix, as the routes see it, and whether it is
// under it (the routes are registered with the prefix before them)
fn unprefixed(path: const u8[:], prefix: const u8[:]) -> u8[>..], bool {
    guard prefix.len > 0 else { return str(path), true; }
    guard starts_with(path, prefix) && path.len > prefix.len && path[prefix.len] == '/' else { return str(path), false; }
    return str(path[prefix.len..]), true;
}

// middleware_validate_api_key: any of --api-key's keys, from Authorization
// (maybe after "Bearer "), else X-Api-Key; not for the public endpoints
fn authorized() -> bool {
    let keys = arg::params.api_keys;
    guard keys.len > 0 else { return true; }
    let p = net::path();
    if p == "/health" || p == "/v1/health" || p == "/" { return true; }
    var key = net::header("Authorization");
    if key.len == 0 { key = net::header("X-Api-Key"); }
    if starts_with(key, "Bearer ") { key = key[7..]; }
    var start = 0;
    for c, k in keys {
        if c != 0 { continue; }
        if keys[start..k] == key { return true; }
        start = k + 1;
    }
    srv_log("operator()", "unauthorized: Invalid API Key");
    return false;
}

//
// text to speech: /tts, and the OpenAI speech API (/v1/audio/speech,
// /audio/speech: convert_speech_to_tts), spoken by the mmproj's generator
// on a slot (handle_tts_impl). llama-server steps a slot's speech between
// the other slots' batches; here the speech is generated whole once the
// request has its slot, the other slots waiting meanwhile (ADR 0036). The
// audio is the same, and a stream its one chunk, as Kokoro's and Soprano's
// pipelines send it.
//

// std::stoll's out_of_range (a 500) rather than its invalid_argument (a
// 400): a number is there, too large
fn stoll_has_digits(t: const u8[:]) -> bool {
    var i = 0;
    while i < t.len && (t[i] == ' ' || (t[i] >= '\t' && t[i] <= '\r')) { i++; }
    if i < t.len && (t[i] == '+' || t[i] == '-') { i++; }
    return i < t.len && t[i] >= '0' && t[i] <= '9';
}

// parse_tts_body: a form's fields arrive as strings, the numbers and stream get their types back
fn tts_body() -> i64 {
    let body = body_json();
    guard jdoc::is_obj(body) else { return body; }
    // std::stoll, std::stof
    fn to_int(name: const u8[:]) {
        let v = jdoc::get(body, name);
        guard jdoc::is_str(v) else { return; }
        var used = 0;
        let x = number::c_stoll(jdoc::str_of(v), 10, used);
        if used < 0 { fail(if stoll_has_digits(jdoc::str_of(v)) { ErrorKind.Server } else { ErrorKind.InvalidRequest }, "stoll"); }
        jdoc::set_int(v, x);
    }
    fn to_num(name: const u8[:]) {
        let v = jdoc::get(body, name);
        guard jdoc::is_str(v) else { return; }
        var used = 0;
        let x = arg::c_stof(jdoc::str_of(v), used);
        if used == 0 { fail(ErrorKind.InvalidRequest, "stof"); }
        if used < 0 { fail(ErrorKind.Server, "stof"); }
        jdoc::set_num(v, x);
    }
    to_int("top_k");
    to_int("n_predict");
    to_int("max_tokens");
    to_int("seed");
    to_int("flow_steps");
    to_num("top_p");
    to_num("temperature");
    to_num("repeat_penalty");
    to_num("repetition_penalty");
    to_num("speed");
    to_num("loudness");
    to_num("cfg_scale");
    let st = jdoc::get(body, "stream");
    if jdoc::is_str(st) { jdoc::set_bool(st, jdoc::str_of(st) == "true"); }
    return body;
}

// convert_speech_to_tts: the OpenAI request as /tts's; true when it asks for a stream
fn convert_speech(body: i64) -> bool {
    // a custom voice is given as {"id": "..."}
    let voice = jdoc::get(body, "voice");
    if jdoc::is_obj(voice) {
        let id = str(jdoc::get_str(voice, "id", ""));
        jdoc::set_str(voice, id);
    }
    // the default of the OpenAI API is mp3, which has no encoder here; "pcm" is /tts's pcm16
    let rf = jdoc::get(body, "response_format");
    let format = str(jdoc::get_str(body, "response_format", "wav"));
    if format == "pcm" { jdoc::set_str(rf, "pcm16"); }
    else if format == "wav" { if rf >= 0 { jdoc::set_str(rf, "wav"); } }
    else { fail(ErrorKind.InvalidRequest, "Only 'wav' and 'pcm' response_format are supported for speech"); }
    let sf = jdoc::get_str(body, "stream_format", "");
    var stream = false;
    if sf == "audio" { stream = true; }
    else if sf.len > 0 { fail(ErrorKind.InvalidRequest, "Only 'audio' stream_format is supported for speech"); }
    if jdoc::get_str(body, "instructions", "").len > 0 {
        srv_log("convert_speech_to_tts", "'instructions' is not supported for speech and is ignored");
    }
    return stream;
}

// mtmd_helper_gen_audio_set_input's checks of the delivery: 2 (an invalid input) when the
// generator cannot take them; Kokoro and tiny-voca take a speed, Soprano none of them
fn tts_input_ok(speed: f32, loudness: f32, cfg_scale: f32, flow_steps: i64) -> bool {
    fn finite(x: f32) -> bool { return x == x && x - x == 0.0; }
    if !finite(speed) || speed <= 0.0 || !finite(loudness) || loudness > 0.0 {
        write_stderr("mtmd_helper_gen_audio: speed must be > 0 and loudness < 0 LUFS (0 = model default)\n");
        return false;
    }
    if speed != 1.0 && tts_kind != TtsKind.Kokoro && tts_kind != TtsKind.TinyVoca && tts_kind != TtsKind.Reverb {
        write_stderr("mtmd_helper_gen_audio: the model does not support speed\n");
        return false;
    }
    if loudness != 0.0 {
        write_stderr("mtmd_helper_gen_audio: the model does not support loudness\n");
        return false;
    }
    if !finite(cfg_scale) || cfg_scale < 0.0 {
        write_stderr("mtmd_helper_gen_audio: cfg_scale must be > 0 (0 = model default)\n");
        return false;
    }
    if cfg_scale != 0.0 {
        write_stderr("mtmd_helper_gen_audio: the model does not support cfg_scale\n");
        return false;
    }
    if flow_steps != 0 && tts_kind != TtsKind.Reverb {
        write_stderr("mtmd_helper_gen_audio: the model does not support flow_steps\n");
        return false;
    }
    return true;
}

// The generator's predefined voices (mtmd_gen_audio_get_info's n_voices, mtmd_gen_audio_voice_name,
// mtmd_gen_audio_get_voice): Kokoro's tensors, LFM3-Audio's two named in its prompt; Soprano has none
fn tts_n_voices() -> i64 {
    return match tts_kind { Kokoro, TinyVoca, Chatterbox, Pocket, Reverb => mtmd::kokoro_n_voices(), Lfm3 => 2, _ => 0 };
}
fn tts_voice_name(i: i64) -> const u8[:] {
    return if tts_kind == TtsKind.Lfm3 { mtmd::gen_voice_name(tts_lfm3, i) } else { mtmd::kokoro_voice_name(tts_gen, i) };
}
fn tts_has_voice(v: const u8[:]) -> bool {
    return if tts_kind == TtsKind.Lfm3 { mtmd::gen_find_voice(tts_lfm3, v).len > 0 } else { mtmd::kokoro_has_voice(v) };
}

// write_wav16_header with the "unknown length" sentinel: a stream's WAV (LFM3-Audio's)
fn wav16_stream_header(out: u8[>..]&, rate: i64) {
    fn u16le(v: i64) { out.push((v & 0xFF) as! u8); out.push(((v >> 8) & 0xFF) as! u8); }
    fn u32le(v: i64) { u16le(v & 0xFFFF); u16le((v >> 16) & 0xFFFF); }
    out.append("RIFF");
    u32le(0xFFFFFFFF);
    out.append("WAVEfmt ");
    u32le(16);
    u16le(1);
    u16le(1);
    u32le(rate);
    u32le(rate * 2);
    u16le(2);
    u16le(16);
    out.append("data");
    u32le(0xFFFFFFFF);
}

// pcm_f32_to_s16: each sample clamped to [-1, 1], times 32767, rounded half away from zero (lround)
fn pcm_s16(pcm: const f32[:], out: u8[>..]&) {
    for x0 in pcm {
        let x: f32 = max(-1.0, min(1.0, x0)) * 32767.0;
        let d: f64 = x;
        let r: i64 = if d >= 0.0 { floor(d + 0.5) as! i64 } else { -(floor(-d + 0.5) as! i64) };
        out.push((r & 0xFF) as! u8);
        out.push(((r >> 8) & 0xFF) as! u8);
    }
}

// Soprano (soprano_gen_audio_pipeline) on slot s's sequence: "[STOP] [TEXT]" the text
// "[START]" through the backbone, then a token sampled at each step and fed back, the
// hidden state before it a frame of features, until an end of generation or max_frames;
// the frames through the mmproj's Vocos. An error's message, empty when it spoke.
fn tts_soprano(s: i64, prompt: const u8[:], sp: sampler::Params, max_frames: i64, pcm: f32[>..]&) -> const u8[:] {
    let text = mtmd::find_special_token("[TEXT]");
    let start = mtmd::find_special_token("[START]");
    let stop = mtmd::find_special_token("[STOP]");
    if text == vocab::TOKEN_NULL || start == vocab::TOKEN_NULL || stop == vocab::TOKEN_NULL {
        write_stderr("mtmd_helper_gen_audio: incompatible soprano vocabulary\n");
        return "failed to process TTS prompt";
    }
    var toks: i32[>..] = [];
    tokenize(prompt, false, false, toks);
    if toks.len == 0 || toks.len + 3 >= c.n_ctx_seq {
        write_stderr("mtmd_helper_gen_audio: soprano prompt does not fit in the context\n");
        return "failed to process TTS prompt";
    }
    var seq: i32[>..] = [];
    seq.push(stop);
    seq.push(text);
    seq.append(toks);
    seq.push(start);
    let n_embd = m.hp.n_embd as i64;
    let bit: u64 = 1 << s;
    var pos = 0;
    var logits: f32[>..] = [];
    // a batch, its last token output (the context outputs every hidden state)
    fn decode(tk: const i32[:]) {
        var ps: i64[>..] = [];
        var seqs: u64[>..] = [];
        for t in tk.len {
            ps.push(pos + t);
            seqs.push(bit);
        }
        let outs: i32[1] = [(tk.len - 1) as! i32];
        context::decode_all_outputs(c, m, tk, ps, seqs, logits, outs, c.n_ubatch);
        pos += tk.len;
    }
    var at = 0;
    while at < seq.len {
        let n = min(n_batch, seq.len - at);
        decode(seq[at..at + n]);
        at += n;
    }
    var tch = sampler::Chain { .. };
    sampler::init(tch, sp);
    var cands: sampler::Cand[>..] = [];
    var sampled: i32 = 0;
    fn sample() {
        sampled = sampler::sample(tch, cands, logits);
    }
    sample();
    var h_state: f32[>..] = [];
    h_state.append(context::embd_out[context::embd_out.len - n_embd..]);
    var features: f32[>..] = [];
    var n_frames = 0;
    while n_frames < max_frames {
        if sampled < 0 || sampled >= vocab::n_tokens() { return "TTS generation failed"; }
        if vocab::is_eog(sampled) || pos >= c.n_ctx_seq { break; }
        features.append(h_state);
        let one: i32[1] = [sampled];
        decode(one);
        h_state.clear();
        h_state.append(context::embd_out[context::embd_out.len - n_embd..]);
        n_frames++;
        sample();
    }
    if features.len < 2 * n_embd {
        write_stderr("mtmd_helper_gen_audio: soprano needs at least two generated frames\n");
        return "failed to finalize TTS output";
    }
    if !mtmd::soprano_gen_wav(tts_gen, features, pcm) { return "failed to finalize TTS output"; }
    return "";
}

fn route_tts(oai: bool) {
    let body = tts_body();
    reset_task(ResponseKind.None);
    let stream_asked = oai && convert_speech(body);
    guard tts_kind != TtsKind.None else { fail(ErrorKind.NotSupported, "this server does not support audio generation"); }
    let input = str(jdoc::get_str(body, "input", jdoc::get_str(body, "prompt", "")));
    if input.len == 0 { fail(ErrorKind.InvalidRequest, "\"input\" must be a non-empty string"); }
    let response_format = str(jdoc::get_str(body, "response_format", "wav"));
    let pcm16 = response_format == "pcm16";

    // eval_tts_schema: the server's sampling, a repetition penalty of 1.05, the request's fields
    var sp = base_sp;
    sp.penalty_repeat = 1.05;
    let top_k = num_i(body, 0, 0, I32_MAX, "top_k");
    let top_p = num_f(body, 0.0, 0.0, 1.0, "top_p");
    let temp = num_f(body, -1.0, 0.0, F_INF, "temperature");
    var seed = base_sp.seed;
    {
        let v, name = field(body, "seed");
        if v >= 0 {
            want_num(v, name);
            seed = (int_val(v) & 0xFFFFFFFF) as! u32;
        }
    }
    let speed = num_f(body, 1.0, -F_MAX, F_MAX, "speed");
    let loudness = num_f(body, 0.0, -F_MAX, F_MAX, "loudness");
    let cfg_scale = num_f(body, 0.0, -F_MAX, F_MAX, "cfg_scale");
    let flow_steps = num_i_hard(body, 0, 0, 1024, "flow_steps");
    let n_predict = num_i_hard(body, -1, -1, I32_MAX, "n_predict", "max_tokens");
    sp.penalty_repeat = num_f(body, sp.penalty_repeat, -F_MAX, F_MAX, "repeat_penalty", "repetition_penalty");
    let stream = if stream_asked { true } else { flag(body, false, "stream") };

    // the text through the "tts" template, with the language and the voice (a speaker reference none)
    let lang = str(jdoc::get_str(body, "lang", arg::params.tts_lang));
    let ref_file = if net::is_multipart_form_data() { form_file("speaker_ref") } else { -1 };
    let ref_b64 = str(jdoc::get_str(body, "speaker_ref_b64", ""));
    let has_speaker_ref = ref_file >= 0 || ref_b64.len > 0;
    var voice = str(jdoc::get_str(body, "voice", if has_speaker_ref { "" } else { arg::params.tts_voice }));
    let raw_prompt = jdoc::get_bool(body, "raw_prompt", false);
    var tts_text: u8[>..] = [];
    if !raw_prompt && !tts_prompt::render(input, lang, voice, tts_text) { fail(ErrorKind.Server, jinja::err); }
    // a model with predefined voices only speaks with one of them
    let n_voices = tts_n_voices();
    let voice_ref = voice.len > 0 && n_voices > 0;
    if voice_ref && !tts_has_voice(voice) {
        fail(ErrorKind.InvalidRequest, str("unknown voice \"", voice, "\", see \"voices\" in GET /props"));
    }
    // the template had the name as given, the generator takes the voice's own (mtmd_gen_audio_get_voice)
    if voice_ref && tts_kind != TtsKind.Lfm3 {
        let own = str(mtmd::kokoro_find_voice(voice));
        voice.clear();
        voice.append(own);
    }
    let prompt: const u8[:] = if tts_text.len > 0 { tts_text[..] } else { input[..] };
    sp.penalty_last_n = if n_predict > 0 { n_predict } else { 512 };
    sp.seed = seed;
    if top_k > 0 { sp.top_k = top_k; }
    if top_p > 0.0 { sp.top_p = top_p; }
    if temp >= 0.0 { sp.temp = temp; }

    // a speaker reference: an uploaded form file ("speaker_ref") or a base64 field ("speaker_ref_b64");
    // Kokoro and Soprano have no voice encoder, LFM3-Audio decodes it and ignores it (no voice conditioning)
    var ref_data: u8[>..] = [];
    if ref_file >= 0 {
        ref_data.append(net::form_content(ref_file));
    } else if ref_b64.len > 0 {
        if !base64::decode(ref_data, ref_b64) { fail(ErrorKind.InvalidRequest, "\"speaker_ref_b64\" is not valid base64"); }
    }
    if ref_data.len > 0 {
        if voice_ref { fail(ErrorKind.InvalidRequest, "\"voice\" and \"speaker_ref\" cannot be used together"); }
        if tts_kind != TtsKind.Chatterbox && tts_kind != TtsKind.Reverb && ((tts_kind != TtsKind.Lfm3 && tts_kind != TtsKind.Qwen3) || !mtmd::has_audio) { fail(ErrorKind.InvalidRequest, "this model has no voice encoder, \"speaker_ref\" cannot be used"); }
        var samples: f32[>..] = [];
        if !mtmd::decode_audio(ref_data, 16000, samples) { fail(ErrorKind.InvalidRequest, "failed to decode \"speaker_ref\""); }
    } else if !voice_ref && n_voices > 0 {
        // without a voice prompt the model produces near silence: the first voice is the default
        voice.clear();
        voice.append(tts_voice_name(0));
        srv_log("handle_tts_impl", str("no voice given, speaking with \"", voice, "\""));
    } else if !voice_ref {
        srv_log("handle_tts_impl", "no speaker reference provided, the model may behave randomly");
    }

    // the task on a slot (launch_slot_with_task): its prompt cleared, the generator's input checked
    t_id = new_id();
    t_n_posted = 1;
    let empty: i32[0] = [];
    let s = pick_slot(empty);
    if pick_update_cache && cache_on { update_prompt_cache(s, empty); }
    forget(s);
    slots[s].task = t_id;
    log(str("slot launch_slot_: id ", if s < 10 { " " } else { "" }, s, " | task ", t_id, " | processing task, is_child = 0"));
    // a launch the generator's input refuses leaves the slot unreleased (its t_last as it was);
    // a failure past it releases the slot
    if !tts_input_ok(speed, loudness, cfg_scale, flow_steps) {
        fail(ErrorKind.InvalidRequest, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log");
    }
    // process_tts_slots: the backbone's hidden states out
    context::set_embeddings(c, m, true);
    var pcm: f32[>..] = [];
    var rate = 0;
    let n_max = if n_predict != -1 { n_predict } else { base_n_predict };
    let max_frames = if n_max > 0 { n_max } else { 512 };
    match tts_kind {
        Kokoro => {
            if !mtmd::kokoro_speak(tts_gen, c, m, prompt, voice, seed, speed, pcm) { fail(ErrorKind.Server, "failed to process TTS prompt"); }
            rate = mtmd::KOK_SAMPLE_RATE;
        },
        TinyVoca => {
            var t_vocoder_us: i64 = 0;
            match mtmd::tv_speak(tts_gen, tts_tv_pro, tts_tv_aco, c, m, prompt, voice, seed, speed, pcm, t_vocoder_us) {
                1 => fail(ErrorKind.Server, "failed to process TTS prompt"),
                2 => fail(ErrorKind.Server, "TTS prompt processing failed"),
                3 => fail(ErrorKind.Server, "failed to finalize TTS output"),
                _ => {},
            }
            rate = mtmd::KOK_SAMPLE_RATE;
        },
        Soprano => {
            let e = tts_soprano(s, prompt, sp, max_frames, pcm);
            if e.len > 0 && e != "failed to process TTS prompt" { slots[s].used_at = clock_ns(); }
            if e.len > 0 { fail(ErrorKind.Server, e); }
            rate = mtmd::SOP_SAMPLE_RATE;
        },
        Lfm3 => {
            // the backbone's token is not used: speech reads its hidden state
            if ref_data.len > 0 { write_stderr("mtmd_helper_gen_audio: the model has no voice conditioning, the speaker file is ignored\n"); }
            if !mtmd::gen_set_input(tts_lfm3, prompt, seed, temp, s) { fail(ErrorKind.Server, "failed to process TTS prompt"); }
            var logits: f32[>..] = [];
            while mtmd::gen_step_prompt(c, m, n_batch, logits) > 0 {}
            var n_frames = 0;
            while n_frames < max_frames {
                guard mtmd::gen_step_frame(tts_lfm3, c, m, logits) else { break; }
                n_frames++;
            }
            mtmd::gen_flush(tts_lfm3);
            pcm.append(mtmd::gen_pcm);
            rate = mtmd::GEN_SAMPLE_RATE;
        },
        Chatterbox => {
            // the talker's tokens sampled and fed back on slot s's sequence, then S3Gen and HiFT;
            // a speaker clip's voice in place of a named one
            let fa = arg::params.flash_attn != arg::FaType.Disabled;
            mtmd::cbx_spk_rows.clear();
            if ref_data.len > 0 && !mtmd::cbx_encode_speaker(tts_gen, fa, ref_data) {
                write_stderr("mtmd_helper_gen_audio: speaker reference encoding failed\n");
                fail(ErrorKind.Server, "failed to process TTS prompt");
            }
            if !mtmd::cbx_set_input(tts_gen, c, m, prompt, if ref_data.len > 0 { "" } else { voice }, seed, s, lang) { fail(ErrorKind.Server, "failed to process TTS prompt"); }
            var logits: f32[>..] = [];
            while mtmd::cbx_step_prompt(c, m, n_batch, logits) > 0 {}
            var tch = sampler::Chain { .. };
            sampler::init(tch, sp);
            var cands: sampler::Cand[>..] = [];
            var sampled: i32 = 0;
            fn sample() {
                sampled = sampler::sample(tch, cands, logits);
            }
            sample();
            var n_frames = 0;
            while n_frames < max_frames {
                guard mtmd::cbx_step_gen(c, m, sampled, logits) else { break; }
                n_frames++;
                sample();
            }
            if !mtmd::cbx_flush(tts_gen, fa) { fail(ErrorKind.Server, "failed to finalize TTS output"); }
            pcm.append(mtmd::cbx_pcm);
            rate = mtmd::CBX_SAMPLE_RATE;
        },
        Pocket => {
            // each hidden state through the flow net, on slot s's sequence; the backbone's token
            // is sampled and not used; without "temperature" the noise keeps the model's
            let fa = arg::params.flash_attn != arg::FaType.Disabled;
            if !mtmd::pkt_set_input(tts_gen, m, prompt, voice, seed, temp, s) { fail(ErrorKind.Server, "failed to process TTS prompt"); }
            var logits: f32[>..] = [];
            while mtmd::pkt_step_prompt(c, m, n_batch, logits) > 0 {}
            var tch = sampler::Chain { .. };
            sampler::init(tch, sp);
            var cands: sampler::Cand[>..] = [];
            fn sample() {
                let tok = sampler::sample(tch, cands, logits);
            }
            sample();
            var n_frames = 0;
            while n_frames < max_frames {
                guard mtmd::pkt_step_gen(tts_gen, fa, c, m, logits) else { break; }
                n_frames++;
                sample();
            }
            mtmd::pkt_flush(tts_gen, fa);
            pcm.append(mtmd::pkt_pcm);
            rate = mtmd::PKT_SAMPLE_RATE;
        },
        Reverb => {
            // the passes over each piece's frames on slot s's sequence, then the codec;
            // the backbone's token is sampled once and not used
            // a speaker clip with its transcript in place of a voice, at the codec's rate
            var clip: f32[>..] = [];
            if ref_data.len > 0 && !mtmd::decode_audio(ref_data, mtmd::RVB_SAMPLE_RATE, clip) { fail(ErrorKind.InvalidRequest, "failed to decode \"speaker_ref\""); }
            let ref_text = str(jdoc::get_str(body, "speaker_ref_text", ""));
            let fa = arg::params.flash_attn != arg::FaType.Disabled;
            if !mtmd::rvb_set_input(tts_gen, c, m, prompt, voice, lang, seed, speed, s, flow_steps, clip, ref_text, fa) {
                fail(ErrorKind.Server, "failed to process TTS prompt");
            }
            var logits: f32[>..] = [];
            while mtmd::rvb_step_prompt(tts_gen, c, m, logits) > 0 {}
            var tch = sampler::Chain { .. };
            sampler::init(tch, sp);
            var cands: sampler::Cand[>..] = [];
            let tok = sampler::sample(tch, cands, logits);
            mtmd::rvb_decode_audio(tts_gen);
            pcm.append(mtmd::rvb_pcm);
            rate = mtmd::RVB_SAMPLE_RATE;
        },
        Qwen3 => {
            // the talker's token is the frame's first code, on slot s's sequence
            var spk: f32[>..] = [];
            if ref_data.len > 0 && !mtmd::q3_encode_speaker(ref_data, spk) { fail(ErrorKind.Server, "failed to process TTS prompt"); }
            let ref_text = str(jdoc::get_str(body, "speaker_ref_text", ""));
            if !mtmd::q3_set_input(m, prompt, lang, seed, top_k, top_p, s, spk, ref_text) { fail(ErrorKind.Server, "failed to process TTS prompt"); }
            var logits: f32[>..] = [];
            while mtmd::q3_step_prompt(c, m, n_batch, logits) > 0 {}
            var tch = sampler::Chain { .. };
            sampler::init(tch, sp);
            var cands: sampler::Cand[>..] = [];
            var sampled: i32 = 0;
            fn sample() {
                sampled = sampler::sample(tch, cands, logits);
            }
            sample();
            var n_frames = 0;
            while n_frames < max_frames {
                guard mtmd::q3_step_gen(c, m, sampled, logits) else { break; }
                n_frames++;
                sample();
            }
            mtmd::q3_flush();
            pcm.append(mtmd::q3_pcm);
            rate = mtmd::Q3_SAMPLE_RATE;
        },
        None => {},
    }
    slots[s].used_at = clock_ns();

    // raw LE samples; audio/L16 would imply 16-bit big-endian (RFC 2586)
    let pcm_type = str("audio/pcm;rate=", rate);
    let content_type = if pcm16 { str(pcm_type, ";encoding=signed-int;bits=16") }
                       else if response_format == "pcm" { str(pcm_type, ";encoding=float;bits=32") }
                       else { str("audio/wav") };
    var data: u8[>..] = [];
    if pcm16 { pcm_s16(pcm, data); }
    else if response_format == "pcm" { data.append(bytes_of(pcm)); }
    else if stream && (tts_kind == TtsKind.Lfm3 || tts_kind == TtsKind.Qwen3 || tts_kind == TtsKind.Chatterbox || tts_kind == TtsKind.Pocket) {
        // LFM3-Audio and Qwen3-TTS stream their frames as they come: a header of unknown length first
        wav16_stream_header(data, rate);
        pcm_s16(pcm, data);
    }
    else if !mtmd::write_wav16(data, pcm, rate) {
        write_stderr("mtmd_helper_gen_audio: output too large for WAV\n");
        fail(ErrorKind.Server, "failed to finalize TTS output");
    }
    // a stream: the audio in one chunk, as these generators give it
    reply_head(200, content_type, if stream { -1 } else { data.len });
    reply_part(data, true);
}

// Serves the request in raw, its head and body, on the main thread: all of
// it, or, for one that generates, as far as giving it a slot.
fn handle(raw: const u8[:]) {
    streaming = false;
    client_gone = false;
    marker_parts = false;
    vocab::byte_missed = false;
    let st = net::take_request(raw);
    if st > 0 { respond_error(ErrorKind.InvalidRequest, net::status_text(st)); return; }
    let method = net::method();
    log(str("request: ", method, " ", net::path()));
    guard take_form() else { return; }
    if !authorized() { respond_unauthorized(); return; }
    // --api-prefix: the routes under it, the rest not found
    let path, served = unprefixed(net::path(), arg::params.api_prefix);
    guard served else { respond_error(ErrorKind.NotFound, "File Not Found"); return; }
    let get = method == "GET";
    let post = method == "POST";
    let del = method == "DELETE";
    if uses_model(method, path) {
        if sleeping { wake(); }
        t_last_task = time_ms();
    }
    fn body() {
        if get && (path == "/health" || path == "/v1/health") { respond_json("{\"status\":\"ok\"}"); }
        else if get && path == "/props" { route_props(); }
        else if post && path == "/props" { route_props_post(); }
        else if get && path == "/metrics" { route_metrics(); }
        else if get && (path == "/models" || path == "/v1/models") { route_models(); }
        else if get && path == "/models/sse" && !managed { route_models_sse_single(); }
        else if post && (path == "/completion" || path == "/completions") { route_completion(ResponseKind.None); }
        else if post && path == "/v1/completions" { route_completion(ResponseKind.OaiCmpl); }
        else if post && path == "/infill" { route_infill(); }
        else if post && (path == "/embedding" || path == "/embeddings") { route_embeddings(false); }
        else if post && path == "/v1/embeddings" { route_embeddings(true); }
        else if post && (path == "/rerank" || path == "/reranking" || path == "/v1/rerank" || path == "/v1/reranking") { route_rerank(); }
        else if post && (path == "/chat/completions" || path == "/v1/chat/completions") { route_chat(); }
        else if post && path == "/v1/chat/completions/control" { route_control(); }
        else if post && path == "/v1/messages" { route_chat_body(anthropic_body(), ResponseKind.Anthropic); }
        else if post && (path == "/v1/audio/transcriptions" || path == "/audio/transcriptions") { route_chat_body(transcriptions_body(), ResponseKind.OaiAsr); }
        else if post && path == "/tts" { route_tts(false); }
        else if post && (path == "/v1/audio/speech" || path == "/audio/speech") { route_tts(true); }
        else if post && (path == "/responses" || path == "/v1/responses") { route_chat_body(responses_body(), ResponseKind.OaiResp); }
        else if post && path == "/v1/messages/count_tokens" { route_count_tokens(anthropic_body(), ResponseKind.Anthropic); }
        else if post && (path == "/responses/input_tokens" || path == "/v1/responses/input_tokens") { route_count_tokens(responses_body(), ResponseKind.OaiResp); }
        else if post && (path == "/chat/completions/input_tokens" || path == "/v1/chat/completions/input_tokens") { route_count_tokens(body_json(), ResponseKind.OaiChat); }
        else if post && path == "/apply-template" { route_apply_template(); }
        else if post && path == "/tokenize" { route_tokenize(); }
        else if post && path == "/detokenize" { route_detokenize(); }
        else if get && path == "/slots" { route_slots_get(); }
        else if get && path == "/lora-adapters" { route_lora_get(); }
        else if get && path == "/v1/stream" { route_stream_get(); }
        else if post && path == "/v1/streams/lookup" { route_streams_lookup(); }
        else if del && path == "/v1/stream" { route_stream_delete(); }
        else if post && path == "/lora-adapters" { route_lora_post(); }
        else if post && starts_with(path, "/slots/") { route_slots(path[7..], raw); }
        else if is_disabled_feature(method, path) { respond_disabled(); }
        else if get && static_dir.len > 0 && serve_file(path) {}
        else { respond_error(ErrorKind.NotFound, "File Not Found"); }
    }
    t_n_posted = 0;
    exception::try<Fail>(body) { f =>
        n_tasks += t_n_posted;
        send_error(f.kind, fail_msg);
    };
}

//
// the threads: HTTP workers and the engine
//

// The engine's one job: a request, its head and body, in a shared blob,
// since a job must fit one mail message; and whether it generates, and so
// waits for a slot.
enum Job { Request { req: http::Shared, slot: bool } }
// What a request waits on: the engine, or nothing yet.
enum Use { None, Engine }
struct St { use: Use = Use.None }
struct App { engine: plod::Lane<Job, Use>, cors: Cors }
// The workers' CORS settings (--cors-*), flat for their threads; managed: a router's child
struct Cors { origins: u8[..4096], methods: u8[..256], headers: u8[..256], credentials: bool, loopback: bool, managed: bool,
              prefix: u8[..256] }

let JSON_TYPE = "application/json; charset=utf-8";
// The longest request body.
let MAX_BODY: i64 = 256 * 1024 * 1024;
// How long a worker waits for each piece of a response: a request may wait
// behind others, and a long prompt takes a while before its first token.
let WAIT_MS: i64 = 3600 * 1000;

// A request that generates, until a slot is free: where its response goes,
// and its job.
struct Waiting { reply: http::MailAddress, piece: i64, job: Job }
var waiting: Waiting[>..] = [];

// The request the engine serves now: where its response goes, in messages
// of at most reply_piece bytes, and its job, which the first one echoes.
// Then the head of the response, which goes in that first message.
var reply_to = http::MailAddress { .. };
var reply_piece: i64 = 0;
var reply_job = default<Job>();
var head_msg: u8[>..] = [];
var begun = false;

// Starts the response: status, Content-Type, and the body's length, -1 for
// one sent in pieces as it comes (events). The worker writes it.
fn reply_head(status: i64, content_type: const u8[:], length: i64) {
    head_msg = plod::echo_head(reply_job);
    format(head_msg, status, " ", length, "\n", content_type, "\n");
    begun = false;
}

// Sends data, the next part of the response's body, in messages of at most
// a mail message's size; last ends the response. False once the client has
// gone. A full mailbox is waited out.
fn reply_part(data: const u8[:], last: bool) -> bool {
    var at = 0;
    loop {
        var m: u8[>..] = [];
        var tag: i32 = if begun { plod::REPLY_CONT } else { 0 };
        if !begun { m.append(head_msg); }
        let n = min(data.len - at, max(reply_piece - m.len, 0));
        m.append(data[at..at + n]);
        at += n;
        if at < data.len || !last { tag |= plod::REPLY_MORE; }
        loop {
            let sent = http::mail_send(reply_to, tag, m);
            if sent == http::SENT { break; }
            guard sent == http::FULL else { return false; }
            sleep_ms(1);
        }
        begun = true;
        guard at < data.len else { return true; }
    }
}

// A whole response.
fn respond_with(status: i64, content_type: const u8[:], data: const u8[:]) {
    reply_head(status, content_type, data.len);
    reply_part(data, true);
}

// A job from a worker: its request served at once, unless it generates;
// then it waits its turn for a slot.
fn run(u: Job.Request, a: plod::Asked<Job>&) {
    a.replied = true;
    let w = Waiting { reply: a.reply, piece: a.piece, job: a.job };
    if u.slot { waiting.push(w); } else { serve(w); }
}

fn blob_of(job: Job) -> http::Shared {
    return match job { Request r => r.req };
}

// Serves the request of w, if its client still waits, with no other
// request's state in the globals.
fn serve(w: Waiting) {
    let req = blob_of(w.job);
    var raw: u8[>..] = [];
    http::shared_append(req, 0, http::shared_len(req), raw);
    http::shared_release(req);
    guard http::mail_live(w.reply) else { return; }
    // a request for a slot at work waits for it (queue_tasks.defer)
    let busy = asked_slot_busy(raw);
    if busy >= 0 {
        let r = deferred_raw.alloc_copy(raw);
        deferred.push(Deferred { reply: w.reply, piece: w.piece, job: w.job, slot: busy, at: deferred_raw.items.range_index(r), len: raw.len });
        return;
    }
    unload();
    reply_to = w.reply;
    reply_piece = w.piece;
    reply_job = w.job;
    handle(raw);
}

// The slot a request's id_slot asks for when it is at work, -1 otherwise
fn asked_slot_busy(raw: const u8[:]) -> i64 {
    let end = find(raw, "\r\n\r\n");
    guard end > 0 && find(raw[end..], "id_slot") >= 0 else { return -1; }
    jdoc::reset();
    let body = raw[end + 4..];
    guard jdoc::parse_error_of(body).len == 0 else { return -1; }
    let d = jdoc::parse(body);
    guard jdoc::is_obj(d) else { return -1; }
    let k = slot_by_id(requested_slot(d));
    return if k >= 0 && slots[k].busy { k } else { -1 };
}

// The engine's loop, until the workers stop: the jobs they sent taken, the
// requests that wait given the slots free, in their order, and a step for
// the slots at work. With none at work it waits for a job.
fn engine(box: http::Box) {
    let jobs = plod::Jobs<Job> { .. };
    t_last_task = time_ms();
    while !http::mail_stopped(box) {
        // nothing at work: a job to wait for, unless tasks or requests wait for a slot (or a deferred one
        // for a slot now free); or until it is time to sleep
        if !any_busy() && embd_tasks.len == 0 && waiting.len == 0 && !deferred_ready() {
            var ms: i64 = if sessions.len > 0 { max(1, sess_gc_at - unix_time()) * 1000 } else { -1 };
            if may_sleep() {
                let left = max(0, t_last_task + arg::params.sleep_idle_seconds * 1000 - time_ms());
                ms = if ms < 0 { left } else { min(ms, left) };
            }
            http::mail_wait(box, ms as! i32);
        }
        sess_gc();
        http::mail_take(box) { key, tag, bytes => plod::lane_job(jobs, bytes) { u, a => run(u, a); }; };
        // the tasks of embeddings requests at work first, then the requests that wait
        fn launch() { launch_embd_tasks(); }
        t_n_posted = 0;
        exception::try<Fail>(launch) { f =>
            n_tasks += t_n_posted;
            send_error(f.kind, fail_msg);
        };
        // a request for a slot wakes the server: it has none while it sleeps
        if sleeping && waiting.len > 0 { wake(); }
        var served = 0;
        while served < waiting.len && any_free() && !any_paused() { serve(waiting[served]); served++; }
        for i in waiting.len - served { waiting[i] = waiting[i + served]; }
        waiting.resize(waiting.len - served);
        serve_deferred();
        if any_busy() {
            step();
            t_last_task = time_ms();     // the time at work is not idle
        } else {
            metrics_flush_prompt();     // metrics_flush_idle
        }
        if may_sleep() && time_ms() - t_last_task >= arg::params.sleep_idle_seconds * 1000 { go_to_sleep(); }
    }
    end_sse();      // the /models/sse clients let go as the server stops
    http::mail_close(box);
}

//
// sleeping (--sleep-idle-seconds): after so long with nothing to do the
// server frees the model and all that goes with it (server_queue's
// start_loop, handle_sleeping_state); /health, /props, /metrics and /models
// answer meanwhile, /props and /models as they were then, and any other
// request that uses the model loads it again first
//

var sleeping = false;
var t_last_task = 0;            // ms: when the last request came or the last step ended
var cached_props: u8[>..] = [];
var cached_models: u8[>..] = [];

fn time_ms() -> i64 { ggml::time_us() / 1000 }     // ggml_time_ms

fn may_sleep() -> bool {
    return arg::params.sleep_idle_seconds > 0 && !sleeping && !any_busy() && waiting.len == 0 &&
           deferred.len == 0 && embd_tasks.len == 0;
}

// the routes that use the model (create_response() without bypass_sleep): a request for one wakes the server
fn uses_model(method: const u8[:], path: const u8[:]) -> bool {
    if method == "GET" { return path == "/slots" || path == "/lora-adapters"; }
    guard method == "POST" else { return false; }
    if starts_with(path, "/slots/") { return true; }
    for r in ["/props", "/completion", "/completions", "/v1/completions", "/infill", "/embedding", "/embeddings",
              "/v1/embeddings", "/rerank", "/reranking", "/v1/rerank", "/v1/reranking", "/chat/completions",
              "/v1/chat/completions", "/v1/chat/completions/control", "/v1/messages", "/responses", "/v1/responses",
              "/v1/messages/count_tokens", "/responses/input_tokens", "/v1/responses/input_tokens",
              "/chat/completions/input_tokens", "/v1/chat/completions/input_tokens", "/apply-template", "/tokenize",
              "/detokenize", "/lora-adapters", "/tts", "/v1/audio/speech", "/audio/speech", "/v1/audio/transcriptions",
              "/audio/transcriptions"] {
        if path == r { return true; }
    }
    return false;
}

fn go_to_sleep() {
    log("que    start_loop: entering sleeping state");
    sleeping = true;
    // update_cached_responses, then handle_sleeping_state
    cached_props.clear();
    props_json(cached_props, true);
    cached_models.clear();
    models_json(cached_models);
    if managed { notify_to_router("sleeping", ""); }
    notify_status("sleeping", "");
    log("srv  handle_sleep: server is entering sleeping state");
    unload_target();
    trim_memory();      // the pages the loading used, given back as the freed buffers are
}

fn wake() {
    log("que    start_loop: exiting sleeping state");
    log("srv  handle_sleep: server is exiting sleeping state");
    load_target(true);
    if managed { notify_to_router("ready", ""); }
    notify_status("loaded", "");
    sleeping = false;
    t_last_task = time_ms();
}

// destroy: what load_target made, the idle slots' prompts saved first
// (flush_prompt_cache), freed as llama-server frees them
fn unload_target() {
    flush_prompt_cache();
    for s in slots.len {
        forget(s);
        if slots[s].state_len > 0 { states.free_slice(state_of(s)); }
        if slots[s].params_len > 0 { slot_params.free_slice(slot_params.items[slots[s].params_at..slots[s].params_at + slots[s].params_len]); }
    }
    loaded = -1;
    while cache.len > 0 { drop_entry(cache.len - 1); }
    for b in spec_state { blob_free(b); }
    for b in spec_dstate { blob_free(b); }
    spec_state.clear();
    spec_dstate.clear();
    slots.clear();
    slot_lora.clear();
    slot_prompt_lora.clear();
    slot_acc_pos.clear();
    slot_tokens.clear();
    user_starts.clear();
    lora_global.clear();
    lora_disk.clear();
    disk_dir.clear();
    speculative::finish();
    if has_draft { qput(DraftCmd { op: DraftOp.Unload, .. }); }
    has_draft = false;
    if mm {
        if mtmd::has_audio {
            mtmd::free_clip(mtmd::aclip);
            mtmd::has_audio = false;
        }
        mtmd::free_clip(clip);
        mm = false;
    }
    match tts_kind {
        Kokoro, Soprano, Chatterbox, Pocket, Reverb => { mtmd::kokoro_free(tts_gen); },
        TinyVoca => {
            mtmd::kokoro_free(tts_gen);
            model::free(tts_tv_pro);
            model::free(tts_tv_aco);
        },
        Lfm3 => { mtmd::free_gen_audio(tts_lfm3); },
        Qwen3 => { mtmd::q3_free(); },
        None => {},
    }
    tts_kind = TtsKind.None;
    tts_audio_in = false;
    context::free(c);
    lora::free_all();
    model::free(m);
}

// A whole response from a worker, with the fields every response has.
fn answer(out: http::Reply, status: i32, content_type: const u8[:], data: const u8[:]) {
    http::begin(out, status, data.len);
    if content_type.len > 0 { http::field(out, "Content-Type", content_type); }
    http::send(out, data);
    http::end(out);
}

//
// CORS (server_http_context's pre-routing handler): the Access-Control-Allow-Origin
// of every answer, the preflights, and the cross-origin requests refused when
// --cors-origins is not "*"
//

// The field's value in a request's fields, "" without it (get_header_value)
fn field_value(fields: const u8[:], name: const u8[:]) -> const u8[:] {
    let v, has = http::field_in(fields, name);
    return if has { v } else { "" };
}

// Appends the CORS fields of an answer to the request with origin to out
fn cors_append(c: Cors, out: u8[>..]&, origin: const u8[:]) {
    if c.origins == "*" {
        // any origin: with credentials the field can't be "*", so the request's own origin is echoed back
        format(out, "Access-Control-Allow-Origin: ", if c.credentials { origin } else { "*" }, "\r\n");
    } else if c.origins != "localhost" {
        // a list of origins: the request's own when it is one of them, nothing otherwise
        var found = false;
        each_split(c.origins, ',') {
            if !found && origin.len > 0 && trim(it) == origin {
                format(out, "Access-Control-Allow-Origin: ", origin, "\r\nVary: Origin\r\n");
                found = true;
            }
        };
    }
}

// ipv4_is_loopback, addr_is_loopback: 127.0.0.0/8, ::1 or an IPv4 mapped 127.0.0.0/8
fn ipv4_is_loopback(a: const u8[:]) -> bool {
    var parts = 0;
    var first = -1;
    var ok = true;
    each_split(a, '.') {
        let v, vok = parse_int(it);
        if !vok || v < 0 || v > 255 { ok = false; }
        if parts == 0 { first = v; }
        parts++;
    };
    return ok && parts == 4 && first == 127;
}
fn addr_is_loopback(a: const u8[:]) -> bool {
    if starts_with(a, "::ffff:") { return ipv4_is_loopback(a[7..]); }
    return a == "::1" || ipv4_is_loopback(a);
}
// host_name: a Host value's name, lowercase, without its port and IPv6 brackets
fn host_name(host: const u8[:]) -> u8[>..] {
    if host.len > 0 && host[0] == '[' {
        let e = find(host, "]");
        return if e < 0 { str("") } else { lower_ascii(host[1..e]) };
    }
    let c = find(host, ":");
    return lower_ascii(if c >= 0 { host[..c] } else { host });
}

// server_setup_features' warning of a server any page may reach
fn cors_warning() {
    if arg::params.cors_origins == "*" && arg::params.api_keys.len == 0 {
        srv_log("server_setup", "security: no API key is set and CORS allows all origins (see https://github.com/ggml-org/llama.cpp/pull/25655)");
    }
}

// request_host_is_allowed: the DNS rebinding guard, a loopback connection's
// Host loopback or the host of an allowed origin (the connection's local
// address, which goose-http does not give: that of the first --host)
fn host_allowed(c: Cors, fields: const u8[:]) -> bool {
    guard c.loopback else { return true; }
    let host = field_value(fields, "host");
    let name = host_name(host);
    if name == "localhost" || name == "0.0.0.0" || name == "::" || addr_is_loopback(name) { return true; }
    let origins = c.origins[..];
    guard origins != "localhost" else { return false; }
    var yes = false;
    each_split(origins, ',') {
        let allowed = trim(it);
        let sep = find(allowed, "://");
        if sep >= 0 && lower_ascii(allowed[sep + 3..]) == lower_ascii(host) { yes = true; }
    };
    return yes;
}

// request_origin_is_allowed: the CSRF guard when --cors-origins is not "*"
fn origin_allowed(c: Cors, method: const u8[:], path: const u8[:], fields: const u8[:]) -> bool {
    let origins = c.origins[..];
    guard origins != "*" else { return true; }
    guard host_allowed(c, fields) else { return false; }
    let origin = field_value(fields, "origin");
    if origin.len > 0 {
        // same-origin, e.g. the UI opened through a LAN address
        let host = field_value(fields, "host");
        let sep = find(origin, "://");
        if host.len > 0 && sep >= 0 && lower_ascii(origin[sep + 3..]) == lower_ascii(host) { return true; }
        guard origins != "localhost" else { return false; }
        var yes = false;
        each_split(origins, ',') { if trim(it) == origin { yes = true; } };
        return yes;
    }
    // no Origin: a client that is not a browser, or a no-cors GET; cross-site, only a navigation to the UI
    let site = field_value(fields, "sec-fetch-site");
    if site == "cross-site" || site == "same-site" {
        return method == "GET" && field_value(fields, "sec-fetch-mode") == "navigate" && path == "/";
    }
    return true;
}

// A request's first call, on a worker: CORS preflights, /health, and every
// request while the model loads (503) answered here, so they don't wait on
// the engine; the rest sent to it.
fn route(cx) {
    let method = cx.req.method;
    let target = cx.req.target;
    let q = find(target, "?");
    let full = if q >= 0 { target[..q] } else { target };
    // --api-prefix: the workers' own routes (/health) under it too
    let path, served = unprefixed(full, cx.app.cors.prefix);
    let fields = cx.req.fields;
    let origin = field_value(fields, "origin");
    // a router's child has no API key, and the router strips the browsers' fields: only a browser sends them here
    let c = cx.app.cors;
    if c.managed && (origin.len > 0 || field_value(fields, "sec-fetch-site").len > 0 || field_value(fields, "sec-fetch-mode").len > 0) {
        srv_log("operator()", str("rejected browser request on router child: ", method, " ", full));
        answer(cx.out, 403, JSON_TYPE, "{\"error\":{\"message\":\"Browser requests must go through the router\",\"type\":\"permission_error\",\"code\":403}}");
        return;
    }
    // the CORS fields, in every answer to the request (cx.out.common), the later ones too (keep_fields)
    let common = cx.out.common;
    let at = cx.scratch.len;
    cx.scratch.append(common);
    cors_append(c, cx.scratch, origin);
    cx.out.common = cx.scratch[at..];
    defer { cx.out.common = common; }
    // a preflight: no API key, which browsers do not send with it
    if method == "OPTIONS" {
        http::begin(cx.out, 200, 0);
        http::field(cx.out, "Access-Control-Allow-Credentials", if c.credentials { "true" } else { "false" });
        http::field(cx.out, "Access-Control-Allow-Methods", c.methods);
        http::field(cx.out, "Access-Control-Allow-Headers", c.headers);
        http::field(cx.out, "Content-Type", "text/html");
        http::end(cx.out);
        return;
    }
    if !origin_allowed(c, method, full, fields) {
        srv_log("operator()", str("(CORS) rejected cross-origin request: ", method, " ", full, ", host = '", field_value(fields, "host"),
                                  "', origin = '", origin, "', sec-fetch-site = '", field_value(fields, "sec-fetch-site"), "'"));
        answer(cx.out, 403, JSON_TYPE, "{\"error\":{\"message\":\"Cross-origin request not allowed (see --cors-origins)\",\"type\":\"permission_error\",\"code\":403}}");
        return;
    }
    // while the model loads only /models/sse goes on, for its progress
    if net::ready() == 0 && !(method == "GET" && served && path == "/models/sse") {
        answer(cx.out, 503, JSON_TYPE, "{\"error\":{\"code\":503,\"message\":\"Loading model\",\"type\":\"unavailable_error\"}}");
        return;
    }
    // (under --api-prefix it is not public: the engine checks its key, as llama-server's public endpoints are the bare ones)
    if method == "GET" && served && c.prefix.len == 0 && (path == "/health" || path == "/v1/health") {
        answer(cx.out, 200, JSON_TYPE, "{\"status\":\"ok\"}");
        return;
    }
    let body = plod::body(cx, MAX_BODY);
    var raw: u8[>..] = [];
    format(raw, method, " ", target, " HTTP/1.1\r\n");
    raw.append(cx.req.fields);
    raw.append("\r\n");
    raw.append(body);
    let b, err = http::shared_put(raw, 1);
    guard err == 0 else { plod::fail(cx, 503, "unavailable"); }
    let slot = method == "POST" && (path == "/completion" || path == "/completions" || path == "/v1/completions" ||
                                    path == "/chat/completions" || path == "/v1/chat/completions" || path == "/v1/messages" || path == "/infill" ||
                                    path == "/embedding" || path == "/embeddings" || path == "/v1/embeddings" ||
                                    path == "/rerank" || path == "/reranking" || path == "/v1/rerank" || path == "/v1/reranking" ||
                                    path == "/responses" || path == "/v1/responses" ||
                                    path == "/v1/audio/transcriptions" || path == "/audio/transcriptions" ||
                                    path == "/tts" || path == "/v1/audio/speech" || path == "/audio/speech");
    let sent = plod::try_ask(cx, cx.app.engine, Job.Request { req: b, slot: slot }, WAIT_MS, 0);
    if sent != http::SENT {
        http::shared_release(b);
        plod::fail(cx, 503, "unavailable");
    }
    plod::keep_fields(cx, at, at + cx.out.common.len);
}

fn resume(u: Use.None, cx) { plod::fail(cx, 500, "not_waiting"); }

// The response's first message, from the engine: "status length\ntype\n"
// and the body's first bytes. The rest, if any, plod::serve sends on.
fn resume(u: Use.Engine, cx) {
    let n = plod::echo_len(cx.reply);
    guard n >= 0 else { plod::fail(cx, 502, "bad_reply"); }
    let m = cx.reply[plod::ECHO_HEAD + n..];
    let nl = find(m, "\n");
    guard nl > 0 else { plod::fail(cx, 502, "bad_reply"); }
    let line = m[..nl];
    let rest = m[nl + 1..];
    let nl2 = find(rest, "\n");
    guard nl2 >= 0 else { plod::fail(cx, 502, "bad_reply"); }
    let sp = find(line, " ");
    guard sp > 0 else { plod::fail(cx, 502, "bad_reply"); }
    let status, ok1 = parse_int(line[..sp]);
    let length, ok2 = parse_int(line[sp + 1..]);
    guard ok1 && ok2 else { plod::fail(cx, 502, "bad_reply"); }
    // the content type, then the other fields, each "Name: value", after tabs
    let fields = rest[..nl2];
    let tab = find(fields, "\t");
    let content_type = if tab >= 0 { fields[..tab] } else { fields };
    http::begin(cx.out, status as! i32, length);
    if content_type.len > 0 { http::field(cx.out, "Content-Type", content_type); }
    if tab >= 0 {
        let more = fields[tab + 1..];
        each_split(more, '\t') { f =>
            let colon = find(f, ": ");
            if colon > 0 { http::field(cx.out, f[..colon], f[colon + 2..]); }
        };
    }
    if length < 0 { http::field(cx.out, "Cache-Control", "no-cache"); }
    plod::relay_piece(cx.out, rest[nl2 + 1..], cx.more);
}

// The HTTP threads: the workers, until a signal stops them; then the
// engine's loop ends too.
thread_fn http_main(cfg: http::Config, app: App) {
    http::run(cfg, app, worker);
    plod::lane_stop(app.engine);
}

thread_fn worker(cfg: http::Config, lanes: App) {
    var app = lanes;
    let e = plod::serve(cfg, app, St { .. }) { cx =>
        if plod::resumed(cx) {
            plod::on_reply(cx) { resume(cx.state.use, cx); };
        } else {
            plod::route(cx) { route(cx); };
        }
    };
    if e.code != 0 { http::report(e); }
}

//
// startup
//

// common_get_gguf_info's is_enc_dec: the model file has "<arch>.decoder_start_token_id"
fn is_enc_dec_file(path: const u8[:]) -> bool {
    let g = gguf::init_from_file(path);
    guard g.p != 0 else { return false; }
    var yes = false;
    let a = gguf::find_key(g, "general.architecture");
    if a >= 0 && gguf::get_kv_type(g, a) == gguf::STRING {
        var arch: u8[>..] = [];
        gguf::get_val_str(g, a, arch);
        yes = arch.len > 0 && gguf::find_key(g, str(arch, ".decoder_start_token_id")) >= 0;
    }
    gguf::free(g);
    return yes;
}

// The engine's startup: the arguments, the model, its context and templates.
fn setup() {
    // a byte the vocabulary has no token for fails the request, not the server
    vocab::byte_miss_noted = true;
    // the draft model's worker, started before anything is loaded: it copies the globals as they are now
    if wants_draft() { draft_thread = thread_spawn(draft_worker); }
    let p = arg::params;
    var n_ctx = p.n_ctx;
    let n_threads = if p.n_threads > 0 { p.n_threads as! i32 } else { llama::default_threads() };   // postprocess_cpu_params
    var alias: u8[>..] = [];            // the first of the aliases
    for ch0 in p.model_alias { if ch0 == 0 { break; } alias.push(ch0); }
    let chat_template = p.chat_template;
    var n_slots = p.n_parallel;         // -1: llama-server's default
    var kv_unified = p.kv_unified;
    model_path.append(p.model_path);
    mmproj_path.append(p.mmproj_path);
    media_path.append(p.media_path);
    media_allow_private_urls = p.media_allow_private_urls;
    slot_save_path.append(p.slot_save_path);
    n_batch = p.n_batch;
    base_n_predict = p.n_predict;
    base_n_keep = p.n_keep;
    ctx_shift = p.ctx_shift;
    base_n_cache_reuse = p.n_cache_reuse;
    static_dir.append(p.public_path);
    n_ctx_checkpoints = p.n_ctx_checkpoints;
    checkpoint_min_step = p.checkpoint_min_step;
    cache_on = p.cache_ram_mib != 0;
    cache_limit_size = if p.cache_ram_mib < 0 { 0 } else { p.cache_ram_mib * 1024 * 1024 };
    cache_idle = p.cache_idle_slots;
    kv_preempt = p.kv_unified_preempt;
    use_jinja = p.use_jinja;
    chat_input_special = p.chat_input_special;
    cors_warning();
    if !chat_input_special {
        // the legacy template engine does not mark user input
        if !use_jinja {
            log("srv  server_setup: --no-chat-input-special is not compatible with --no-jinja");
            exit(1);
        }
        log("srv  server_setup: --no-chat-input-special is experimental and not a security feature, do not rely on it to prevent prompt injection");
    }
    reasoning_format = match p.reasoning_format {
        None => chat_render::ReasoningFormat.None, DeepseekLegacy => chat_render::ReasoningFormat.DeepseekLegacy,
        _ => chat_render::ReasoningFormat.Deepseek,
    };
    enable_thinking = p.enable_reasoning != 0;
    prefill_assistant = p.prefill_assistant;
    base_stops.append(p.antiprompt);
    base_grammar.append(p.grammar);
    base_grammar_type = p.grammar_type;
    base_json_schema.append(p.json_schema);
    var sp = p.sampling;
    // the server downloads the model (common_params_handle_models) itself
    download::resolve(model_path, mmproj_path, !p.no_mmproj);
    if model_path.len == 0 { die("--model is required"); }
    model_name.append(if alias.len > 0 { alias[..] } else { model_path[..] });
    rng_state ^= time_ns() as! u64;
    // get_media_marker: random, so that no text is taken for one, unless LLAMA_MEDIA_MARKER pins it
    if !env("LLAMA_MEDIA_MARKER", media_marker) || media_marker.len == 0 {
        media_marker.clear();
        media_marker.append(str("<__media_", random_string(), "__>"));
    }

    model::n_gpu_layers = p.n_gpu_layers;
    // the slots: llama-server's 4 by default, in one cache unified for them; those
    // of -np, a stream of the cache each unless -kvu (the model measured,
    // before the context is fitted to it)
    // server_prepare_params: an encoder-decoder model (common_get_gguf_info: its file names a decoder
    // start token) gets one slot; not one downloaded (-hf), which load_target refuses after loading it
    if p.model_path.len > 0 && n_slots != 1 && is_enc_dec_file(model_path) {
        srv_log("server_prepare_params", "encoder-decoder model, using n_parallel = 1");
        n_slots = 1;
    }
    if n_slots <= 0 {
        n_slots = 4;
        kv_unified = true;
    }
    if n_slots > 64 { die("at most 64 slots"); }
    // --kv-unified-per-slot sizes the KV pool, unless -c pins it (or -c 0 asks for the most)
    if p.kv_unified_per_slot > 0 && n_ctx == 0 && fit::min_ctx != fit::FULL {
        n_ctx = n_slots * p.kv_unified_per_slot;
        srv_log("server_prepare_params", str("--kv-unified-per-slot: sizing KV pool to n_parallel * kv_unified_per_slot = ", n_slots, " * ",
                                             p.kv_unified_per_slot, " = ", n_ctx));
    }
    unified_kv = kv_unified;
    n_slots_cfg = n_slots;
    n_threads_cfg = n_threads;
    n_ctx_cfg = n_ctx;
    load_target(false);
    sampler::apply_model_defaults(sp, m.meta);
    base_sp = sp;

    // the model's numbers for /models
    {
        model::ftype_name(model::ftype(m), ftype_name);     // llama_ftype_name(llama_model_ftype), maybe guessed
        model_size = model::size(m);
        n_params = model::n_params(m);
    }

    // the chat templates
    var tool_use: u8[>..] = [];
    if chat_template.len > 0 { tmpl_src.append(chat_template); }
    else if !sampler::meta_str(m.meta, "tokenizer.chat_template", tmpl_src) { tmpl_src.clear(); }
    if !sampler::meta_str(m.meta, "tokenizer.chat_template.tool_use", tool_use) { tool_use.clear(); }
    if vocab::special_bos_id != vocab::TOKEN_NULL { bos_text.append(piece(vocab::special_bos_id, true)); }
    if vocab::special_eos_id != vocab::TOKEN_NULL { eos_text.append(piece(vocab::special_eos_id, true)); }
    // the special tokens the chat parsers match by id (common_peg_tokens(vocab))
    {
        var pieces: const u8[:][>..] = [];
        var ids: i64[>..] = [];
        for id in vocab::n_tokens() {
            guard vocab::is_control(id) || vocab::is_user_defined(id) else { continue; }
            pieces.push(vocab::token_text(id));
            ids.push(id);
        }
        peg::set_tokens(pieces, ids);
    }
    let ts0, ok = chat_apply::init(tmpl_src, tool_use, bos_text, eos_text, vocab::add_bos, vocab::add_eos);
    ts = ts0;
    if !ok { die(str("failed to initialize the chat template: ", chat_apply::err)); }
    // thinking, unless --reasoning off, when the template supports it
    // (common_chat_templates_support_enable_thinking: a user's "test" applied with it)
    if enable_thinking {
        var msgs: chat_apply::Message[>..] = [];
        msgs.push(chat_apply::Message { role: "user", content: "test" });
        enable_thinking = use_jinja && chat_apply::apply(ts, chat_apply::Inputs {
            messages: msgs, add_generation_prompt: true, enable_thinking: true,
            reasoning_format: chat_render::ReasoningFormat.Deepseek, ..
        }) && chat_render::supports_thinking;
    }
    {
        // the preserve_reasoning kwarg: enabled by default when not given (the tool-use template's caps when there is one)
        let caps = if ts.has_tool_use { ts.tool_use.caps } else { ts.main.caps };
        let supported = caps.supports_preserve_reasoning;
        let specified = arg::params.preserve_reasoning_specified;
        let enabled = arg::kwm_get(arg::params.template_kwargs, "preserve_reasoning") == "true";
        if supported && !specified {
            srv_log("init", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)");
        }
        if supported && !enabled { srv_log("init", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve"); }
        if !supported && specified && enabled { srv_log("init", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect"); }
    }
    if tmpl_src.len == 0 { tmpl_src.append(chat_render::source(ts.main)); }
    tmpl_tool_src.append(tool_use);
    // the sources as the templates keep them: Jinja drops one newline at the end
    if ends_with(tmpl_src, "\n") { tmpl_src.pop(); }
    if ends_with(tmpl_tool_src, "\n") { tmpl_tool_src.pop(); }
}

// load_target (server_context's load_model): the model and its context, the
// draft model, the mmproj, the slots and the prompt cache; again when the
// server wakes up (resume), with what the first load settled (the context's
// size, ctx_shift), as llama-server's load_model is given the params it
// propagated back.
var n_slots_cfg = 0;
var n_threads_cfg: i32 = 0;
var n_ctx_cfg = 0;
fn load_target(resume: bool) {
    let p = arg::params;
    let n_slots = n_slots_cfg;
    // the draft worker waits for its model again, unless it quit (vocabs not compatible)
    if resume && wants_draft() && draft_thread < 0 { draft_thread = thread_spawn(draft_worker); }
    set_load_stages(draft_thread >= 0, mmproj_path.len > 0);
    for k in 3 { load_t_last[k] = 0; }
    text_progress(0.0);
    c.n_threads = n_threads_cfg;
    c.n_ubatch = min(n_batch, p.n_ubatch);
    arg::context_params(c);
    c.unified = unified_kv && n_slots > 1;
    c.n_seq_max = n_slots;
    // a token of each slot, and its draft (server_output_limits)
    c.n_outputs_max = min(n_slots * (1 + speculative::n_max(arg::spec)), n_batch);
    // embeddings: every token of a batch is output; the context's pooling, and its rows for the slots
    // some TTS models decode with the embeddings of the whole batch
    if arg::params.embedding || (mmproj_path.len > 0 && mtmd::has_gen_audio(mmproj_path)) { c.n_outputs_max = n_batch; }
    c.n_pool = max(64, n_slots);
    // the mmproj's worst-case memory on the GPU kept free too (mtmd_get_memory_usage), once:
    // on a resume the target still holds it
    if !resume && fit::enabled && mmproj_path.len > 0 && !mtmd::has_gen_audio(mmproj_path) {
        fit::extra_target = mtmd::mmproj_fit_usage(mmproj_path, 1, arg::params.flash_attn != arg::FaType.Disabled, p.mmproj_use_gpu);
    }
    // no -c: the context the model was trained with, for each stream, fitted to the memory (common_fit_params)
    let n_ctx_fit = fit::apply(c, model_path, n_ctx_cfg);
    n_ctx_cfg = n_ctx_fit;
    model::load_reporting(m, model_path, text_progress);
    // the LoRA adapters, before the context (common_init_result): without them, no context
    if !adapters::load(m) || !adapters::context_ok(c, m) {
        adapters::no_context();
        write_stderr(str("srv    load_model: failed to create_context with model '", model_path, "'\n"));
        write_stderr("srv          main: exiting due to model loading error\n");
        exit(1);
    }
    lora_global.append(arg::params.lora_scales);
    lora_disk.append(lora_global);
    c.pooling = context::resolve_pooling(arg::params.pooling_type, m.hp);
    // a guided model: each slot's sequence has its unconditioned pair, in one unified cache (common_init_from_params)
    if m.hp.classifier_free_guidance {
        unified_kv = true;
        c.unified = true;
        c.n_seq_max = n_slots * 2;
    }
    context::init(c, m, n_ctx_fit);
    {
        // the capping itself is n_ctx_slot's; here it is reported
        let per_slot = p.kv_unified_per_slot;
        if per_slot > 0 && c.n_ctx_seq > per_slot {
            srv_log("load_model", str("capping per-slot context (", c.n_ctx_seq, ") to --kv-unified-per-slot (", per_slot, ")"));
        } else if per_slot > c.n_ctx_seq {
            srv_log("load_model", str("--kv-unified-per-slot (", per_slot, ") exceeds the per-slot pool capacity (", c.n_ctx_seq,
                                      ") - cap has no effect, slots are limited to ", c.n_ctx_seq,
                                      " (raise the KV pool with -c, or unset -c to size it to n_parallel * kv_unified_per_slot)"));
        }
        let capped = if per_slot > 0 { min(c.n_ctx_seq, per_slot) } else { c.n_ctx_seq };
        if capped > m.hp.n_ctx_train {
            srv_log("load_model", str("the slot context (", capped, ") exceeds the training context of the model (", m.hp.n_ctx_train, ") - capping"));
        }
    }
    if model::has_encoder(m) && n_slots != 1 {
        write_stderr("srv    load_model: encoder-decoder models only support one slot (-np 1)\n");
        write_stderr("srv          main: exiting due to model loading error\n");
        exit(1);
    }
    // the control vectors (common_init_from_params); when they cannot be set, it returns with the
    // context as it is, before the adapters are applied and its warmup, and the server goes on without them
    if cvec::apply(m) {
        adapters::apply();
        if p.warmup { warmup(); }
    }
    cache_limit_tokens = c.n_ctx;      // the prompt cache's token limit: the context's cells (server_prompt_cache(cache_ram_mib, n_ctx))
    // the draft model, before the mmproj and the prompt cache, whose files name its context
    start_draft(n_slots);
    tts_kind = TtsKind.None;
    tts_chat = true;
    if mmproj_path.len > 0 && mtmd::has_gen_audio(mmproj_path) &&
       (mtmd::is_kokoro(mmproj_path) || mtmd::is_soprano(mmproj_path) || mtmd::is_tiny_voca(mmproj_path) || mtmd::is_chatterbox(mmproj_path) ||
        mtmd::is_pockettts(mmproj_path) || mtmd::is_reverb(mmproj_path)) {
        // a speech generator and no encoder (mtmd_init_from_file); the model's "tts" template and dictionaries
        tts_kind = if mtmd::is_kokoro(mmproj_path) { TtsKind.Kokoro } else if mtmd::is_soprano(mmproj_path) { TtsKind.Soprano }
                   else if mtmd::is_chatterbox(mmproj_path) { TtsKind.Chatterbox } else if mtmd::is_pockettts(mmproj_path) { TtsKind.Pocket }
                   else if mtmd::is_reverb(mmproj_path) { TtsKind.Reverb } else { TtsKind.TinyVoca };
        if tts_kind == TtsKind.Chatterbox || tts_kind == TtsKind.Reverb {
            // its speaker encoder is the mmproj's audio input (llama-server's warning; not ported)
            write_stderr("init_audio: audio input is in experimental stage and may have reduced quality:\n    https://github.com/ggml-org/llama.cpp/discussions/13759\n");
            tts_audio_in = true;
        }
        if tts_kind == TtsKind.TinyVoca {
            // its letter-to-sound model, and its frame stacks as text models of their own
            mtmd::tv_load(tts_gen, tts_tv_pro, tts_tv_aco, mmproj_path, c.n_threads, p.mmproj_use_gpu);
        } else if tts_kind == TtsKind.Pocket {
            mtmd::pkt_load(tts_gen, mmproj_path, c.n_threads, p.mmproj_use_gpu);
        } else {
            mtmd::kokoro_load(tts_gen, mmproj_path, c.n_threads, p.mmproj_use_gpu, tts_kind == TtsKind.Kokoro);
        }
        log(str("loaded multimodal model, '", mmproj_path, "'"));
        var tmpl: u8[>..] = [];
        tts_chat = sampler::meta_str(m.meta, "tokenizer.chat_template", tmpl);
        tts_prompt::load(m.meta);
        if ctx_shift {
            ctx_shift = false;
            write_stderr("warning: ctx_shift is not supported by multimodal, it will be disabled\n");
        }
        if base_n_cache_reuse > 0 {
            base_n_cache_reuse = 0;
            write_stderr("warning: cache_reuse is not supported by multimodal, it will be disabled\n");
        }
    } else if mmproj_path.len > 0 && mtmd::has_gen_audio(mmproj_path) && mtmd::is_qwen3tts(mmproj_path) {
        // Qwen3-TTS: its speech generator, and its speaker encoder as the mmproj's audio input
        clip.flash_attn = arg::params.flash_attn != arg::FaType.Disabled;
        mtmd::load_clip_reporting(clip, mmproj_path, c.n_threads, p.mmproj_use_gpu, mmproj_progress);
        if mtmd::load_audio_encoder(clip) {
            write_stderr("init_audio: audio input is in experimental stage and may have reduced quality:\n    https://github.com/ggml-org/llama.cpp/discussions/13759\n");
        }
        tts_kind = TtsKind.Qwen3;
        mtmd::q3_load(mmproj_path, c.n_threads, p.mmproj_use_gpu, arg::params.flash_attn != arg::FaType.Disabled);
        var tmpl: u8[>..] = [];
        tts_chat = sampler::meta_str(m.meta, "tokenizer.chat_template", tmpl);
        tts_prompt::load(m.meta);
        log(str("loaded multimodal model, '", mmproj_path, "'"));
        mm = true;
        if !chat_input_special { die("--no-chat-input-special with a multimodal model: not ported yet"); }
        if ctx_shift {
            ctx_shift = false;
            write_stderr("warning: ctx_shift is not supported by multimodal, it will be disabled\n");
        }
        if base_n_cache_reuse > 0 {
            base_n_cache_reuse = 0;
            write_stderr("warning: cache_reuse is not supported by multimodal, it will be disabled\n");
        }
    } else if mmproj_path.len > 0 {
        clip.flash_attn = arg::params.flash_attn != arg::FaType.Disabled;
        mtmd::load_clip_reporting(clip, mmproj_path, c.n_threads, p.mmproj_use_gpu, mmproj_progress);
        mtmd::set_text_rope(m.hp.rope_type);
        if model::has_encoder(m) { mtmd::set_encoder_decoder(model::decoder_start_token(m)); }
        if mtmd::load_audio_encoder(clip) {
            write_stderr("init_audio: audio input is in experimental stage and may have reduced quality:\n    https://github.com/ggml-org/llama.cpp/discussions/13759\n");
        }
        let n_embd_mmproj = if clip.proj != mtmd::Projector.Unknown { mtmd::n_mmproj_embd(clip) } else { mtmd::n_mmproj_embd(mtmd::aclip) };
        if n_embd_mmproj != model::n_embd_inp(m.hp) {
            write_stderr(str("mismatch between text model (n_embd = ", model::n_embd_inp(m.hp), ") and mmproj (n_embd = ", n_embd_mmproj, ")\n"));
            write_stderr("hint: you may be using wrong mmproj\n");
            die(str("failed to load multimodal model, '", mmproj_path, "'"));
        }
        // LFM3-Audio's speech generator beside the encoders
        if mtmd::has_gen_audio(mmproj_path) {
            tts_kind = TtsKind.Lfm3;
            mtmd::load_gen_audio(tts_lfm3, mmproj_path, c.n_threads, p.mmproj_use_gpu);
            var tmpl: u8[>..] = [];
            tts_chat = sampler::meta_str(m.meta, "tokenizer.chat_template", tmpl);
            tts_prompt::load(m.meta);
        }
        log(str("loaded multimodal model, '", mmproj_path, "'"));
        mm = true;
        // its prompt's parts tokenized one by one through mtmd (tokenize_chat_prompt's media path)
        if !chat_input_special { die("--no-chat-input-special with a multimodal model: not ported yet"); }
        if ctx_shift {
            ctx_shift = false;
            write_stderr("warning: ctx_shift is not supported by multimodal, it will be disabled\n");
        }
        if base_n_cache_reuse > 0 {
            base_n_cache_reuse = 0;
            write_stderr("warning: cache_reuse is not supported by multimodal, it will be disabled\n");
        }
    }
    if !context::can_shift(c, m) {
        if ctx_shift {
            write_stderr("warning: ctx_shift is not supported by this context, it will be disabled\n");
            ctx_shift = false;
        }
        if base_n_cache_reuse > 0 {
            base_n_cache_reuse = 0;
            write_stderr("warning: cache_reuse is not supported by this context, it will be disabled\n");
        }
    }
    if model_n_swa() == 0 && c.swa_full {
        arg::params.swa_full = false;
        c.swa_full = false;
        write_stderr("warning: swa_full is not supported by this model, it will be disabled\n");
    }
    // prompt sharing: the copy shares cells between two slots, which a shift would move for both
    {
        let reason: const u8[:] = if n_slots < 2 { "single slot" }
            else if !unified_kv { "it needs --kv-unified" }
            else if ctx_shift { "not compatible with --context-shift" }
            else if base_n_cache_reuse > 0 { "not compatible with --cache-reuse" }
            else if server_n_swa() > 0 { "not supported with a sliding window, it needs --swa-full" }
            else if !context::uses_kv_rows(c, m) { "the model does not use KV rows" }
            else if has_draft && !draft_kv_rows { "the draft model does not use KV rows" }
            else { "" };
        can_share_prompt = reason.len == 0;
        // a part of a sequence can be copied only if all of its cells are kept
        share_prompt_exact = context::any_recurrent(m) || (has_draft && draft_recurrent);
        if can_share_prompt {
            log(str("srv    load_model: prompt sharing between slots is enabled", if share_prompt_exact { " (copy at the end of the shared tokens only)" } else { "" }));
        }
        else { log(str("srv    load_model: prompt sharing between slots is disabled: ", reason)); }
    }
    if p.cache_disk_path.len > 0 {
        if cache_on {
            log("srv    load_model: --cache-disk is experimental, its behavior and file format can change in the future");
            disk_on = true;
            disk_dir.append(p.cache_disk_path);
            disk_limit = if p.cache_disk_max_size_mib < 0 { 0 } else { p.cache_disk_max_size_mib * 1024 * 1024 };
            disk_min_tokens = p.cache_disk_min_tokens;
            disk_compat = disk_compat_of();
            disk_open();
        } else {
            log("srv    load_model: --cache-disk needs the prompt cache, it is ignored");
        }
    }
    for s in n_slots {
        slots.push(Slot { .. });
        spec_state.push(blob_alloc(0));
        spec_dstate.push(blob_alloc(0));
    }
    // each slot's LoRA config and its state's: the server's
    for s in n_slots { slot_lora.append(lora_global); slot_prompt_lora.append(lora_global); }
    slot_acc_pos.resize(n_slots * speculative::n_max(arg::spec), 0);
    if !resume { metrics.t_start = now_us(); }
    let spec_err = speculative::init(arg::spec, n_slots, has_draft);
    if spec_err.len > 0 { log(str("srv    load_model: failed to initialize speculative decoding context: ", spec_err)); }
    if speculative::impls.len > 0 && !context::state_supported(m) {
        die("--spec-type with this model's memory: not ported yet");
    }
    slot_tokens.resize(n_slots * c.n_ctx_seq, 0);
}

// The HTTP threads, started first, so that /health answers while the model
// loads; then the engine, on this thread, since only the program's first
// thread may hold the model's, vocab's and templates' references (spec
// §11.2): it loads them and serves the requests the workers send its box.
// The arguments (common/arg); only --host and --port matter to the workers.
//
// router mode (server_models, server_models_routes): a server given no
// model lists the models of the download cache, of --models-dir and of
// --models-preset, starts a child server for one when a request names it
// (or POST /models/load), and passes the request on to it, its response
// back as it comes.
//

enum RStatus { Unloaded, Loading, Loaded, Sleeping, Downloading, Downloaded }
enum RSource { Preset, ModelsDir, Cache, Spawned }
let DEFAULT_STOP_TIMEOUT = 10;
let CHILD_ADDR = "127.0.0.1";

// A run of bytes in rpool.
struct Run { at: i64 = 0, len: i64 = 0 }
var rpool = slice_pool<u8> {};
fn rkeep(s: const u8[:]) -> Run {
    guard s.len > 0 else { return Run {}; }
    let r = rpool.alloc_copy(s);
    return Run { at: rpool.items.range_index(r), len: r.len };
}
fn rget(r: Run) -> const u8[:] { rpool.items[r.at..r.at + r.len] }
fn rfree(r: Run) { if r.len > 0 { rpool.free_slice(rpool.items[r.at..r.at + r.len]); } }
fn rset(r: Run&, s: const u8[:]) { rfree(r); r = rkeep(s); }

struct RModel {
    p: preset::Preset,              // its preset, as update_args leaves it
    source: RSource,
    status: RStatus = RStatus.Unloaded,
    port: i64 = 0,
    child: i64 = -1,                // its process (proc's number), -1 none
    last_used: i64 = 0,
    exit_code: i64 = 0,
    stop_timeout: i64 = 10,
    stopping: bool = false,
    stop_at: i64 = 0,               // when it was asked to exit (ms)
    hidden: bool = false,
    // removed (DELETE /models): erased from the mapping, its slot kept so that the
    // indices the router holds (waits, queues, conversations) stay those of the others
    gone: bool = false,
    dl_stop: bool = false,          // its download asked to stop (download_stop_requested)
    no_preset: bool = false,        // a download's entry: its meta has no preset to list
    n_ctx_train: i64 = 0,
    // its architecture's modalities (server_model_architecture_json), JSON arrays; "" ["text"]
    arch_in: Run = Run {},
    arch_out: Run = Run {},
    req_count: i64 = 0,             // its proxied requests at work
    args: Run = Run {},             // its command line, each argument NUL-ended
    info: Run = Run {},             // what it gave when it was ready (loaded_info), a JSON object
    aliases: Run = Run {},          // its --alias names, sorted, each NUL-ended
    tags: Run = Run {},
    out: Run = Run {},              // the child's output not yet a whole line
    err: Run = Run {},
    // --models-memory-margin (server_model_memory_info): the measure's state, its tries, the memory at
    // the smallest and the largest context (server_model_memory's JSON) and what the running instance took
    mem_status: MemStatus = MemStatus.Unmeasured,
    mem_attempts: i64 = 0,
    mem_min: Run = Run {},
    mem_max: Run = Run {},
    mem_eff: Run = Run {},
}
var rmodels: RModel[>..] = [];
var router_mode = false;
var base_preset = preset::Preset { name: preset::keep("") };
var bin_path: u8[>..] = [];
var base_env: u8[>..] = [];
var router_port = 0;

fn rname(i: i64) -> const u8[:] { preset::name_of(rmodels[i].p) }

// SRV_INF's "srv  <func>: " with the function's name in 12 columns
fn srv_log(func: const u8[:], msg: const u8[:]) {
    var f: u8[>..] = [];
    let name = if func.len > 12 { func[..12] } else { func };
    for _ in 12 - name.len { f.push(' '); }
    f.append(name);
    log(str("srv  ", f, ": ", msg));
}

// the options a child never takes from the router (ROUTER_RESERVED_ARGS)
fn unset_reserved(p: preset::Preset, model_args: bool) -> preset::Preset {
    var q = p;
    for env in ["LLAMA_ARG_SSL_KEY_FILE", "LLAMA_ARG_SSL_CERT_FILE", "LLAMA_API_KEY", "LLAMA_ARG_API_KEY_FILE",
                "LLAMA_ARG_MODELS_DIR", "LLAMA_ARG_MODELS_MAX", "LLAMA_ARG_MODELS_MEMORY_MARGIN", "LLAMA_ARG_MODELS_PRESET",
                "LLAMA_ARG_MODELS_AUTOLOAD", "LLAMA_ARG_CONNECT", "LLAMA_ARG_CONNECT_CODE", "LLAMA_ARG_MCP_SERVERS_CONFIG",
                "LLAMA_ARG_MCP_SERVERS_JSON", "LLAMA_ARG_SERVICE_SOCK"] {
        q = preset::unset_option(q, env);
    }
    if model_args {
        for env in ["LLAMA_ARG_MODEL", "LLAMA_ARG_SHARD", "LLAMA_ARG_MMPROJ", "LLAMA_ARG_ALIAS", "LLAMA_ARG_HF_REPO"] {
            q = preset::unset_option(q, env);
        }
    }
    return q;
}

fn set_opt(p: preset::Preset, env: const u8[:], v: const u8[:]) -> preset::Preset {
    let q, ok = preset::set_option(p, env, v);
    return q;
}

// update_args: the host, port, name and colors set, the command line rendered
fn update_args(i: i64) {
    var p = unset_reserved(rmodels[i].p, false);
    p = set_opt(p, "LLAMA_ARG_HOST", CHILD_ADDR);
    p = set_opt(p, "LLAMA_ARG_PORT", str(rmodels[i].port));
    p = set_opt(p, "LLAMA_ARG_ALIAS", rname(i));
    // common_log_get_colors: as set, else whether stderr is a terminal
    let colors = if arg::params.log_colors >= 0 { arg::params.log_colors == 1 } else { arg::params.use_color };
    p = set_opt(p, "LLAMA_ARG_LOG_COLORS", if colors { "on" } else { "off" });
    rmodels[i].p = p;
    var a: u8[>..] = [];
    let ok = preset::to_args(p, bin_path, a);
    rset(rmodels[i].args, a);
}

// The comma-separated names of an option, stripped, sorted, once each (std::set), NUL-ended.
fn name_set(p: preset::Preset, env: const u8[:]) -> u8[>..] {
    var v: u8[>..] = [];
    var out: u8[>..] = [];
    guard preset::get_option(p, env, v) else { return out; }
    var names: u8[>..] = [];
    each_split(v, ',') {
        let t = trim(it);
        if t.len > 0 { names.append(t); names.push(0); }
    };
    // insertion by bytes, the duplicates dropped
    var sorted: u8[>..] = [];
    each_split(names, 0) {
        if it.len > 0 {
            var merged: u8[>..] = [];
            var placed = false;
            var dup = false;
            each_split(sorted, 0) { s =>
                if s.len > 0 {
                    if s == it { dup = true; }
                    if !placed && !dup && preset::less(it, s) { merged.append(it); merged.push(0); placed = true; }
                    merged.append(s);
                    merged.push(0);
                }
            };
            if !dup {
                if !placed { merged.append(it); merged.push(0); }
                sorted = copy(merged);
            }
        }
    };
    return sorted;
}

// The model's file without downloading: --model, or the cached file of --hf-repo.
fn model_file(p: preset::Preset) -> u8[>..] {
    var v: u8[>..] = [];
    if preset::get_option(p, "LLAMA_ARG_MODEL", v) { return v; }
    var repo: u8[>..] = [];
    guard preset::get_option(p, "LLAMA_ARG_HF_REPO", repo) else { return v; }
    return download::cached_path(repo);
}

// update_caps: the modalities of the model's mmproj (offline, without a
// download) and of its file's metadata, and its trained context
fn update_caps(i: i64) {
    rmodels[i].n_ctx_train = 0;
    rset(rmodels[i].arch_in, "");
    rset(rmodels[i].arch_out, "");
    let path = model_file(rmodels[i].p);
    // --no-mmproj applies to the child models and keeps the projectors found for them off
    var no_mmproj = arg::params.no_mmproj;
    var v: u8[>..] = [];
    if preset::get_option(rmodels[i].p, "LLAMA_ARG_MMPROJ_AUTO", v) { no_mmproj = !arg::is_truthy(v); }
    var mmproj: u8[>..] = [];
    if !preset::get_option(rmodels[i].p, "LLAMA_ARG_MMPROJ", mmproj) && !no_mmproj {
        var repo: u8[>..] = [];
        if preset::get_option(rmodels[i].p, "LLAMA_ARG_HF_REPO", repo) { mmproj.append(download::cached_mmproj(repo)); }
    }
    var inp_image = false;
    var inp_audio = false;
    var gen_audio = false;
    if !no_mmproj && mmproj.len > 0 {
        // mtmd_get_cap_from_file
        let g = gguf::init_from_file(mmproj);
        if g.p != 0 {
            inp_image = gguf_flag(g, "clip.has_vision_encoder");
            inp_audio = gguf_flag(g, "clip.has_audio_encoder");
            gen_audio = gguf_flag(g, "clip.has_gen_audio_encoder");
            gguf::free(g);
        } else {
            log(str("mtmd_get_cap_from_file: failed to get capabilities from file '", mmproj, "': mtmd_model_loader: failed to load mmproj model from ",
                    mmproj, ". Does this file exist?\n"));
        }
    }
    var out: u8[>..] = [];
    out.append("[\"text\"]");
    if path.len > 0 {
        // common_get_gguf_info
        var decision: u8[>..] = [];
        var has_chat_tmpl = false;
        let g = gguf::init_from_file(path);
        if g.p != 0 {
            let a = gguf::find_key(g, "general.architecture");
            if a >= 0 && gguf::get_kv_type(g, a) == gguf::STRING {
                var arch: u8[>..] = [];
                gguf::get_val_str(g, a, arch);
                if arch.len > 0 {
                    let d = gguf::find_key(g, str(arch, ".decision.type"));
                    if d < 0 { decision.append("none"); }
                    else if gguf::get_kv_type(g, d) == gguf::STRING { gguf::get_val_str(g, d, decision); }
                    let k = gguf::find_key(g, str(arch, ".context_length"));
                    if k >= 0 && gguf::get_kv_type(g, k) == gguf::UINT32 { rmodels[i].n_ctx_train = gguf::get_val_u32(g, k); }
                    has_chat_tmpl = gguf::find_key(g, "tokenizer.chat_template") >= 0;
                }
            }
            gguf::free(g);
        }
        // same rule as mtmd_helper_get_capabilities()
        out = output_modalities(decision, !gen_audio || has_chat_tmpl, gen_audio);
    }
    var inp: u8[>..] = [];
    inp.append("[\"text\"");
    if inp_image { inp.append(",\"image\""); }
    if inp_audio { inp.append(",\"audio\""); }
    inp.push(']');
    rset(rmodels[i].arch_in, inp);
    rset(rmodels[i].arch_out, out);
}

fn gguf_flag(g: gguf::Ctx, key: const u8[:]) -> bool {
    let k = gguf::find_key(g, key);
    return k >= 0 && gguf::get_val_bool(g, k);
}

// server_model_output_modalities: a decision model's decisions (granite-switch's with text); text unless the
// model only speaks; and audio when it does. decision: the file's decision.type, "none" without one
fn output_modalities(decision: const u8[:], has_cap_chat: bool, has_cap_tts: bool) -> u8[>..] {
    var out: u8[>..] = [];
    out.push('[');
    if decision == "granite-switch" {
        out.append("\"text\",\"decisions\"");
    } else if ["openjev", "lev", "kev", "nimble", "laya", "clef", "pplx-decider", "vllm-decision2", "vllm-d3", "lfm2-d1", "lfm2-d1-omni",
               "h2o-lightning", "nvidia-nemotron-decision", "openbmb-minicpm-ocr-jev", "lfm3-d1", "lfm3-d1-omni",
               "cloudflare-clef-omni"].contains(decision) {
        out.append("\"decisions\"");
    } else if has_cap_chat || !has_cap_tts {
        out.append("\"text\"");
    }
    if has_cap_tts { out.append(if out.len > 1 { ",\"audio\"" } else { "\"audio\"" }); }
    out.push(']');
    return out;
}

// the architecture of /models' entry
fn arch_json(i: i64) -> u8[>..] {
    let inp = rget(rmodels[i].arch_in);
    let out = rget(rmodels[i].arch_out);
    return str("{\"input_modalities\":", if inp.len > 0 { inp } else { "[\"text\"]" },
               ",\"output_modalities\":", if out.len > 0 { out } else { "[\"text\"]" }, "}");
}

fn add_model(p: preset::Preset, source: RSource) {
    rmodels.push(RModel { p: p, source: source, .. });
    let i = rmodels.len - 1;
    rmodels[i].aliases = rkeep(name_set(p, "LLAMA_ARG_ALIAS"));
    rmodels[i].tags = rkeep(name_set(p, "LLAMA_ARG_TAGS"));
    update_args(i);
    update_caps(i);
}

// load_models: the presets of every source, the router's own options over each
fn load_models() -> u8[>..] {
    var final_list: preset::Preset[>..] = [];
    var sources: RSource[>..] = [];
    let e = collect_presets(final_list, sources);
    guard e.len == 0 else { return e; }
    for p, k in final_list {
        add_model(preset::merge(p, base_preset), sources[k]);
    }
    apply_stop_timeout();
    log_available_models();
    measure_unmeasured();
    return "";
}

// load_models' first phase: the presets of every source, cascaded, the custom ones over the others
fn collect_presets(final_list: preset::Preset[>..]&, sources: RSource[>..]&) -> u8[>..] {
    var cached: preset::Preset[>..] = [];
    preset::load_from_cache(cached);
    var local: preset::Preset[>..] = [];
    if arg::params.models_dir.len > 0 {
        let e = preset::load_from_models_dir(arg::params.models_dir, local);
        guard e.len == 0 else { return e; }
    }
    var global = preset::Preset { name: preset::keep("") };
    var custom: preset::Preset[>..] = [];
    if arg::params.models_preset.len > 0 {
        let e = preset::load_from_ini(arg::params.models_preset, custom, global);
        guard e.len == 0 else { return e; }
    }
    let c1 = preset::cascade_over(global, cached);
    let c2 = preset::cascade_over(global, local);
    let c3 = preset::cascade_over(global, custom);
    fn put_src(p: preset::Preset, src: RSource) {
        let k = preset::index_of(final_list, preset::name_of(p));
        if k >= 0 { final_list[k] = p; sources[k] = src; return; }
        preset::put(final_list, p);
        let at = preset::index_of(final_list, preset::name_of(p));
        sources.push(src);
        var j = sources.len - 1;
        while j > at { sources[j] = sources[j - 1]; j--; }
        sources[at] = src;
    }
    for p in c1 { put_src(p, RSource.Cache); }
    for p in c2 { put_src(p, RSource.ModelsDir); }
    for p in c3 {
        let k = preset::index_of(final_list, preset::name_of(p));
        if k >= 0 { final_list[k] = preset::merge(final_list[k], p); sources[k] = RSource.Preset; }
        else { put_src(p, RSource.Preset); }
    }
    return "";
}

fn apply_stop_timeout() {
    for i in rmodels.len {
        guard !rmodels[i].gone else { continue; }
        var v: u8[>..] = [];
        if preset::get_option(rmodels[i].p, preset::STOP_TIMEOUT, v) {
            let n, ok = stoi(v);
            if ok { rmodels[i].stop_timeout = n; }
            else {
                srv_log("operator()", str("invalid stop-timeout value '", v, "' for model '", rname(i), "', using default ", DEFAULT_STOP_TIMEOUT, " seconds"));
                rmodels[i].stop_timeout = DEFAULT_STOP_TIMEOUT;
            }
        }
    }
}

// The models of the mapping (a std::map), in the order of their names.
fn by_name() -> i64[>..] {
    var order: i64[>..] = [];
    for i in rmodels.len { if !rmodels[i].gone { order.push(i); } }
    stable_sort(order) { a, b => compare(rname(a), rname(b)) < 0 };
    return order;
}

fn log_available_models() {
    var n = 0;
    for r in rmodels { if !r.gone { n++; } }
    srv_log("operator()", str("Available models (", n, "):"));
    if n == 0 {
        srv_log("operator()", "  no models found on the system (visit https://llama.app/models for suggestions)");
    }
    for i in by_name() {
        let src = source_name(rmodels[i].source);
        var info: u8[>..] = [];
        if rmodels[i].aliases.len > 0 { info.append(str(" (aliases: ", joined(rget(rmodels[i].aliases)), ")")); }
        if rmodels[i].tags.len > 0 { info.append(str(" [tags: ", joined(rget(rmodels[i].tags)), "]")); }
        var padded: u8[>..] = [];
        for _ in max(0, 10 - src.len) { padded.push(' '); }
        padded.append(src);
        srv_log("operator()", str("  [", padded, "] ", rname(i), info));
    }
}

// load_models' reload (need_reload, after a download): the downloaded entries erased, the models no
// longer in a source erased, the presets of the others not running updated, the new ones added.
// (The running models whose source changed are not unloaded here.)
var need_reload = false;

fn reload_models() {
    need_reload = false;
    var final_list: preset::Preset[>..] = [];
    var sources: RSource[>..] = [];
    let e = collect_presets(final_list, sources);
    guard e.len == 0 else { srv_log("load_models", e); return; }
    for i in rmodels.len {
        guard !rmodels[i].gone && rmodels[i].status != RStatus.Downloading && !is_running(i) else { continue; }
        if rmodels[i].status == RStatus.Downloaded { rmodels[i].gone = true; continue; }
        if preset::index_of(final_list, rname(i)) < 0 {
            srv_log("operator()", str("(reload) removing model name=", rname(i), " (no longer in source)"));
            rmodels[i].gone = true;
        }
    }
    for i in rmodels.len {
        guard !rmodels[i].gone && !is_running(i) && rmodels[i].status != RStatus.Downloading else { continue; }
        let k = preset::index_of(final_list, rname(i));
        guard k >= 0 else { continue; }
        rmodels[i].p = preset::merge(final_list[k], base_preset);
        rmodels[i].aliases = rkeep(name_set(rmodels[i].p, "LLAMA_ARG_ALIAS"));
        rmodels[i].tags = rkeep(name_set(rmodels[i].p, "LLAMA_ARG_TAGS"));
        rmodels[i].exit_code = 0;
        update_args(i);
        update_caps(i);
    }
    for p, k in final_list {
        var have = false;
        for r in rmodels { if !r.gone && preset::name_of(r.p) == preset::name_of(p) { have = true; } }
        if !have { add_model(preset::merge(p, base_preset), sources[k]); }
    }
    apply_stop_timeout();
    measure_unmeasured();
    log_available_models();
    notify_sse("models_reload", "*", "");
}

fn joined(names: const u8[:]) -> u8[>..] {
    var out: u8[>..] = [];
    each_split(names, 0) { if it.len > 0 { if out.len > 0 { out.append(", "); } out.append(it); } };
    return out;
}

fn source_name(s: RSource) -> const u8[:] {
    return match s { Preset => "preset", ModelsDir => "models_dir", Cache => "cache", Spawned => "spawned" };
}

fn status_name(s: RStatus) -> const u8[:] {
    return match s { Unloaded => "unloaded", Loading => "loading", Loaded => "loaded", Sleeping => "sleeping",
                     Downloading => "downloading", Downloaded => "downloaded" };
}

fn is_running(i: i64) -> bool { [RStatus.Loading, RStatus.Loaded, RStatus.Sleeping].contains(rmodels[i].status) }
fn is_failed(i: i64) -> bool { rmodels[i].status == RStatus.Unloaded && rmodels[i].exit_code != 0 }

// get_meta: a model by its name or one of its aliases
fn find_model(name: const u8[:]) -> i64 {
    guard name.len > 0 else { return -1; }
    for i in rmodels.len { if !rmodels[i].gone && rname(i) == name { return i; } }
    for i in rmodels.len {
        guard !rmodels[i].gone else { continue; }
        var hit = false;
        each_split(rget(rmodels[i].aliases), 0) { if it == name { hit = true; } };
        if hit { return i; }
    }
    return -1;
}

// resolve_slot_context_length: the context a request gets once the model runs
fn slot_context_length(i: i64) -> i64 {
    let n_ctx_train = rmodels[i].n_ctx_train;
    guard n_ctx_train > 0 else { return 0; }
    var n_ctx = arg::params.n_ctx;
    var n_parallel = arg::params.n_parallel;
    var per_slot = arg::params.kv_unified_per_slot;
    var v: u8[>..] = [];
    fn read_int(env: const u8[:], lo: i64, out: i64&) -> bool {
        guard preset::get_option(rmodels[i].p, env, v) else { return true; }
        let n, ok = stoi(v);
        guard ok && n >= lo && n <= 2147483647 else { return false; }
        out = n;
        return true;
    }
    guard read_int("LLAMA_ARG_CTX_SIZE", 0, n_ctx) && read_int("LLAMA_ARG_N_PARALLEL", -1, n_parallel) && n_parallel != 0 &&
          read_int("LLAMA_ARG_KV_UNIFIED_PER_SLOT", 0, per_slot) else { return 0; }
    let ctx_size_set = preset::get_option(rmodels[i].p, "LLAMA_ARG_CTX_SIZE", v);
    if n_ctx < 0 { n_ctx = 0; }
    var kv_unified = arg::params.kv_unified;
    if preset::get_option(rmodels[i].p, "LLAMA_ARG_KV_UNIFIED", v) { kv_unified = arg::is_truthy(v); }
    if n_parallel < 0 { n_parallel = 4; kv_unified = true; }
    if per_slot > 0 && n_ctx == 0 && !ctx_size_set { n_ctx = n_parallel * per_slot; }
    guard n_ctx <= 2147483647 else { return 0; }
    let total = pad_to(if n_ctx == 0 { n_ctx_train } else { n_ctx }, 256);
    var slot = if kv_unified { total } else { pad_to(total / max(1, n_parallel), 256) };
    if per_slot > 0 { slot = min(slot, per_slot); }
    return min(slot, n_ctx_train);
}

fn pad_to(v: i64, n: i64) -> i64 { (v + n - 1) / n * n }

fn names_json(o: u8[>..]&, names: const u8[:]) {
    o.push('[');
    var first = true;
    each_split(names, 0) { if it.len > 0 { if !first { o.push(','); } first = false; jdoc::put_str(o, it); } };
    o.push(']');
}

// GET /models in router mode
// get_meta, get_all_meta: the list reloaded once a download is done (by the routes that
// look a model up through them, not by POST and DELETE /models, nor /models/sse)
fn sync_models() { if need_reload { reload_models(); } }

fn route_router_models() {
    if query_param("reload").len > 0 { reload_models(); }
    sync_models();
    let t = unix_time();
    var o: u8[>..] = [];
    o.append("{\"data\":[");
    var first = true;
    for i in by_name() {
        guard !rmodels[i].hidden else { continue; }
        if !first { o.push(','); }
        first = false;
        o.push('{');
        ks(o, "id", rname(i));
        k(o, "aliases");
        names_json(o, rget(rmodels[i].aliases));
        k(o, "tags");
        names_json(o, rget(rmodels[i].tags));
        ks(o, "object", "model");
        ks(o, "owned_by", "llamacpp");
        ki(o, "created", t);
        k(o, "status");
        o.push('{');
        ks(o, "value", status_name(rmodels[i].status));
        k(o, "args");
        names_json(o, rget(rmodels[i].args));
        if !rmodels[i].no_preset {
            var shown = unset_reserved(rmodels[i].p, false);
            for env in ["LLAMA_ARG_HOST", "LLAMA_ARG_PORT", "LLAMA_ARG_ALIAS", "LLAMA_ARG_TAGS"] { shown = preset::unset_option(shown, env); }
            var ini: u8[>..] = [];
            preset::to_ini(shown, ini);
            ks(o, "preset", ini);
        }
        if is_failed(i) { ki(o, "exit_code", rmodels[i].exit_code); kb(o, "failed", true); }
        o.push('}');
        kraw(o, "architecture", arch_json(i));
        ks(o, "source", source_name(rmodels[i].source));
        kb(o, "can_remove", rmodels[i].source == RSource.Cache);
        let ctx_len = if is_running(i) && rmodels[i].info.len > 0 { info_n_ctx(i) } else { 0 };
        let cl = if ctx_len > 0 { ctx_len } else { slot_context_length(i) };
        if cl > 0 { ki(o, "context_length", cl); }
        if memory_enabled() { kraw(o, "memory", mem_info_json(i)); }
        // the sidecars on disk of a model from a HF repo, and those of its unfinished download not there yet
        let hf_repo = model_hf_repo(i);
        let dl = unfinished_find(rname(i));
        if dl >= 0 && rmodels[i].status == RStatus.Downloading {
            k(o, "sidecars");
            names_json(o, rget(unfinished[dl].sidecars));
        } else if hf_repo.len > 0 {
            let cached = cached_sidecars(hf_repo);
            k(o, "sidecars");
            names_json(o, cached);
            let u = unfinished_find(rname(i));
            if u >= 0 {
                var inc: u8[>..] = [];
                let pa = download::split_nul(rget(unfinished[u].partials));
                var j = 0;
                while j + 1 < pa.len {
                    let kind = pa[j];
                    if kind.len > 0 && !download::split_nul(inc).contains(kind) && !download::split_nul(cached).contains(kind) {
                        inc.append(kind);
                        inc.push(0);
                    }
                    j += 2;
                }
                if inc.len > 0 { k(o, "incomplete_sidecars"); names_json(o, inc); }
            }
        }
        // the child's own fields, those not there yet
        if is_running(i) && rmodels[i].info.len > 0 { merge_info(o, rget(rmodels[i].info)); }
        o.push('}');
    }
    // a download that never finished has no instance: incomplete, so that it can be resumed
    for d in unfinished {
        guard find_model(rget(d.model)) < 0 else { continue; }
        if !first { o.push(','); }
        first = false;
        o.push('{');
        ks(o, "id", rget(d.model));
        kraw(o, "aliases", "[]");
        kraw(o, "tags", "[]");
        ks(o, "object", "model");
        ks(o, "owned_by", "llamacpp");
        ki(o, "created", t);
        kraw(o, "status", "{\"value\":\"incomplete\",\"args\":[]}");
        kraw(o, "architecture", "{\"input_modalities\":[\"text\"],\"output_modalities\":[\"text\"]}");
        ks(o, "source", "cache");
        kb(o, "can_remove", true);
        k(o, "sidecars");
        names_json(o, rget(d.sidecars));
        o.push('}');
    }
    o.append("],\"object\":\"list\"}");
    respond_json(o);
}

// model_hf_repo: the HF repo a model resolves from, its preset's, or a cached model's name
fn model_hf_repo(i: i64) -> u8[>..] {
    var v: u8[>..] = [];
    if preset::get_option(rmodels[i].p, "LLAMA_ARG_HF_REPO", v) && v.len > 0 { return v; }
    return if rmodels[i].source == RSource.Cache { str(rname(i)) } else { str("") };
}

// cached_sidecars: the sidecar kinds of a HF repo on disk, as the offline plan resolves them, NUL-ended
fn cached_sidecars(hf_repo: const u8[:]) -> u8[>..] {
    var repo: u8[>..] = [];
    var tag: u8[>..] = [];
    guard download::split_repo_tag(hf_repo, repo, tag) else { return ""; }
    let plan = download::cached_plan(repo, tag, [true, true, true, true, true]);
    var out: u8[>..] = [];
    for k, n in plan.side { if k >= 0 { out.append(download::SIDECAR_NAMES[n]); out.push(0); } }
    download::files.clear();
    return out;
}

// loaded_info's meta.n_ctx
fn info_n_ctx(i: i64) -> i64 {
    jdoc::reset();
    let v = jdoc::parse(rget(rmodels[i].info));
    let meta = jdoc::get(v, "meta");
    guard meta >= 0 else { return 0; }
    return jdoc::get_int(meta, "n_ctx", 0);
}

// the keys of a child's info that model_info has not, after its own
fn merge_info(o: u8[>..]&, info: const u8[:]) {
    let have = ["id", "aliases", "tags", "object", "owned_by", "created", "status", "architecture", "source", "can_remove",
                "context_length", "sidecars"];
    jdoc::reset();
    let v = jdoc::parse(info);
    guard jdoc::is_obj(v) else { return; }
    for j in jdoc::len(v) {
        let key = jdoc::key(v, j);
        guard !contains(have, key) else { continue; }
        k(o, key);
        jdoc::dump(o, jdoc::at(v, j));
    }
}


// GET /props in router mode, without ?model=
fn route_router_props() {
    var o: u8[>..] = [];
    o.push('{');
    ks(o, "role", "router");
    ki(o, "max_instances", arg::params.models_max);
    kb(o, "models_autoload", arg::params.models_autoload);
    ks(o, "model_alias", "llama-server");
    ks(o, "model_path", "none");
    kraw(o, "default_generation_settings", "{\"params\":null,\"n_ctx\":0}");
    kraw(o, "ui_settings", "{}");
    ks(o, "build_info", BUILD_INFO);
    kb(o, "cors_proxy_enabled", false);
    o.push('}');
    respond_json(o);
}

// common_http_get_free_port
fn free_port() -> i64 {
    let fd = net::listen(CHILD_ADDR, 0);
    guard fd >= 0 else { return 0; }
    let p = net::port_of(fd);
    net::close(fd);
    return p;
}

fn set_child_env(env: u8[>..]&, key: const u8[:], value: const u8[:]) {
    var out: u8[>..] = [];
    let prefix = str(key, "=");
    each_split(env, 0) { if it.len > 0 && !starts_with(it, prefix) { out.append(it); out.push(0); } };
    out.append(str(key, "=", value));
    out.push(0);
    env = copy(out);
}

// server_models_sched without memory accounting: the running models over
// --models-max, the idle one used longest ago unloaded until there is room
fn count_running() -> i64 {
    var n = 0;
    for i in rmodels.len { if is_running(i) { n++; } }
    return n;
}
fn has_capacity() -> bool { arg::params.models_max <= 0 || count_running() < arg::params.models_max }

fn pick_victim() -> i64 {
    var victim = -1;
    for i in rmodels.len {
        let st = rmodels[i].status;
        guard rmodels[i].req_count == 0 && (st == RStatus.Loaded || st == RStatus.Sleeping) && !rmodels[i].stopping else { continue; }
        // a queued request wants it
        guard q_find(i) < 0 else { continue; }
        if victim < 0 || rmodels[i].last_used < rmodels[victim].last_used { victim = i; }
    }
    return victim;
}

fn make_room(i: i64) {
    if memory_enabled() {
        // the measure decides what to unload
        enqueue_measure(i, true);
        fn settled() -> bool { rmodels[i].mem_status == MemStatus.Measured || rmodels[i].mem_status == MemStatus.Failed }
        if !settled() {
            srv_log("make_room", str("waiting for the memory measurement of model name=", rname(i)));
            while !settled() {
                poll_children();
                sleep_ms(10);
            }
        }
    }
    while limits_exceeded(i, true) {
        let v = pick_victim();
        guard v >= 0 else { return; }
        srv_log("make_room", str("limits reached, removing LRU name=", rname(v)));
        unload_model(v);
        while rmodels[v].status != RStatus.Unloaded {
            poll_children();
            sleep_ms(10);
        }
    }
}

// server_models::load: a child started for the model; "" or why it is not
fn load_model(i: i64) -> u8[>..] {
    guard rmodels[i].status == RStatus.Unloaded else {
        srv_log("load", str("model ", rname(i), " is not ready"));
        return "";
    }
    make_room(i);
    guard !limits_exceeded(i, false) else { return "model limit reached, try again later"; }
    rmodels[i].port = free_port();
    guard rmodels[i].port > 0 else { return "failed to get a port number"; }
    rmodels[i].status = RStatus.Loading;
    rfree(rmodels[i].info);
    rmodels[i].info = Run {};
    rmodels[i].last_used = time_ns() / 1000000;
    rmodels[i].exit_code = 0;
    srv_log("load", str("spawning server instance with name=", rname(i), " on port ", rmodels[i].port));
    update_args(i);
    var env = copy(base_env);
    set_child_env(env, ENV_ROUTER_PORT, str(router_port));
    srv_log("load", "spawning server instance with args:");
    each_split(rget(rmodels[i].args), 0) { if it.len > 0 { srv_log("load", str("  ", it)); } };
    let child = proc::child_spawn(rget(rmodels[i].args), env, "");
    guard child >= 0 else {
        rmodels[i].status = RStatus.Unloaded;
        return "failed to spawn server instance";
    }
    rmodels[i].child = child;
    rmodels[i].stopping = false;
    notify_sse("model_status", rname(i), "{\"status\":\"loading\"}");
    mem_reserve(i);     // on_spawned
    return "";
}

//
// the memory accounting of --models-memory-margin (server_models_sched): each
// model measured by a child of its own, one at a time, at the smallest and
// the largest context --fit may give it; a model loads where its smallest
// fits beside what the others hold, the idle ones used longest ago unloaded
// first. Only the devices' memory counts, the host's is not limited (as
// --fit does not limit it)
//

enum MemStatus { Unmeasured, Measuring, Measured, Failed }

fn mem_status_name(s: MemStatus) -> const u8[:] {
    return match s { Unmeasured => "unmeasured", Measuring => "measuring", Measured => "measured", Failed => "failed" };
}

let MEASURE_TIMEOUT = 300;      // seconds, then the measure child is killed

struct Held { model: i64, dev: u8[..64], bytes: i64 }
struct DevMem { name: u8[..64], total: i64, external: i64 }
struct DevRow { name: u8[..64], total: i64, free: i64, self_: i64 }
var held: Held[>..] = [];           // what each running model holds on each device
var devmem: DevMem[>..] = [];       // each device's total and what is not the models' (device_memory)
var meas_queue: i64[>..] = [];
var meas_model = -1;                // the model being measured, -1 none
var meas_child = -1;
var meas_started = 0;               // ms
var meas_out = Run {};
var meas_err = Run {};

fn memory_enabled() -> bool { arg::params.models_memory_margin > 0 }

// server_model_memory_info::to_json
fn mem_info_json(i: i64) -> u8[>..] {
    var o: u8[>..] = [];
    o.push('{');
    ks(o, "status", mem_status_name(rmodels[i].mem_status));
    kraw(o, "min", if rmodels[i].mem_min.len > 0 { rget(rmodels[i].mem_min) } else { "null" });
    kraw(o, "max", if rmodels[i].mem_max.len > 0 { rget(rmodels[i].mem_max) } else { "null" });
    kraw(o, "effective", if rmodels[i].mem_eff.len > 0 { rget(rmodels[i].mem_eff) } else { "null" });
    o.push('}');
    return o;
}

// the devices of a memory report (server_model_memory), the GPUs': their name, total, free and self
fn device_rows(mem: const u8[:], out: DevRow[>..]&) {
    out.clear();
    guard mem.len > 0 else { return; }
    jdoc::reset();
    let v = jdoc::parse(mem);
    let devs = jdoc::get(v, "devices");
    guard devs >= 0 && jdoc::is_arr(devs) else { return; }
    for k in jdoc::len(devs) {
        let d = jdoc::at(devs, k);
        guard jdoc::get_str(d, "kind", "") == "device" else { continue; }
        var r = DevRow { name: [], total: jdoc::get_int(d, "total", 0), free: jdoc::get_int(d, "free", 0),
                         self_: jdoc::get_int(d, "model", 0) + jdoc::get_int(d, "context", 0) + jdoc::get_int(d, "compute", 0) };
        r.name.append(jdoc::get_str(d, "name", ""));
        out.push(r);
    }
}

fn mem_n_ctx(mem: const u8[:]) -> i64 {
    jdoc::reset();
    return jdoc::get_int(jdoc::parse(mem), "n_ctx", 0);
}

fn held_on(dev: const u8[:], except: i64) -> i64 {
    var n = 0;
    for h in held { if h.dev == dev && h.model != except { n += h.bytes; } }
    return n;
}

fn devmem_find(dev: const u8[:]) -> i64 {
    for d, k in devmem { if d.name == dev { return k; } }
    return -1;
}

// calibrate: each device's memory not the models', from a report (the reporter's own, if any, not counted)
fn mem_calibrate(mem: const u8[:], reporter: i64) {
    var rows: DevRow[>..] = [];
    device_rows(mem, rows);
    for d in rows {
        guard d.total > 0 else { continue; }
        // a measure child allocates nothing, its free does not include self
        let own = if reporter < 0 { 0 } else { d.self_ };
        var k = devmem_find(d.name);
        if k < 0 {
            devmem.push(DevMem { name: d.name, total: 0, external: 0 });
            k = devmem.len - 1;
        }
        devmem[k].total = d.total;
        devmem[k].external = max(0, d.total - d.free - own - held_on(d.name, reporter));
    }
}

// reserve: what a model holds, its real use or else its smallest estimate
fn mem_reserve(i: i64) {
    for h in held { if h.model == i { return; } }
    let mem = if rmodels[i].mem_eff.len > 0 { rget(rmodels[i].mem_eff) } else { rget(rmodels[i].mem_min) };
    var rows: DevRow[>..] = [];
    device_rows(mem, rows);
    for d in rows { if d.total > 0 { held.push(Held { model: i, dev: d.name, bytes: d.self_ }); } }
}

fn mem_release(i: i64) {
    var k = 0;
    while k < held.len {
        if held[k].model == i { held[k] = held[held.len - 1]; held.pop(); } else { k++; }
    }
}

fn mem_available(dev: const u8[:]) -> i64 {
    let k = devmem_find(dev);
    guard k >= 0 else { return rec::POS_MAX; }   // never reported: nothing to check against
    return devmem[k].total - devmem[k].external - held_on(dev, -1);
}

// deficit: the bytes a model's smallest estimate lacks on each device, the margin kept free
fn mem_deficit(i: i64, names: u8[>..]&, bytes: i64[>..]&) {
    names.clear();
    bytes.clear();
    var rows: DevRow[>..] = [];
    device_rows(rget(rmodels[i].mem_min), rows);
    let margin = arg::params.models_memory_margin * 1024 * 1024;
    for d in rows {
        guard d.total > 0 && devmem_find(d.name) >= 0 else { continue; }
        let avail = mem_available(d.name) - margin;
        if d.self_ > avail {
            names.append(d.name);
            names.push(0);
            bytes.push(d.self_ - avail);
        }
    }
}

fn limits_exceeded(i: i64, verbose: bool) -> bool {
    guard has_capacity() else { return true; }
    guard memory_enabled() else { return false; }
    var names: u8[>..] = [];
    var missing: i64[>..] = [];
    mem_deficit(i, names, missing);
    guard missing.len > 0 else { return false; }
    var any_running = false;
    for r in rmodels.len { if is_running(r) { any_running = true; } }
    if verbose && !any_running {
        // nothing to unload: min is pessimistic, let --fit in the instance try
        var k = 0;
        each_split(names, 0) {
            if it.len > 0 && k < missing.len {
                srv_log("limits_exceeded", str("model name=", rname(i), " is projected to be short by ", missing[k] / (1024 * 1024),
                                               " MiB on ", it, " with nothing else loaded, loading anyway"));
                k++;
            }
        };
    }
    return any_running;
}

fn measure_unmeasured() {
    for i in rmodels.len { enqueue_measure(i, false); }
}

fn enqueue_measure(i: i64, front: bool) {
    guard memory_enabled() && !rmodels[i].gone && rmodels[i].mem_status == MemStatus.Unmeasured else { return; }
    var at = -1;
    for q, k in meas_queue { if q == i { at = k; } }
    if at >= 0 {
        guard front else { return; }        // already queued
        for k in at..meas_queue.len - 1 { meas_queue[k] = meas_queue[k + 1]; }
        meas_queue.pop();
    }
    meas_queue.push(i);
    if front {
        var k = meas_queue.len - 1;
        while k > 0 { meas_queue[k] = meas_queue[k - 1]; k--; }
        meas_queue[0] = i;
    }
    measure_next();
}

// one measure child at a time, the instance's arguments and --offline
fn measure_next() {
    guard meas_model < 0 else { return; }
    while meas_queue.len > 0 {
        let i = meas_queue[0];
        for k in 0..meas_queue.len - 1 { meas_queue[k] = meas_queue[k + 1]; }
        meas_queue.pop();
        guard rmodels[i].mem_status == MemStatus.Unmeasured else { continue; }
        if rmodels[i].args.len == 0 { update_args(i); }
        var args = str(rget(rmodels[i].args));
        args.append("--offline");
        args.push(0);
        var env = copy(base_env);
        set_child_env(env, ENV_ROUTER_PORT, str(router_port));
        set_child_env(env, "LLAMA_SERVER_CHILD_ROLE", "measure");
        let child = proc::child_spawn(args, env, "");
        if child < 0 {
            srv_log("measure_next", str("failed to spawn measure process for model name=", rname(i)));
            rmodels[i].mem_status = MemStatus.Failed;
            continue;
        }
        srv_log("measure_next", str("measuring memory for model name=", rname(i)));
        rmodels[i].mem_status = MemStatus.Measuring;
        rmodels[i].mem_attempts++;
        meas_model = i;
        meas_child = child;
        meas_started = time_ns() / 1000000;
        return;
    }
}

// the measure child's output: its log with port 0, its report; and its end
fn poll_measure() {
    guard meas_child >= 0 else { return; }
    let i = meas_model;
    var buf: u8[>..] = [];
    buf.resize(16384, 0);
    var closed = 0;
    for stream in 2 {
        loop {
            let n = proc::child_read(meas_child, stream, buf);
            var pending = str(rget(if stream == 0 { meas_out } else { meas_err }));
            if n < 0 {
                if pending.len > 0 { on_measure_line(i, stream, pending); }
                if stream == 0 { rset(meas_out, ""); } else { rset(meas_err, ""); }
                closed++;
                break;
            }
            guard n > 0 else { break; }
            pending.append(buf[..n]);
            var start = 0;
            for j in pending.len {
                guard pending[j] == '\n' else { continue; }
                on_measure_line(i, stream, pending[start..j]);
                start = j + 1;
            }
            if stream == 0 { rset(meas_out, pending[start..]); } else { rset(meas_err, pending[start..]); }
        }
    }
    if time_ns() / 1000000 - meas_started > MEASURE_TIMEOUT * 1000 { proc::child_terminate(meas_child); }
    guard closed == 2 else { return; }
    let code = proc::child_join(meas_child);
    meas_child = -1;
    meas_model = -1;
    if rmodels[i].mem_status == MemStatus.Measuring {
        // exited without a result: crashed, or killed after the timeout
        srv_log("on_measure_exit", str("measure process for model name=", rname(i), " exited with status ", code,
                                       " before reporting, memory limits will not apply to it"));
        rmodels[i].mem_status = MemStatus.Failed;
        notify_sse("model_memory", rname(i), mem_info_json(i));
    }
    measure_next();
    // the monitor's line, after on_child_exit
    srv_log("run", str("instance name=", rname(i), " exited with status ", code));
}

fn on_measure_line(i: i64, stream: i64, text: const u8[:]) {
    let line = if text.len > 0 && text[text.len - 1] == '\r' { text[..text.len - 1] } else { text };
    if stream == 1 { log(str("[    0] ", line)); }
    else if starts_with(line, CMD_CHILD_TO_ROUTER_STATE) { measured_line(i, line); }
    else { srv_log("on_line", str("[    0] unexpected output on the command pipe: ", line)); }
}

// handle_measured: the measure child's report
fn measured_line(i: i64, line: const u8[:]) {
    jdoc::reset();
    let v = jdoc::parse(line[CMD_CHILD_TO_ROUTER_STATE.len..]);
    guard jdoc::get_str(v, "state", "") == "measuring" else { return; }
    let payload = jdoc::get(v, "payload");
    let result = str(jdoc::get_str(payload, "result", ""));
    var why = str(jdoc::get_str(payload, "error", "unknown error"));
    var mn: u8[>..] = [];
    var mx: u8[>..] = [];
    var ok = result == "measured";
    if ok {
        let a = jdoc::get(payload, "min");
        let b = jdoc::get(payload, "max");
        ok = a >= 0 && b >= 0 && jdoc::is_obj(a) && jdoc::is_obj(b);
        if ok {
            jdoc::dump(mn, a);
            jdoc::dump(mx, b);
        } else {
            srv_log("handle_measured", str("malformed memory measurement for model name=", rname(i), ": missing min or max"));
        }
    } else {
        srv_log("handle_measured", str("measuring memory for model name=", rname(i), " failed: ", why));
    }
    if ok {
        rset(rmodels[i].mem_min, mn);
        rset(rmodels[i].mem_max, mx);
        rmodels[i].mem_status = MemStatus.Measured;
        mem_calibrate(mx, -1);      // the latest view of the devices
        var rmin: DevRow[>..] = [];
        var rmax: DevRow[>..] = [];
        device_rows(mn, rmin);
        device_rows(mx, rmax);
        let n_min = mem_n_ctx(mn);
        let n_max = mem_n_ctx(mx);
        for k in min(rmin.len, rmax.len) {
            guard rmin[k].name == rmax[k].name else { continue; }
            srv_log("handle_measured", str("model name=", rname(i), " needs on ", rmin[k].name, ": ", rmin[k].self_ / (1024 * 1024),
                                           " MiB at n_ctx=", n_min, " (min), ", rmax[k].self_ / (1024 * 1024), " MiB at n_ctx=", n_max,
                                           " (max), ", rmax[k].free / (1024 * 1024), " MiB free"));
        }
    } else {
        rset(rmodels[i].mem_min, "");
        rset(rmodels[i].mem_max, "");
        rmodels[i].mem_status = MemStatus.Failed;
    }
    notify_sse("model_memory", rname(i), mem_info_json(i));
}

// on_ready: the real use replaces the estimate
fn mem_on_ready(i: i64, mem: const u8[:]) {
    guard memory_enabled() else { return; }
    if mem.len == 0 {
        mem_reserve(i);         // woke up from sleep
        return;
    }
    rset(rmodels[i].mem_eff, mem);
    mem_release(i);
    mem_reserve(i);
    mem_calibrate(mem, i);
    if rmodels[i].mem_status == MemStatus.Failed && rmodels[i].mem_attempts < 2 {
        // the model was maybe not downloaded at measure time: again
        rmodels[i].mem_status = MemStatus.Unmeasured;
        enqueue_measure(i, false);
    }
}

// GET /models/sse's clients (server_models_sse): each event
// {"model":...,"event":...,"data":...} sent to them all; a server with one
// model sends a new client the last one first (replay_last), the router not
var sse_subs: Waiting[>..] = [];
var sse_last: u8[>..] = [];

fn notify_sse(event: const u8[:], model: const u8[:], data: const u8[:]) {
    var o: u8[>..] = [];
    o.append("data: {");
    ks(o, "model", model);
    ks(o, "event", event);
    if data.len > 0 { kraw(o, "data", data); }
    o.append("}\n\n");
    if !router_mode {
        sse_last.clear();
        sse_last.append(o);
    }
    guard sse_subs.len > 0 else { return; }
    // the reply of the request being served, put back after
    let saved_to = reply_to;
    let saved_piece = reply_piece;
    let saved_job = reply_job;
    let saved_begun = begun;
    let saved_head = copy(head_msg);
    var k = 0;
    while k < sse_subs.len {
        reply_to = sse_subs[k].reply;
        reply_piece = sse_subs[k].piece;
        reply_job = sse_subs[k].job;
        begun = true;
        if reply_part(o, false) { k++; continue; }
        // a server with one model let the request go when it began serving it
        if router_mode { http::shared_release(blob_of(sse_subs[k].job)); }
        sse_subs[k] = sse_subs[sse_subs.len - 1];
        sse_subs.pop();
    }
    reply_to = saved_to;
    reply_piece = saved_piece;
    reply_job = saved_job;
    begun = saved_begun;
    head_msg = copy(saved_head);
}

// GET /models/sse: the stream begun, the client kept for the events to come
fn route_models_sse(w: Waiting) -> bool {
    reply_head(200, "text/event-stream", -1);
    guard reply_part("", false) else { return false; }
    sse_subs.push(w);
    return true;
}

// the clients' streams ended (the router stops)
fn end_sse() {
    for w in sse_subs {
        reply_to = w.reply;
        reply_piece = w.piece;
        reply_job = w.job;
        begun = true;
        reply_part("", true);
        if router_mode { http::shared_release(blob_of(w.job)); }
    }
    sse_subs.clear();
}

// A server with one model: its GET /models/sse, the last event first
fn route_models_sse_single() {
    reply_head(200, "text/event-stream", -1);
    guard reply_part(sse_last, false) else { return; }
    sse_subs.push(Waiting { reply: reply_to, piece: reply_piece, job: reply_job });
}

// notify_status: a status change of the server's model to its /models/sse
// clients; members, if any, the data's before its status
fn notify_status(status: const u8[:], members: const u8[:]) {
    guard !managed && !router_mode else { return; }
    var d: u8[>..] = [];
    d.push('{');
    if members.len > 0 {
        d.append(members);
        d.push(',');
    }
    d.append("\"status\":");
    jdoc::put_str(d, status);
    d.push('}');
    notify_sse("status_change", model_name, d);
}

// server_model_memory::to_json: the context's size and the memory of each
// device, the host and the other buffer types (common_memory_breakdown_rows)
fn memory_json(o: u8[>..]&) {
    var rows: context::MemRow[>..] = [];
    context::memory_rows(c, m, rows);
    rows_json(o, c.n_ctx, rows);
}

fn rows_json(o: u8[>..]&, n_ctx: i64, rows: const context::MemRow[:]) {
    o.push('{');
    ki(o, "n_ctx", n_ctx);
    k(o, "devices");
    o.push('[');
    for r, i in rows {
        if i > 0 { o.push(','); }
        o.push('{');
        ks(o, "kind", match r.kind { Device => "device", Host => "host", BufferType => "buffer_type" });
        ks(o, "name", r.name);
        ki(o, "model", r.model);
        ki(o, "context", r.context);
        ki(o, "compute", r.compute);
        if r.kind == context::MemKind.Device {
            ki(o, "total", r.total);
            ki(o, "free", r.free);
        }
        o.push('}');
    }
    o.append("]}");
}

// The queue of the models requests wait for (server_models_sched's queue).
struct RQueue { model: i64, n_waiters: i64 = 1, loading: bool = false }
var rqueue: RQueue[>..] = [];

fn q_find(i: i64) -> i64 {
    for e, k in rqueue { if e.model == i { return k; } }
    return -1;
}

fn q_join(i: i64) {
    let k = q_find(i);
    if k >= 0 {
        rqueue[k].n_waiters++;
        srv_log("join", str("request for name=", rname(i), " joined the queue, ", rqueue[k].n_waiters, " waiting"));
        return;
    }
    rqueue.push(RQueue { model: i });
    srv_log("join", str("request for name=", rname(i), " queued at position ", rqueue.len));
}

fn q_leave(i: i64) {
    let k = q_find(i);
    guard k >= 0 else { return; }
    rqueue[k].n_waiters--;
    if rqueue[k].n_waiters <= 0 {
        for j in k..rqueue.len - 1 { rqueue[j] = rqueue[j + 1]; }
        rqueue.pop();
    }
}

fn q_try_claim(i: i64) -> bool {
    guard rqueue.len > 0 && rqueue[0].model == i && !rqueue[0].loading && has_capacity() else { return false; }
    // over the memory margin with every running model busy: wait for one to go idle
    guard !(memory_enabled() && limits_exceeded(i, false) && pick_victim() < 0) else { return false; }
    rqueue[0].loading = true;
    return true;
}

fn q_claim_done(i: i64, ok: bool) {
    guard !ok else { return; }
    let k = q_find(i);
    if k >= 0 { rqueue[k].loading = false; }
}

// tick: idle models stopped for the queued requests that need a place
fn q_tick() {
    guard arg::params.models_max > 0 && rqueue.len > 0 else { return; }
    var n_running = 0;
    var n_stopping = 0;
    for i in rmodels.len {
        if is_running(i) { n_running++; if rmodels[i].stopping { n_stopping++; } }
    }
    var n_needed = 0;
    var n_claimed = 0;
    for e in rqueue {
        if !e.loading { n_needed++; } else if !is_running(e.model) { n_claimed++; }
    }
    var n_free = arg::params.models_max - n_running + n_stopping - n_claimed;
    while n_free < n_needed {
        let v = pick_victim();
        guard v >= 0 else { return; }
        srv_log("tick", str("evicting idle LRU name=", rname(v), " for a queued request"));
        request_stop(v);
        n_free++;
    }
}

// server_models::unload: the child asked to exit
fn unload_model(i: i64) {
    guard rmodels[i].child >= 0 && !rmodels[i].stopping else { return; }
    srv_log("unload", str("stopping model instance name=", rname(i)));
    request_stop(i);
}

// request_stop: the exit command, and a forced end after its stop timeout
fn request_stop(i: i64) {
    guard rmodels[i].child >= 0 && !rmodels[i].stopping else { return; }
    rmodels[i].stopping = true;
    rmodels[i].stop_at = time_ns() / 1000000;
    if !proc::child_write(rmodels[i].child, str(CMD_ROUTER_TO_CHILD_EXIT, "\n")) { proc::child_terminate(rmodels[i].child); }
}

// The children's output: their states, their logs (with their port), their exit.
fn poll_children() -> bool {
    var any = meas_child >= 0;
    poll_measure();
    var buf: u8[>..] = [];
    buf.resize(16384, 0);
    for i in rmodels.len {
        guard rmodels[i].child >= 0 else { continue; }
        any = true;
        let c = rmodels[i].child;
        var closed = 0;
        for stream in 2 {
            loop {
                let n = proc::child_read(c, stream, buf);
                var pending = str(rget(if stream == 0 { rmodels[i].out } else { rmodels[i].err }));
                if n < 0 {
                    // the rest of a pipe that closed
                    if pending.len > 0 { on_child_line(i, stream, pending); }
                    if stream == 0 { rset(rmodels[i].out, ""); } else { rset(rmodels[i].err, ""); }
                    closed++;
                    break;
                }
                guard n > 0 else { break; }
                pending.append(buf[..n]);
                var start = 0;
                for j in pending.len {
                    guard pending[j] == '\n' else { continue; }
                    on_child_line(i, stream, pending[start..j]);
                    start = j + 1;
                }
                if stream == 0 { rset(rmodels[i].out, pending[start..]); } else { rset(rmodels[i].err, pending[start..]); }
            }
        }
        // force-killed once its stop timeout passed
        if rmodels[i].stopping && time_ns() / 1000000 - rmodels[i].stop_at > rmodels[i].stop_timeout * 1000 {
            proc::child_terminate(c);
        }
        guard closed == 2 || !proc::child_alive(c) else { continue; }
        // what it wrote before it ended, then its end
        if closed < 2 { continue; }
        let code = proc::child_join(c);
        srv_log("run", str("instance name=", rname(i), " exited with status ", code));
        if rmodels[i].status == RStatus.Downloading || rmodels[i].status == RStatus.Downloaded {
            // the download worker is cleaned up on the next reload; one that ended with no
            // result failed (download::fail exits)
            rmodels[i].child = -1;
            rmodels[i].stopping = false;
            if rmodels[i].status == RStatus.Downloading { download_done(i, false); }
            rset(rmodels[i].out, "");
            rset(rmodels[i].err, "");
            continue;
        }
        rmodels[i].child = -1;
        rmodels[i].status = RStatus.Unloaded;
        rmodels[i].exit_code = code;
        rmodels[i].stopping = false;
        // on_unloaded
        mem_release(i);
        rset(rmodels[i].mem_eff, "");
        notify_sse("status_change", rname(i), str("{\"status\":\"unloaded\",\"exit_code\":", code, "}"));
        rfree(rmodels[i].info);
        rmodels[i].info = Run {};
        rset(rmodels[i].out, "");
        rset(rmodels[i].err, "");
    }
    return any;
}

// server_monitor's on_line: a log line forwarded with the child's port, a command handled
fn on_child_line(i: i64, stream: i64, text: const u8[:]) {
    let line = if text.len > 0 && text[text.len - 1] == '\r' { text[..text.len - 1] } else { text };
    var port: u8[>..] = [];
    let digits = str(rmodels[i].port);
    for _ in max(0, 5 - digits.len) { port.push(' '); }
    port.append(digits);
    if stream == 1 { log(str("[", port, "] ", line)); }
    else if starts_with(line, CMD_CHILD_TO_ROUTER_STATE) { child_line(i, line); }
    else { srv_log("on_line", str("[", port, "] unexpected output on the command pipe: ", line)); }
}

// handle_child_state: a command on the child's stdout
fn child_line(i: i64, line: const u8[:]) {
    jdoc::reset();
    let v = jdoc::parse(line[CMD_CHILD_TO_ROUTER_STATE.len..]);
    let state = jdoc::get_str(v, "state", "");
    let payload = jdoc::get(v, "payload");
    if state == "ready" {
        rmodels[i].status = RStatus.Loaded;
        if payload >= 0 && jdoc::is_obj(payload) && jdoc::len(payload) > 0 {
            var o: u8[>..] = [];
            o.push('{');
            for j in jdoc::len(payload) {
                guard jdoc::key(payload, j) != "memory" else { continue; }
                k(o, jdoc::key(payload, j));
                jdoc::dump(o, jdoc::at(payload, j));
            }
            o.push('}');
            rset(rmodels[i].info, o);
            // the child replaces both arrays in full; a bad or missing value changes nothing
            let ca = jdoc::get(payload, "architecture");
            if ca >= 0 && jdoc::is_obj(ca) {
                for key, n in ["input_modalities", "output_modalities"] {
                    let arr = jdoc::get(ca, key);
                    guard arr >= 0 && jdoc::is_arr(arr) else { continue; }
                    var valid = true;
                    for j in jdoc::len(arr) { if !jdoc::is_str(jdoc::at(arr, j)) { valid = false; } }
                    guard valid else { continue; }
                    var a: u8[>..] = [];
                    jdoc::dump(a, arr);
                    if n == 0 { rset(rmodels[i].arch_in, a); } else { rset(rmodels[i].arch_out, a); }
                }
            }
            // the child's memory report, given on to the clients (server_model_memory)
            var mem: u8[>..] = [];
            let mv = jdoc::get(payload, "memory");
            if mv >= 0 && jdoc::is_obj(mv) { jdoc::dump(mem, mv); }
            mem_on_ready(i, mem);
            notify_sse("status_change", rname(i), str("{\"status\":\"loaded\",\"info\":", o, if mem.len > 0 { str(",\"memory\":", mem) } else { str("") }, "}"));
        } else {
            mem_on_ready(i, "");
            notify_sse("status_change", rname(i), "{\"status\":\"loaded\"}");
        }
    } else if state == "loading" {
        rmodels[i].status = RStatus.Loading;
        var d: u8[>..] = [];
        d.append("{\"status\":\"loading\"");
        if payload >= 0 && !jdoc::is_null(payload) { d.append(",\"progress\":"); jdoc::dump(d, payload); }
        d.push('}');
        notify_sse("status_change", rname(i), d);
    } else if state == "downloading" {
        let result = jdoc::get_str(payload, "result", "");
        let url = jdoc::get_str(payload, "url", "");
        if result == "download_finished" || result == "download_failed" {
            download_done(i, result == "download_finished");
            if rmodels[i].child >= 0 { proc::child_write(rmodels[i].child, str(CMD_ROUTER_TO_CHILD_EXIT, "\n")); }
        } else if url.len > 0 {
            download_progress(i, url, jdoc::get_int(payload, "downloaded", 0), jdoc::get_int(payload, "total", 0));
        }
    } else if state == "sleeping" {
        rmodels[i].status = RStatus.Sleeping;
        mem_release(i);     // on_sleeping
        notify_sse("status_change", rname(i), "{\"status\":\"sleeping\"}");
    }
}

// A request waiting for its model to be ready (with the ticket of its
// conversation, 0 without one), and one passed on to a child.
struct RWait { w: Waiting, model: i64, queued: bool = false, saw_loading: bool = false, conv: Run = Run {}, ticket: i64 = 0 }
var rwaits: RWait[>..] = [];
struct RProxy { model: i64, flag: i64, thread: i64, counted: bool }
var rproxies: RProxy[>..] = [];

// conv_model_tracker: the model that serves each conversation (the
// X-Conversation-Id of a request passed on), for the stream routes; its
// ticket, which a stop or a newer request of the id invalidates, cancels a
// request still waiting for its model.
struct ConvModel { conv: Run, model: i64, ticket: i64 }
var conv_models: ConvModel[>..] = [];
var conv_next_ticket = 1;

fn conv_at(conv: const u8[:]) -> i64 {
    for e, k in conv_models { if rget(e.conv) == conv { return k; } }
    return -1;
}
// remember: the ticket of this registration, 0 when nothing was registered
fn conv_remember(conv: const u8[:], i: i64) -> i64 {
    guard conv.len > 0 else { return 0; }
    let ticket = conv_next_ticket;
    conv_next_ticket++;
    let k = conv_at(conv);
    if k >= 0 {
        conv_models[k].model = i;
        conv_models[k].ticket = ticket;
    } else {
        conv_models.push(ConvModel { conv: rkeep(conv), model: i, ticket: ticket });
    }
    return ticket;
}
fn conv_alive(conv: const u8[:], ticket: i64) -> bool {
    let k = conv_at(conv);
    return k >= 0 && conv_models[k].ticket == ticket;
}
// lookup: the model of a conversation, -1 none
fn conv_model(conv: const u8[:]) -> i64 {
    guard conv.len > 0 else { return -1; }
    let k = conv_at(conv);
    return if k >= 0 { conv_models[k].model } else { -1 };
}
fn conv_forget(conv: const u8[:]) {
    let k = conv_at(conv);
    guard k >= 0 else { return; }
    rfree(conv_models[k].conv);
    conv_models[k] = conv_models[conv_models.len - 1];
    conv_models.pop();
}
// resolve_child_for_conv: the model of a conversation if it is loaded, -1 otherwise
fn conv_owner(conv: const u8[:]) -> i64 {
    // resolve_child_for_conv: the tracked model's meta
    if conv_model(conv) >= 0 { sync_models(); }
    let i = conv_model(conv);
    return if i >= 0 && rmodels[i].status == RStatus.Loaded { i } else { -1 };
}

// proxy_request: a thread passes the request on to the child and its
// response back; counted, it keeps the model busy; detached (a session's
// request that waited for its model), it goes on when its client leaves
fn start_proxy(w: Waiting, i: i64, post: bool, counted: bool, detached: bool) {
    if post { rmodels[i].last_used = time_ns() / 1000000; }
    if counted { rmodels[i].req_count++; }
    let flag = proc::flag_new();
    let th = thread_spawn(proxy_main, rmodels[i].port, w.reply, w.piece, w.job, flag, detached);
    rproxies.push(RProxy { model: i, flag: flag, thread: th, counted: counted });
}

// the proxies done: their threads joined
fn reap_proxies() {
    var k = 0;
    while k < rproxies.len {
        if proc::flag_is_done(rproxies[k].flag) {
            thread_wait(rproxies[k].thread);
            proc::flag_free(rproxies[k].flag);
            let i = rproxies[k].model;
            if rproxies[k].counted && rmodels[i].req_count > 0 {
                rmodels[i].req_count--;
                if rmodels[i].req_count == 0 { q_tick(); }
            }
            rproxies[k] = rproxies[rproxies.len - 1];
            rproxies.pop();
        } else {
            k++;
        }
    }
}

// ensure_model_ready's wait: the requests on their way once their model is
// ready; the head of the queue loads its model once there is room; an error
// if the model came up and went down
fn serve_rwaits() {
    var k = 0;
    while k < rwaits.len {
        let i = rwaits[k].model;
        let st = rmodels[i].status;
        var done = false;
        if st == RStatus.Loaded || st == RStatus.Sleeping {
            if rwaits[k].queued { q_leave(i); }
            let conv = rget(rwaits[k].conv);
            if rwaits[k].ticket != 0 && !conv_alive(conv, rwaits[k].ticket) {
                srv_log("operator()", str("request for conv_id=", conv, " cancelled while model name=", rname(i), " was loading"));
                reply_to = rwaits[k].w.reply;
                reply_piece = rwaits[k].w.piece;
                reply_job = rwaits[k].w.job;
                respond_error(ErrorKind.InvalidRequest, "request cancelled by a stop while the model was loading");
                http::shared_release(blob_of(rwaits[k].w.job));
            } else {
                start_proxy(rwaits[k].w, i, true, true, rwaits[k].ticket != 0);
            }
            done = true;
        } else if st == RStatus.Loading {
            rwaits[k].saw_loading = true;
        } else if rwaits[k].saw_loading || !rwaits[k].queued {
            if rwaits[k].queued { q_leave(i); q_tick(); }
            reply_to = rwaits[k].w.reply;
            reply_piece = rwaits[k].w.piece;
            reply_job = rwaits[k].w.job;
            if is_failed(i) { respond_error(ErrorKind.Server, str("model name=", rname(i), " failed to load")); }
            else { respond_error(ErrorKind.InvalidRequest, str("model name=", rname(i), " is not running")); }
            http::shared_release(blob_of(rwaits[k].w.job));
            done = true;
        } else if q_try_claim(i) {
            srv_log("ensure_model_ready", str("slot available, loading queued model name=", rname(i)));
            let e = load_model(i);
            if e.len > 0 { srv_log("ensure_model_ready", str("queued load of name=", rname(i), " did not go through: ", e)); }
            q_claim_done(i, e.len == 0);
            q_tick();
        }
        if done {
            rfree(rwaits[k].conv);
            rwaits[k] = rwaits[rwaits.len - 1];
            rwaits.pop();
        } else {
            k++;
        }
    }
}

// is_autoload: ?autoload= or --models-autoload
fn autoload_of() -> bool {
    let a = query_param("autoload");
    guard a.len > 0 else { return arg::params.models_autoload; }
    return a == "true" || a == "1";
}

// A request to the router: its own routes, or passed on to the model it names.
fn router_handle(w: Waiting, raw: const u8[:]) -> bool {
    streaming = false;
    client_gone = false;
    let st = net::take_request(raw);
    if st > 0 { respond_error(ErrorKind.InvalidRequest, net::status_text(st)); return false; }
    let method = net::method();
    guard take_form() else { return false; }
    let path, served = unprefixed(net::path(), arg::params.api_prefix);
    if !authorized() { respond_unauthorized(); return false; }
    guard served else { respond_error(ErrorKind.NotFound, "File Not Found"); return false; }
    let get = method == "GET";
    let post = method == "POST";
    let del = method == "DELETE";
    var keep = false;
    fn body() {
        if get && (path == "/models" || path == "/v1/models") { route_router_models(); }
        else if get && path == "/v1/stream" { keep = route_router_stream_get(w); }
        else if post && path == "/v1/streams/lookup" { route_router_streams_lookup(); }
        else if del && path == "/v1/stream" { route_router_stream_delete(); }
        else if get && path == "/props" && query_param("model").len == 0 { route_router_props(); }
        else if get && path == "/models/sse" { keep = route_models_sse(w); }
        else if post && path == "/models/load" { route_models_load(); }
        else if post && path == "/models/unload" { keep = route_models_unload(w); }
        else if del && path == "/models" { keep = route_models_delete(w); }
        else if post && path == "/models" { route_models_post(); }
        else if is_proxied(method, path) { keep = route_proxy(w, post); }
        else if is_disabled_feature(method, path) { respond_disabled(); }
        else { respond_error(ErrorKind.NotFound, "File Not Found"); }
    }
    exception::try<Fail>(body) { f => send_error(f.kind, fail_msg); };
    return keep;
}

// server_setup_features' routes of the features not ported, as llama-server
// registers them when they are off (res_403): the CORS proxy (--ui-mcp-proxy)
// and the server tools (--tools, MCP servers)
fn is_disabled_feature(method: const u8[:], path: const u8[:]) -> bool {
    if method == "GET" { return ["/cors-proxy", "/tools", "/tools/tasks/events", "/tools/tasks/output"].contains(path); }
    if method == "POST" { return ["/cors-proxy", "/tools", "/tools/tasks"].contains(path); }
    return method == "DELETE" && path == "/tools/tasks";
}

fn respond_disabled() {
    respond_with(403, "application/json; charset=utf-8", "{\"error\":{\"message\":\"this feature is disabled\",\"type\":\"feature_disabled\"}}");
}

// server.cpp's routes a router passes on to the model's child
fn is_proxied(method: const u8[:], path: const u8[:]) -> bool {
    if method == "GET" {
        return path == "/metrics" || path == "/props" || path == "/slots" || path == "/lora-adapters";
    }
    guard method == "POST" else { return false; }
    return path == "/props" || path == "/completion" || path == "/completions" || path == "/v1/completions" ||
           path == "/chat/completions" || path == "/v1/chat/completions" || path == "/v1/chat/completions/control" ||
           path == "/responses" || path == "/v1/responses" || path == "/v1/messages" || path == "/v1/messages/count_tokens" ||
           path == "/v1/audio/transcriptions" || path == "/audio/transcriptions" || path == "/tts" || path == "/v1/audio/speech" ||
           path == "/audio/speech" || path == "/infill" || path == "/embedding" || path == "/embeddings" || path == "/v1/embeddings" ||
           path == "/rerank" || path == "/reranking" || path == "/v1/rerank" || path == "/v1/reranking" ||
           path == "/tokenize" || path == "/detokenize" || path == "/apply-template" ||
           path == "/chat/completions/input_tokens" || path == "/v1/chat/completions/input_tokens" ||
           path == "/responses/input_tokens" || path == "/v1/responses/input_tokens" ||
           path == "/lora-adapters" || starts_with(path, "/slots/");
}

// proxy_get, proxy_post: the model validated (router_validate_model), loaded if
// autoload, the request passed on now or once it is ready; true when it is kept
fn route_proxy(w: Waiting, post: bool) -> bool {
    var name: u8[>..] = [];
    if post {
        let b = body_json();
        name.append(jdoc::get_str(b, "model", ""));
    } else {
        name.append(url_decode(query_param("model")));
    }
    let autoload = autoload_of();
    guard name.len > 0 else { fail(ErrorKind.InvalidRequest, "model name is missing from the request"); return false; }
    sync_models();
    let i = find_model(name);
    guard i >= 0 else { fail(ErrorKind.InvalidRequest, str("model '", name, "' not found")); return false; }
    if !autoload && !is_running(i) { fail(ErrorKind.InvalidRequest, "model is not loaded"); return false; }
    // the model that serves the conversation, remembered before the wait so that a stop can cancel it
    let conv = if post { net::header("X-Conversation-Id") } else { "" };
    let ticket = if post { conv_remember(conv, i) } else { 0 };
    let st = rmodels[i].status;
    if autoload && st != RStatus.Loaded && st != RStatus.Sleeping {
        // ensure_model_ready: an unloaded model queued, its requests waiting for it
        let queued = st == RStatus.Unloaded;
        if queued { q_join(i); q_tick(); }
        srv_log("ensure_model_ready", str("waiting until model name=", rname(i), " is fully loaded..."));
        rwaits.push(RWait { w: w, model: i, queued: queued, conv: rkeep(conv), ticket: ticket });
        return true;
    }
    guard is_running(i) else { fail(ErrorKind.InvalidRequest, str("model name=", rname(i), " is not running")); return false; }
    start_proxy(w, i, post, true, false);
    return true;
}

// GET /v1/stream?conv_id=<id>&from=N: passed on to the child that serves
// the conversation; a retry later while its model loads
fn route_router_stream_get(w: Waiting) -> bool {
    let conv = url_decode(query_param("conv_id"));
    guard conv.len > 0 else { fail(ErrorKind.InvalidRequest, "Missing conversation id in path"); return false; }
    let i = conv_owner(conv);
    if i < 0 {
        let t = conv_model(conv);
        if t >= 0 && rmodels[t].status == RStatus.Loading {
            fail(ErrorKind.Unavailable, "Stream owner model is loading, retry later");
        }
        fail(ErrorKind.NotFound, "Stream not found or expired");
        return false;
    }
    start_proxy(w, i, false, false, false);
    return true;
}

// POST /v1/streams/lookup: each id asked of the child that serves it, the
// children's answers one after the other
fn route_router_streams_lookup() {
    jdoc::reset();
    var o: u8[>..] = [];
    o.push('[');
    guard jdoc::parse_error_of(net::body).len == 0 else { o.push(']'); respond_json(o); return; }
    let body = jdoc::parse(net::body);
    // the children that serve the ids, in the order of their first id
    var ports: i64[>..] = [];
    var owners: i64[>..] = [];         // each id's child's port, 0 none
    let arr = jdoc::get(body, "conversation_ids");
    let n_ids = if jdoc::is_obj(body) && jdoc::is_arr(arr) { jdoc::len(arr) } else { 0 };
    for j in n_ids {
        let v = jdoc::at(arr, j);
        let i = if jdoc::is_str(v) && jdoc::str_of(v).len > 0 { conv_owner(jdoc::str_of(v)) } else { -1 };
        let port = if i >= 0 { rmodels[i].port } else { 0 };
        owners.push(port);
        if port > 0 && !ports.contains(port) { ports.push(port); }
    }
    for p in ports {
        var req: u8[>..] = [];
        req.append("{\"conversation_ids\":[");
        for j in n_ids {
            guard owners[j] == p else { continue; }
            if req.len > 21 { req.push(','); }
            jdoc::put_str(req, jdoc::str_of(jdoc::at(arr, j)));
        }
        req.append("]}");
        var answer: u8[>..] = [];
        let status = net::request_timed(CHILD_ADDR, p, "POST", "/v1/streams/lookup", req, answer, STREAM_LOOKUP_TIMEOUT_MS);
        guard status == 200 else { continue; }
        child_entries(o, answer);
    }
    o.push(']');
    respond_json(o);
}
let STREAM_LOOKUP_TIMEOUT_MS = 250;

// the objects of a child's array of sessions appended to out's
fn child_entries(out: u8[>..]&, answer: const u8[:]) {
    jdoc::reset();
    guard jdoc::parse_error_of(answer).len == 0 else { return; }
    let a = jdoc::parse(answer);
    guard jdoc::is_arr(a) else { return; }
    for j in jdoc::len(a) {
        let e = jdoc::at(a, j);
        guard jdoc::is_obj(e) else { continue; }
        if out.len > 1 { out.push(','); }
        jdoc::dump(out, e);
    }
}

// DELETE /v1/stream?conv_id=<id>: passed on to the child that serves the
// conversation; its model still loading, the request waiting for it cancelled
fn route_router_stream_delete() {
    let conv = url_decode(query_param("conv_id"));
    guard conv.len > 0 else { fail(ErrorKind.InvalidRequest, "Missing conversation id in path"); return; }
    let i = conv_owner(conv);
    if i >= 0 {
        var answer: u8[>..] = [];
        net::request_timed(CHILD_ADDR, rmodels[i].port, "DELETE", str("/v1/stream?conv_id=", encode_qs(conv)), "", answer,
                           STREAM_LOOKUP_TIMEOUT_MS);
    } else if conv_model(conv) >= 0 {
        srv_log("operator()", str("router stop for conv_id=", conv, " while model name=", rname(conv_model(conv)),
                                  " is loading, cancelling the pending request"));
    } else {
        srv_log("operator()", str("router stop for unknown conv_id=", conv, ", no owning child in the conv map"));
    }
    conv_forget(conv);
    respond_with(204, "application/json", "");
}

// encode_qs: a query's value with all but the unreserved characters %-escaped
fn encode_qs(v: const u8[:]) -> u8[>..] {
    var out: u8[>..] = [];
    for c in v {
        if (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~' {
            out.push(c);
        } else {
            format(out, "%", hex_digit(c >> 4), hex_digit(c & 15));
        }
    }
    return out;
}
fn hex_digit(d: u8) -> u8 { if d < 10 { '0' + d } else { 'A' + d - 10 } }

// POST /models/load
fn route_models_load() {
    let b = body_json();
    sync_models();
    let i = find_model(jdoc::get_str(b, "model", ""));
    guard i >= 0 else { fail(ErrorKind.NotFound, "model is not found"); return; }
    guard !is_running(i) else { fail(ErrorKind.InvalidRequest, "model is already running"); return; }
    let e = load_model(i);
    guard e.len == 0 else { fail(ErrorKind.Server, e); return; }
    respond_json("{\"success\":true}");
}

// POST /models/unload[?wait=1]: a download stopped (its partial files kept), the
// request waiting for its end; or an instance stopped, with wait until it is down (or
// started again, on another port); true while the request waits
struct RUnload { w: Waiting, model: i64, port: i64, wait: bool }
var runloads: RUnload[>..] = [];

fn route_models_unload(w: Waiting) -> bool {
    let b = body_json();
    sync_models();
    let i = find_model(jdoc::get_str(b, "model", ""));
    guard i >= 0 else { fail(ErrorKind.InvalidRequest, "model is not found"); return false; }
    let downloading = rmodels[i].status == RStatus.Downloading;
    guard is_running(i) || downloading else { fail(ErrorKind.InvalidRequest, "model is not running"); return false; }
    let wait = query_param("wait") == "1" || query_param("wait") == "true";
    if downloading {
        srv_log("unload", str("cancelling download for model name=", rname(i)));
        rmodels[i].dl_stop = true;
        if rmodels[i].child >= 0 && !proc::child_write(rmodels[i].child, str(CMD_ROUTER_TO_CHILD_EXIT, "\n")) { proc::child_terminate(rmodels[i].child); }
        runloads.push(RUnload { w: w, model: i, port: rmodels[i].port, wait: false });
        return true;
    }
    let port = rmodels[i].port;
    unload_model(i);
    guard wait else { respond_json("{\"success\":true}"); return false; }
    runloads.push(RUnload { w: w, model: i, port: port, wait: true });
    return true;
}

// The unload requests whose download has ended, or whose instance is down or runs again elsewhere
fn serve_runloads() {
    var k = 0;
    while k < runloads.len {
        let u = runloads[k];
        let i = u.model;
        let done = if u.wait { !is_running(i) || rmodels[i].port != u.port } else { rmodels[i].status != RStatus.Downloading };
        guard done else { k++; continue; }
        reply_to = u.w.reply;
        reply_piece = u.w.piece;
        reply_job = u.w.job;
        respond_json("{\"success\":true}");
        http::shared_release(blob_of(u.w.job));
        runloads.remove_at(k);
    }
}

// server_unfinished_downloads: the downloads of the router not finished, by
// their tag, with the sidecars asked for and their partial files (kind, path),
// kept in the cache (unfinished-downloads.json) across runs
struct Unfinished { model: Run = Run {}, sidecars: Run = Run {}, partials: Run = Run {} }   // NUL-ended; partials kind and path
var unfinished: Unfinished[>..] = [];

fn unfinished_path() -> u8[>..] { str(download::cache_dir(), "/unfinished-downloads.json") }

fn unfinished_load() {
    var raw: u8[>..] = [];
    guard read_file(unfinished_path(), raw) else { return; }
    let root = jdoc::parse(raw);
    guard root >= 0 else {
        write_stderr(str("failed to read unfinished downloads: ", jdoc::err, "\n"));
        return;
    }
    let ds = jdoc::get(root, "downloads");
    guard jdoc::is_arr(ds) else { return; }
    for k in jdoc::len(ds) {
        let d = jdoc::at(ds, k);
        let model = jdoc::get_str(d, "model", "");
        guard model.len > 0 else { continue; }
        var sc: u8[>..] = [];
        let ss = jdoc::get(d, "sidecars");
        if jdoc::is_arr(ss) { for j in jdoc::len(ss) { let x = jdoc::at(ss, j); if jdoc::is_str(x) { sc.append(jdoc::str_of(x)); sc.push(0); } } }
        var pa: u8[>..] = [];
        let ps = jdoc::get(d, "partials");
        if jdoc::is_arr(ps) {
            for j in jdoc::len(ps) {
                let x = jdoc::at(ps, j);
                pa.append(jdoc::get_str(x, "kind", "")); pa.push(0);
                pa.append(jdoc::get_str(x, "path", "")); pa.push(0);
            }
        }
        unfinished.push(Unfinished { model: rkeep(model), sidecars: rkeep(sc), partials: rkeep(pa) });
    }
}

// save: as nlohmann dumps it, the keys sorted
fn unfinished_save() {
    var o: u8[>..] = [];
    o.append("{\"downloads\":[");
    for d, k in unfinished {
        if k > 0 { o.push(','); }
        o.append("{\"model\":");
        jdoc::put_str(o, rget(d.model));
        o.append(",\"partials\":[");
        let pa = download::split_nul(rget(d.partials));
        var j = 0;
        while j + 1 < pa.len {
            if j > 0 { o.push(','); }
            o.append("{\"kind\":");
            jdoc::put_str(o, pa[j]);
            o.append(",\"path\":");
            jdoc::put_str(o, pa[j + 1]);
            o.push('}');
            j += 2;
        }
        o.append("],\"sidecars\":[");
        for x, n in download::split_nul(rget(d.sidecars)) { if n > 0 { o.push(','); } jdoc::put_str(o, x); }
        o.append("]}");
    }
    o.append("]}");
    if !write_file_atomic(unfinished_path(), o) { write_stderr("failed to record unfinished downloads\n"); }
}

fn unfinished_find(model: const u8[:]) -> i64 {
    for d, k in unfinished { if rget(d.model) == model { return k; } }
    return -1;
}

// delete_partials: the partial files (kind and path pairs) no other download shares
fn unfinished_delete_partials(parts: const u8[:]) {
    let pa = download::split_nul(parts);
    var j = 0;
    while j + 1 < pa.len {
        var shared = false;
        for d in unfinished {
            let q = download::split_nul(rget(d.partials));
            var n = 1;
            while n < q.len { if q[n] == pa[j + 1] { shared = true; } n += 2; }
        }
        if !shared { delete_file(pa[j + 1]); }
        j += 2;
    }
}

fn unfinished_remove(model: const u8[:]) -> bool {
    let k = unfinished_find(model);
    guard k >= 0 else { return false; }
    let parts = str(rget(unfinished[k].partials));
    unfinished.remove_at(k);
    unfinished_save();
    unfinished_delete_partials(parts);
    return true;
}

fn unfinished_remove_sidecar(model: const u8[:], kind: const u8[:]) -> bool {
    let k = unfinished_find(model);
    guard k >= 0 && download::split_nul(rget(unfinished[k].sidecars)).contains(kind) else { return false; }
    var sc: u8[>..] = [];
    for x in download::split_nul(rget(unfinished[k].sidecars)) { if x != kind { sc.append(x); sc.push(0); } }
    var kept: u8[>..] = [];
    var dropped: u8[>..] = [];
    let pa = download::split_nul(rget(unfinished[k].partials));
    var j = 0;
    while j + 1 < pa.len {
        if pa[j] == kind { dropped.append(pa[j]); dropped.push(0); dropped.append(pa[j + 1]); dropped.push(0); }
        else { kept.append(pa[j]); kept.push(0); kept.append(pa[j + 1]); kept.push(0); }
        j += 2;
    }
    unfinished[k].sidecars = rkeep(sc);
    unfinished[k].partials = rkeep(kept);
    unfinished_save();
    unfinished_delete_partials(dropped);
    return true;
}

// check_sidecar: a sidecar kind a download can pull
fn check_sidecar(kind: const u8[:]) {
    guard !download::SIDECAR_NAMES.contains(kind) else { return; }
    var kinds: u8[>..] = [];
    for n, k in download::SIDECAR_NAMES { if k > 0 { kinds.append(", "); } kinds.append(n); }
    fail(ErrorKind.InvalidRequest, str("unknown sidecar '", kind, "', expected one of ", kinds));
}

// POST /models {"model": repo[:tag], "sidecars": [...]}: the model downloaded into the cache by a
// child of its own (post_router_models), once its plan resolves something to download
fn route_models_post() {
    let b = body_json();
    let mv = jdoc::get(b, "model");
    let name = if mv >= 0 && jdoc::is_str(mv) { str(jdoc::str_of(mv)) } else { str("") };
    guard name.len > 0 else { fail(ErrorKind.InvalidRequest, "model must be a non-empty string"); return; }
    // parse_sidecars: by default those -hf pulls without a draft type
    var sidecars: u8[>..] = [];
    let sv = jdoc::get(b, "sidecars");
    var given = false;
    if sv >= 0 && jdoc::is_arr(sv) {
        var all_str = true;
        for j in jdoc::len(sv) { if !jdoc::is_str(jdoc::at(sv, j)) { all_str = false; } }
        if all_str {
            given = true;
            for j in jdoc::len(sv) { sidecars.append(jdoc::str_of(jdoc::at(sv, j))); sidecars.push(0); }
        }
    }
    if !given { for n, k in download::SIDECAR_NAMES { if !download::SIDECAR_DRAFT[k] { sidecars.append(n); sidecars.push(0); } } }
    for kind in download::split_nul(sidecars) { check_sidecar(kind); }
    var want = [false, false, false, false, false];
    for n, k in download::SIDECAR_NAMES { if download::split_nul(sidecars).contains(n) { want[k] = true; } }
    // validated by its plan, which the download follows
    var repo: u8[>..] = [];
    var tag: u8[>..] = [];
    guard download::split_repo_tag(name, repo, tag) else { fail(ErrorKind.InvalidRequest, download::INVALID_REPO); return; }
    let plan = download::plan_of(repo, tag, want, true);
    var any = plan.preset >= 0 || plan.primary >= 0;
    for k in plan.side { if k >= 0 { any = true; } }
    // the partial files the download writes: those not in the snapshot yet, kind and path
    var partials: u8[>..] = [];
    fn add_partial(kind: const u8[:], f: i64) {
        let local = download::get(download::files[f].local);
        guard local.len > 0 && local != download::get(download::files[f].final) else { return; }
        partials.append(kind); partials.push(0);
        partials.append(str(local, download::PARTIAL_SUFFIX)); partials.push(0);
    }
    if plan.preset >= 0 { add_partial("preset", plan.preset); }
    for f in plan.parts { add_partial("model", f); }
    for k, n in plan.side { if k >= 0 { add_partial(download::SIDECAR_NAMES[n], k); } }
    download::files.clear();
    guard any else { fail(ErrorKind.InvalidRequest, str("model '", name, "' resolves no file to download")); return; }
    srv_log("operator()", str("starting download for model '", name, "'"));
    let e = start_download(name, sidecars, partials);
    guard e.len == 0 else { fail(ErrorKind.InvalidRequest, e); return; }
    respond_json("{\"success\":true}");
}

// server_models::load with the download role: over an existing entry only a cached
// model that is idle (its download resumed), then a child that pulls it; "" or the error
fn start_download(name: const u8[:], sidecars: const u8[:], partials: const u8[:]) -> u8[>..] {
    var i = -1;
    for k in rmodels.len { if !rmodels[k].gone && rname(k) == name { i = k; } }
    if i >= 0 {
        if rmodels[i].status == RStatus.Downloading { return str("model '", name, "' is already downloading"); }
        if is_running(i) { return str("model '", name, "' is running, unload it first"); }
        if rmodels[i].source != RSource.Cache { return str("model '", name, "' already exists"); }
        srv_log("load", str("resuming download for model '", name, "'"));
    }
    // two downloads writing the same partial would interleave their bytes
    for d in unfinished {
        guard rget(d.model) != name else { continue; }
        let other = find_model(rget(d.model));
        guard other >= 0 && rmodels[other].status == RStatus.Downloading else { continue; }
        let q = download::split_nul(rget(d.partials));
        let mine = download::split_nul(partials);
        var n = 1;
        while n < q.len {
            var m = 1;
            while m < mine.len {
                if mine[m] == q[n] {
                    return str("model '", name, "' shares files with the download of '", rget(d.model), "' on its way, retry once it is done");
                }
                m += 2;
            }
            n += 2;
        }
    }
    // a fresh entry of the cache, with no preset but its name
    let p = preset::Preset { name: preset::keep(name) };
    if i < 0 {
        rmodels.push(RModel { p: p, source: RSource.Cache, .. });
        i = rmodels.len - 1;
    } else {
        rmodels[i] = RModel { p: p, source: RSource.Cache, .. };
    }
    rmodels[i].port = free_port();
    guard rmodels[i].port > 0 else { return "failed to get a port number"; }
    srv_log("load", str("spawning server instance with name=", name, " on port ", rmodels[i].port));
    update_args(i);
    rmodels[i].no_preset = true;
    var env = copy(base_env);
    set_child_env(env, ENV_ROUTER_PORT, str(router_port));
    set_child_env(env, "LLAMA_SERVER_CHILD_ROLE", "download");
    set_child_env(env, "LLAMA_ARG_HF_REPO", name);
    // the sidecars as -hf would pull them: the drafts as spec types, the mmproj by its switch
    var mmproj = false;
    var spec: u8[>..] = [];
    for n, k in download::SIDECAR_NAMES {
        guard download::split_nul(sidecars).contains(n) else { continue; }
        if download::SIDECAR_DRAFT[k] { if spec.len > 0 { spec.push(','); } spec.append(str("draft-", n)); } else { mmproj = true; }
    }
    set_child_env(env, "LLAMA_ARG_MMPROJ_AUTO", if mmproj { "1" } else { "0" });
    set_child_env(env, "LLAMA_ARG_SPEC_TYPE", if spec.len > 0 { spec[..] } else { "none" });
    srv_log("load", "spawning server instance with args:");
    each_split(rget(rmodels[i].args), 0) { if it.len > 0 { srv_log("load", str("  ", it)); } };
    let child = proc::child_spawn(rget(rmodels[i].args), env, "");
    guard child >= 0 else { return "failed to spawn server instance"; }
    rmodels[i].child = child;
    rmodels[i].status = RStatus.Downloading;
    rmodels[i].last_used = time_ns() / 1000000;
    // remember the download: the partial files carry a content hash, not the name
    let u = unfinished_find(name);
    var stale: u8[>..] = [];
    if u >= 0 {
        stale.append(rget(unfinished[u].partials));
        unfinished[u] = Unfinished { model: rkeep(name), sidecars: rkeep(sidecars), partials: rkeep(partials) };
    } else {
        unfinished.push(Unfinished { model: rkeep(name), sidecars: rkeep(sidecars), partials: rkeep(partials) });
    }
    unfinished_save();
    unfinished_delete_partials(stale);
    notify_sse("model_status", name, "{\"status\":\"downloading\"}");
    return "";
}

// update_download_progress, not done: the file's bytes, done and total, in the entry's
// loaded_info under progress, by url (in the order of nlohmann's object, its std::map); all
// of it told to the clients
struct DlEntry { url: Run = Run {}, done: i64 = 0, total: i64 = 0 }
fn download_progress(i: i64, url: const u8[:], done: i64, total: i64) {
    var es: DlEntry[>..] = [];
    var info = str(rget(rmodels[i].info));
    let v = if info.len > 0 { jdoc::parse(info) } else { -1 };
    let pr = jdoc::get(v, "progress");
    if jdoc::is_obj(pr) {
        for k in jdoc::len(pr) {
            guard jdoc::key(pr, k) != url else { continue; }
            let e = jdoc::at(pr, k);
            var r = Run {};
            rset(r, jdoc::key(pr, k));
            es.push(DlEntry { url: r, done: jdoc::get_int(e, "done", 0), total: jdoc::get_int(e, "total", 0) });
        }
    }
    var r = Run {};
    rset(r, url);
    // in its place among the others, by its bytes
    es.push(DlEntry { url: r, done: done, total: total });
    var at = es.len - 1;
    while at > 0 && compare(url, rget(es[at - 1].url)) < 0 {
        let e = es[at - 1];
        es[at - 1] = es[at];
        es[at] = e;
        at--;
    }
    var o: u8[>..] = [];
    o.append("{\"progress\":{");
    for e, k in es {
        if k > 0 { o.push(','); }
        jdoc::put_str(o, rget(e.url));
        o.append(str(":{\"done\":", e.done, ",\"total\":", e.total, "}"));
    }
    o.append("}}");
    for e in es { rfree(e.url); }
    rset(rmodels[i].info, o);
    notify_sse("download_progress", rname(i), o);
}

// update_download_progress, done: the entry downloaded (erased on the next reload), the
// clients told; a failed download keeps its record, its partial files resumable
fn download_done(i: i64, ok: bool) {
    rmodels[i].status = RStatus.Downloaded;
    need_reload = true;
    if ok {
        let u = unfinished_find(rname(i));
        if u >= 0 { unfinished.remove_at(u); unfinished_save(); }
        notify_sse("download_finished", rname(i), "");
    } else {
        notify_sse("download_failed", rname(i), if rmodels[i].dl_stop { "{\"stopped\":true}" } else { "" });
    }
}

// DELETE /models?model=X[&sidecar=Y]: a sidecar's files alone, an unfinished
// download's (no model by that name), or the model, from the mapping and the cache
// once its instance or download is gone; true while the request waits
struct RDel { w: Waiting, model: i64 }
var rdels: RDel[>..] = [];

fn route_models_delete(w: Waiting) -> bool {
    let name = url_decode(query_param("model"));
    guard name.len > 0 else { fail(ErrorKind.InvalidRequest, "model must be a non-empty string"); return false; }
    let sidecar = url_decode(query_param("sidecar"));
    if sidecar.len > 0 {
        check_sidecar(sidecar);
        // remove_sidecar: not while the model is in use
        for i in rmodels.len {
            guard !rmodels[i].gone && rname(i) == name else { continue; }
            if is_running(i) || rmodels[i].status == RStatus.Downloading { fail(ErrorKind.InvalidRequest, str("model '", name, "' is in use, unload it first")); return false; }
        }
        var ok = unfinished_remove_sidecar(name, sidecar);
        var want = [false, false, false, false, false];
        for n, k in download::SIDECAR_NAMES { if n == sidecar { want[k] = true; } }
        ok = download::remove_sidecars(name, want) || ok;
        srv_log("remove_sidecar", str("removing sidecar ", sidecar, " of model name=", name, " (", if ok { "succeeded" } else { "nothing cached" }, ")"));
        respond_json(if ok { "{\"success\":true}" } else { "{\"success\":false}" });
        return false;
    }
    if find_model(name) < 0 {
        // unfinished_downloads_remove: a download listed from an earlier run
        guard unfinished_remove(name) else { fail(ErrorKind.Server, str("model name=", name, " is not found")); return false; }
        let ok = download::remove(name);
        srv_log("unfinished_downloads_remove", str("removing unfinished download name=", name, " (", if ok { "succeeded" } else { "nothing cached" }, ")"));
        notify_sse("model_remove", name, "");
        respond_json("{\"success\":true}");
        return false;
    }
    // remove: the exact name, not an alias
    var i = -1;
    for k in rmodels.len { if !rmodels[k].gone && rname(k) == name { i = k; } }
    guard i >= 0 else { fail(ErrorKind.Server, str("model name=", name, " is not found")); return false; }
    guard rmodels[i].source == RSource.Cache else { fail(ErrorKind.Server, str("model name=", name, " is not removable (not from cache)")); return false; }
    if rmodels[i].status == RStatus.Downloading {
        srv_log("remove", str("cancelling download for model name=", name));
        rmodels[i].dl_stop = true;
        if rmodels[i].child >= 0 && !proc::child_write(rmodels[i].child, str(CMD_ROUTER_TO_CHILD_EXIT, "\n")) { proc::child_terminate(rmodels[i].child); }
        rdels.push(RDel { w: w, model: i });
        return true;
    }
    if is_running(i) {
        srv_log("remove", str("stopping model instance name=", name));
        if rmodels[i].status == RStatus.Loading && rmodels[i].child >= 0 {
            proc::child_terminate(rmodels[i].child);
            rmodels[i].stopping = true;
            rmodels[i].stop_at = time_ns() / 1000000;
        } else {
            request_stop(i);
        }
        rdels.push(RDel { w: w, model: i });
        return true;
    }
    finish_remove(i);
    respond_json("{\"success\":true}");
    return false;
}

fn finish_remove(i: i64) {
    let name = str(rname(i));
    rmodels[i].gone = true;
    unfinished_remove(name);
    let ok = download::remove(name);
    srv_log("remove", str("removing model name=", name, " from cache (", if ok { "succeeded" } else { "nothing cached" }, ")"));
    notify_sse("model_remove", name, "");
}

// The removals waiting for their instance to exit.
fn serve_rdels() {
    var k = 0;
    while k < rdels.len {
        let i = rdels[k].model;
        guard rmodels[i].child < 0 && (rmodels[i].status == RStatus.Unloaded || rmodels[i].status == RStatus.Downloaded) else { k++; continue; }
        finish_remove(i);
        reply_to = rdels[k].w.reply;
        reply_piece = rdels[k].w.piece;
        reply_job = rdels[k].w.job;
        respond_json("{\"success\":true}");
        http::shared_release(blob_of(rdels[k].w.job));
        rdels.remove_at(k);
    }
}

// The engine's loop in router mode.
fn router_engine(box: http::Box) {
    let jobs = plod::Jobs<Job> { .. };
    while !http::mail_stopped(box) {
        let busy = rwaits.len > 0 || rproxies.len > 0 || rdels.len > 0 || runloads.len > 0 || any_child();
        http::mail_wait(box, if busy { 20 } else { -1 });
        http::mail_take(box) { key, tag, bytes => plod::lane_job(jobs, bytes) { u, a => router_run(u, a); }; };
        poll_children();
        serve_rwaits();
        serve_rdels();
        serve_runloads();
        reap_proxies();
    }
    end_sse();
    // unload_all: the measures cancelled, every child asked to exit, then waited for
    meas_queue.clear();
    if meas_child >= 0 {
        srv_log("cancel_measurements", str("stopping measure process for model name=", rname(meas_model)));
        proc::child_terminate(meas_child);
    }
    for i in rmodels.len { if rmodels[i].child >= 0 { unload_model(i); } }
    while any_child() { poll_children(); sleep_ms(10); }
    http::mail_close(box);
}

fn any_child() -> bool {
    for r in rmodels { if r.child >= 0 { return true; } }
    return meas_child >= 0;
}

fn router_run(u: Job.Request, a: plod::Asked<Job>&) {
    a.replied = true;
    let w = Waiting { reply: a.reply, piece: a.piece, job: a.job };
    let req = blob_of(w.job);
    var raw: u8[>..] = [];
    http::shared_append(req, 0, http::shared_len(req), raw);
    guard http::mail_live(w.reply) else { http::shared_release(req); return; }
    reply_to = w.reply;
    reply_piece = w.piece;
    reply_job = w.job;
    // a request passed on keeps its blob until its proxy has sent it
    if !router_handle(w, raw) { http::shared_release(req); }
}

// should_strip_proxy_header
fn strip_response_field(name: const u8[:]) -> bool {
    let l = lower_ascii(name);
    return l == "server" || l == "transfer-encoding" || l == "content-length" || l == "keep-alive" || starts_with(l, "access-control-");
}

fn lower_ascii(s: const u8[:]) -> u8[>..] {
    var o: u8[>..] = [];
    for c in s { o.push(if c >= 'A' && c <= 'Z' { c + 32 } else { c }); }
    return o;
}

// A proxied request's thread: the request to the child (without the
// browser's origin fields), the child's response to the worker as it comes.
thread_fn proxy_main(port: i64, reply: http::MailAddress, piece: i64, job: Job, flag: i64, detached: bool) {
    let req = blob_of(job);
    var raw: u8[>..] = [];
    http::shared_append(req, 0, http::shared_len(req), raw);
    http::shared_release(req);
    reply_to = reply;
    reply_piece = piece;
    reply_job = job;
    proxy_to(port, raw, detached);
    proc::flag_done(flag);
}

fn proxy_to(port: i64, raw: const u8[:], detached: bool) {
    let end = find(raw, "\r\n\r\n");
    guard end > 0 else { respond_error(ErrorKind.Server, "bad request"); return; }
    let head = raw[..end];
    let body = raw[end + 4..];
    let le = find(head, "\r\n");
    let first = if le >= 0 { head[..le] } else { head };
    var out: u8[>..] = [];
    out.append(first);
    format(out, "\r\nHost: ", CHILD_ADDR, ":", port, "\r\nConnection: close\r\n");
    if le >= 0 {
        let lines = split_lines(head[le + 2..]);
        each_split(lines, 0) {
            let colon = find(it, ":");
            if colon > 0 {
                let name = lower_ascii(it[..colon]);
                if name != "origin" && !starts_with(name, "sec-fetch-") && name != "host" && name != "connection" &&
                   name != "content-length" && name != "transfer-encoding" {
                    out.append(it);
                    out.append("\r\n");
                }
            }
        };
    }
    format(out, "Content-Length: ", body.len, "\r\n\r\n");
    out.append(body);
    let fd = net::connect(CHILD_ADDR, port);
    guard fd >= 0 && net::send(fd, out) else {
        if fd >= 0 { net::close(fd); }
        respond_error(ErrorKind.Server, "failed to connect to the model instance");
        return;
    }
    // its head
    var got: u8[>..] = [];
    var buf: u8[>..] = [];
    buf.resize(16384, 0);
    var hend = -1;
    while hend < 0 {
        let n = net::recv(fd, buf);
        guard n > 0 else { net::close(fd); respond_error(ErrorKind.Server, "the model instance did not answer"); return; }
        got.append(buf[..n]);
        hend = find(got, "\r\n\r\n");
    }
    let rhead = got[..hend];
    var rest = str(got[hend + 4..]);
    let sl = find(rhead, "\r\n");
    let status_line = if sl >= 0 { rhead[..sl] } else { rhead };
    let sp = find(status_line, " ");
    let status, ok = parse_int(status_line[sp + 1..min(sp + 4, status_line.len)]);
    var content_type: u8[>..] = [];
    var fields: u8[>..] = [];
    var length = -1;
    var chunked = false;
    if sl >= 0 {
        let lines = split_lines(rhead[sl + 2..]);
        each_split(lines, 0) {
            let colon = find(it, ":");
            if colon > 0 {
                let name = it[..colon];
                let value = trim(it[colon + 1..]);
                let l = lower_ascii(name);
                if l == "content-length" { let v, vok = parse_int(value); if vok { length = v; } }
                if l == "transfer-encoding" && find(value, "chunked") >= 0 { chunked = true; }
                if l == "content-type" { content_type.clear(); content_type.append(value); }
                else if !strip_response_field(name) { fields.append(str("\t", name, ": ", value)); }
            }
        };
    }
    reply_head(status, str(content_type, fields), if chunked { -1 } else { length });
    // the body, its chunks undone
    var left = if chunked { -1 } else { length };
    var chunk_left = 0;
    var sent_end = false;
    var gone = false;           // the client left: a detached request reads on to the end
    loop {
        var data: u8[>..] = [];
        if chunked {
            var at = 0;
            loop {
                if chunk_left > 0 {
                    let n = min(chunk_left, rest.len - at);
                    guard n > 0 else { break; }
                    data.append(rest[at..at + n]);
                    at += n;
                    chunk_left -= n;
                    if chunk_left == 0 { chunk_left = -2; }
                    continue;
                }
                let e = find(rest[at..], "\r\n");
                guard e >= 0 else { break; }
                if chunk_left == -2 { at += e + 2; chunk_left = 0; continue; }
                var size_text = rest[at..at + e];
                let semi = find(size_text, ";");
                if semi >= 0 { size_text = size_text[..semi]; }
                let size, sok = parse_int(trim(size_text), 16);
                at += e + 2;
                if !sok || size == 0 { sent_end = true; break; }
                chunk_left = size;
            }
            let tail = str(rest[at..]);
            rest = copy(tail);
        } else {
            data.append(rest);
            rest.clear();
            if left >= 0 { left -= data.len; if left <= 0 { sent_end = true; } }
        }
        if (data.len > 0 || sent_end) && !gone {
            if !reply_part(data, sent_end) {
                guard detached else { break; }
                gone = true;
            }
        }
        guard !sent_end else { break; }
        let n = net::recv(fd, buf);
        if n <= 0 { if !gone { reply_part("", true); } break; }
        rest.append(buf[..n]);
    }
    net::close(fd);
}

// the lines of a head, without their CR, each NUL-ended
fn split_lines(s: const u8[:]) -> u8[>..] {
    var out: u8[>..] = [];
    each_split(s, '\n') {
        let line = if it.len > 0 && it[it.len - 1] == '\r' { it[..it.len - 1] } else { it };
        if line.len > 0 { out.append(line); out.push(0); }
    };
    return out;
}

// server_models_routes: the router's state
fn router_main() -> u8[>..] {
    srv_log("server_run_router", "starting server in router mode. models will be automatically loaded on-demand");
    var argv = console::utf8_args();
    let e = preset::load_from_args(argv, base_preset);
    guard e.len == 0 else { return e; }
    base_preset = unset_reserved(base_preset, true);
    base_preset = preset::unset_option(base_preset, "LLAMA_ARG_LOG_FILE");
    bin_path = proc::exe_path();
    base_env = proc::environment();
    router_port = arg::params.port;
    unfinished_load();
    return load_models();
}

// server_role: a child of a router (LLAMA_SERVER_ROUTER_PORT set) writes its
// states to stdout, its logs go to stderr, and it ends on the router's
// command or when its stdin closes.
let ENV_ROUTER_PORT = "LLAMA_SERVER_ROUTER_PORT";
let CMD_ROUTER_TO_CHILD_EXIT = "cmd_router_to_child:exit";
let CMD_CHILD_TO_ROUTER_STATE = "cmd_child_to_router:state:";
var managed = false;

fn is_managed_by_router() -> bool {
    var v: u8[>..] = [];
    return env(ENV_ROUTER_PORT, v);
}

// notify_to_router: {"state":...,"payload":...}
fn notify_to_router(state: const u8[:], payload: const u8[:]) {
    var o: u8[>..] = [];
    o.append(CMD_CHILD_TO_ROUTER_STATE);
    o.append("{\"state\":");
    jdoc::put_str(o, state);
    o.append(",\"payload\":");
    o.append(if payload.len > 0 { payload } else { "null" });
    o.append("}\n");
    proc::cmd_write(o);
}

// The stages of loading (load_model's load_progress_data): the router hears
// of the first and the last sample of each, and of one every 200 ms of the
// others (load_progress_callback). load_stages: their names as a JSON array.
enum LoadStage { Text, Spec, Mmproj }
var load_stages: u8[..64] = [];
var load_t_last: i64[3] = [0; 3];

fn set_load_stages(has_spec: bool, has_mmproj: bool) {
    load_stages.clear();
    load_stages.append("[\"text_model\"");
    if has_spec { load_stages.append(",\"spec_model\""); }
    if has_mmproj { load_stages.append(",\"mmproj_model\""); }
    load_stages.push(']');
}

fn load_progress(stage: LoadStage, v: f32) {
    guard managed || !router_mode else { return; }
    let k = match stage { Text => 0, Spec => 1, Mmproj => 2 };
    let t_now = ggml::time_us() / 1000;             // ggml_time_ms
    let first = load_t_last[k] == 0;
    guard first || v >= 1.0 || t_now - load_t_last[k] >= 200 else { return; }
    load_t_last[k] = t_now;
    var o: u8[>..] = [];
    o.append("{\"stages\":");
    o.append(load_stages);
    o.append(",\"current\":");
    jdoc::put_str(o, match stage { Text => "text_model", Spec => "spec_model", Mmproj => "mmproj_model" });
    o.append(",\"value\":");
    jdoc::put_f32(o, v);
    o.push('}');
    if managed { notify_to_router("loading", o); } else { notify_status("loading", str("\"progress\":", o)); }
    poll_loading_clients();
}
// While the model first loads, the engine's box: the /models/sse clients that
// come meanwhile (the workers let them through) are served at each report,
// as llama-server streams them the loading.
var loading_box = http::Box { .. };
var loading_jobs = plod::Jobs<Job> { .. };
var loading_poll = false;

fn poll_loading_clients() {
    guard loading_poll else { return; }
    http::mail_take(loading_box) { key, tag, bytes => plod::lane_job(loading_jobs, bytes) { u, a => subscribe_loading(u, a); }; };
}

// a /models/sse client while the model loads (the only request the workers send then)
fn subscribe_loading(u: Job.Request, a: plod::Asked<Job>&) {
    a.replied = true;
    http::shared_release(u.req);
    guard http::mail_live(a.reply) else { return; }
    reply_to = a.reply;
    reply_piece = a.piece;
    reply_job = a.job;
    begun = false;
    route_models_sse_single();
}

fn text_progress(v: f32) { load_progress(LoadStage.Text, v); }
fn spec_progress(v: f32) { load_progress(LoadStage.Spec, v); }
fn mmproj_progress(v: f32) { load_progress(LoadStage.Mmproj, v); }

// server_run_measure: a router's child that measures the memory of its model,
// without allocating it, at the smallest context --fit may pick and at the
// one it picks (common_measure_memory), and reports it
fn measure_main() -> i32 {
    let p = arg::params;
    model_path.append(p.model_path);
    mmproj_path.append(p.mmproj_path);
    download::resolve(model_path, mmproj_path, !p.no_mmproj);
    if model_path.len == 0 { die("--model is required"); }
    // server_prepare_params: an encoder-decoder model gets one slot; 4 in one cache unified for them, unless -np
    var n_slots = p.n_parallel;
    var kv_unified = p.kv_unified;
    if p.model_path.len > 0 && n_slots != 1 && is_enc_dec_file(model_path) {
        srv_log("server_prepare_params", "encoder-decoder model, using n_parallel = 1");
        n_slots = 1;
    }
    if n_slots < 0 {
        n_slots = 4;
        kv_unified = true;
    }
    model::n_gpu_layers = p.n_gpu_layers;
    c.n_threads = if p.n_threads > 0 { p.n_threads as! i32 } else { llama::default_threads() };
    c.n_ubatch = min(p.n_batch, p.n_ubatch);
    arg::context_params(c);
    c.unified = kv_unified && n_slots > 1;
    c.n_seq_max = n_slots;
    c.n_outputs_max = p.n_batch;            // common_context_params_to_llama's: n_batch
    c.n_pool = max(64, n_slots);
    // max: what --fit picks now
    // --kv-unified-per-slot sizes the KV pool, unless -c pins it
    var n_ctx_req = p.n_ctx;
    if p.kv_unified_per_slot > 0 && n_ctx_req == 0 && fit::min_ctx != fit::FULL {
        n_ctx_req = n_slots * p.kv_unified_per_slot;
        srv_log("server_prepare_params", str("--kv-unified-per-slot: sizing KV pool to n_parallel * kv_unified_per_slot = ", n_slots, " * ",
                                             p.kv_unified_per_slot, " = ", n_ctx_req));
    }
    let n_ctx_fit = fit::apply(c, model_path, n_ctx_req);
    var rows_max: context::MemRow[>..] = [];
    let n_ctx_max, n_ctx_train = fit::measure_rows(c, model_path, n_ctx_fit, rows_max);
    // min: the smallest context --fit may pick (it changes n_ctx only when it is 0)
    var n_ctx_min = n_ctx_req;
    if n_ctx_min == 0 && fit::enabled {
        let n_streams = if kv_unified { 1 } else { max(1, n_slots) };
        n_ctx_min = min(fit::min_ctx * n_streams, n_ctx_train * n_streams);
    }
    var rows_min: context::MemRow[>..] = [];
    if n_ctx_min == 0 || n_ctx_min >= n_ctx_max {
        n_ctx_min = n_ctx_max;
        rows_min.append(rows_max);
    } else {
        let n, _ = fit::measure_rows(c, model_path, n_ctx_min, rows_min);
        n_ctx_min = n;
    }
    var o: u8[>..] = [];
    o.push('{');
    ks(o, "result", "measured");
    ki(o, "n_ctx_train", n_ctx_train);
    k(o, "min");
    rows_json(o, n_ctx_min, rows_min);
    k(o, "max");
    rows_json(o, n_ctx_max, rows_max);
    o.push('}');
    // common_params_model::get_name: the -hf repository, else the path
    let name = if download::hf_repo.len > 0 { str(download::hf_repo) } else { str(model_path) };
    log(str("srv  server_run_m: memory measured for model name=", name, " at n_ctx=", n_ctx_min, " (min) and n_ctx=", n_ctx_max, " (max)"));
    notify_to_router("measuring", o);
    return 0;
}

// server_run_download: a router's child that pulls its model into the cache (-hf), says how it
// went, and waits for the router's exit command; a failed download ends it (download::fail)
fn download_main() -> i32 {
    let p = arg::params;
    model_path.append(p.model_path);
    mmproj_path.append(p.mmproj_path);
    // each file's progress to the router, and its stop (sent while the files come) cancels them
    download::report_to(proc::cmd_file(), CMD_CHILD_TO_ROUTER_STATE);
    let watch = thread_spawn(watch_download_stdin);
    download::resolve(model_path, mmproj_path, !p.no_mmproj);
    let ok = download::c_cancelled() == 0;
    notify_to_router("downloading", if ok { "{\"result\":\"download_finished\"}" } else { "{\"result\":\"download_failed\"}" });
    // the router's exit command after the result
    thread_wait(watch);
    log(str("srv  server_run_d: download completed ", if ok { "successfully" } else { "with errors" }));
    return 0;
}

// server_role::setup's thread in a download child: the router's exit command cancels the download
thread_fn watch_download_stdin() {
    log("srv    operator(): child server monitoring thread started, waiting for EOF on stdin...");
    var line: u8[>..] = [];
    while read_line(line) {
        if find(line, CMD_ROUTER_TO_CHILD_EXIT) >= 0 {
            log("srv    operator(): exit command received, exiting...");
            download::cancel();
            return;
        }
    }
    log("srv    operator(): EOF on stdin detected, forcing shutdown...");
    exit(1);
}

// server_role::setup's thread: the router's exit command stops the server, the end of stdin ends it
thread_fn watch_router_stdin() {
    log("srv    operator(): child server monitoring thread started, waiting for EOF on stdin...");
    var line: u8[>..] = [];
    while read_line(line) {
        if find(line, CMD_ROUTER_TO_CHILD_EXIT) >= 0 {
            log("srv    operator(): exit command received, exiting...");
            http::stop();
            return;
        }
    }
    log("srv    operator(): EOF on stdin detected, forcing shutdown...");
    exit(1);
}

fn main() {
    managed = is_managed_by_router();
    if managed && !proc::reserve_stdout() { die("failed to reserve stdout for the router"); }
    let args = console::utf8_args();
    var cfg = http::Config { workers: 2, mail_slots: 64, mail_size: 16384, max_waiting: 1024,
                             max_body: MAX_BODY, max_drain: MAX_BODY, .. };
    if !arg::parse(args, arg::Example.Server) { exit(1); }
    // a router's child that measures its model (LLAMA_SERVER_CHILD_ROLE=measure)
    var role: u8[>..] = [];
    if managed && env("LLAMA_SERVER_CHILD_ROLE", role) && role == "measure" { exit(measure_main()); }
    if managed && role == "download" { exit(download_main()); }
    // the first address of --host
    for ch0 in arg::params.hostname { if ch0 == ',' { break; } cfg.address.push(ch0); }
    cfg.port = arg::params.port as! i32;
    // -to: the time a request's head, each piece of its body and each write of the answer may take
    cfg.request_ms = arg::params.timeout_read * 1000;
    cfg.body_ms = arg::params.timeout_read * 1000;
    cfg.write_ms = arg::params.timeout_write * 1000;
    // --threads-http: the HTTP workers, each serving many connections (goose-http's own count without it)
    if arg::params.n_threads_http > 0 { cfg.workers = arg::params.n_threads_http; }
    http::exit_on_error(http::stop_on_signals());
    http::gather_budget(MAX_BODY);
    let box, e = http::mail_open(64, 256);
    http::exit_on_error(e);
    var cors = Cors { origins: [], methods: [], headers: [], credentials: arg::params.cors_credentials,
                      loopback: addr_is_loopback(host_name(cfg.address)) || host_name(cfg.address) == "localhost", managed: managed,
                      prefix: [] };
    cors.origins.append(arg::params.cors_origins);
    cors.methods.append(arg::params.cors_methods);
    cors.headers.append(arg::params.cors_headers);
    cors.prefix.append(arg::params.api_prefix);
    let app = App { engine: plod::lane_of<Job>(box, Use.Engine), cors: cors };
    // a server given no model is a router (server_role_detect)
    router_mode = !managed && arg::params.model_path.len == 0 && download::hf_repo.len == 0;
    if router_mode {
        let e = router_main();
        if e.len > 0 { srv_log("server_run_router", str("failed to initialize router models: ", e)); exit(1); }
        cors_warning();
        srv_log("server_setup", "security: router mode enabled - do not expose to untrusted environments");
        let http_thread = thread_spawn(http_main, cfg, app);
        log(str("main: server is listening on http://", cfg.address, ":", cfg.port));
        net::set_ready();
        router_engine(box);
        thread_wait(http_thread);
        return;
    }
    let http_thread = thread_spawn(http_main, cfg, app);
    log(str("main: server is listening on http://", cfg.address, ":", cfg.port));
    notify_status("loading", "");
    loading_box = box;
    loading_poll = !managed;
    setup();
    loading_poll = false;
    net::set_ready();
    log("main: model loaded");
    var info: u8[>..] = [];
    model_info(info);
    var memory: u8[>..] = [];
    memory_json(memory);
    notify_status("loaded", str("\"info\":", info, ",\"memory\":", memory));
    if managed {
        // its thread is not joined: it may still wait on stdin when the server stops another way
        let router_thread = thread_spawn(watch_router_stdin);
        // the router tracks the memory from this report
        info.pop();
        info.append(str(",\"memory\":", memory, "}"));
        notify_to_router("ready", info);
    }
    engine(box);
    // destroy(), unless it was done when the server went to sleep
    if !sleeping {
        flush_prompt_cache();
        speculative::finish();
    }
    if sleeping && draft_thread >= 0 {
        qput(DraftInit { .. });
        thread_wait(draft_thread);
    }
    if has_draft {
        qput(DraftCmd { op: DraftOp.Quit, .. });
        thread_wait(draft_thread);
    }
    thread_wait(http_thread);
    if managed { exit(0); }
}
