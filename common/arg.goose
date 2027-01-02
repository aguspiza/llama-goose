// llama.cpp's command-line parser: the options of common_params_parser_init
// (arg_opts.goose) fill a common_params (Params): first from their
// environment variables, then from the command line; -h prints them by
// section and --completion-bash a bash completion script. An invalid
// argument or value prints the message llama.cpp prints and parse returns
// false (the programs then exit with 1).
// Not ported: the system config files (config.ini, read through
// common/preset), the remote presets of -hf repos, and the options of what
// the port lacks: such an option is listed, and fails when given, with
// "not ported" as its invalid value.
// port-of: common/arg.cpp (common_arg, common_params_parse, common_params_parse_ex, common_params_print_usage, common_params_print_completion, break_str_into_lines, common_arg_utils, parse_bool_value, parse_csv_row, read_file, list_builtin_chat_templates), common/arg.h, common/common.cpp (string_process_escapes, parse_cpu_range, postprocess_cpu_params), common/common.h (LLM_FFN_EXPS_REGEX, llm_ffn_block_regex)
import std;
import .ctype;
import os;
import exception;
import ffi;
import ggml from "../ggml";
import llama from "../llama";
import llama.model;
import llama.sampler;
import llama.vocab;
import llama.chat;
import llama.context;
import .console;
import .cpu;
import .download;
import .fit;
import .json_schema;
import .jinja;
import .chat_apply;
import .number;
import .speculative;
import .arg_opts;
import .jdoc;

namespace arg;

// common_context_params_to_llama, for what the programs share: flash_attn_type (-fa on,
// off, or auto, which context::init resolves as llama.cpp's resolve_fused_ops does), the
// cache's types, --swa-full, --no-op-offload, the batch's threads and the rope's overrides.
fn context_params(c: context::Context&) {
    c.flash_attn = params.flash_attn != FaType.Disabled;
    c.flash_attn_auto = params.flash_attn == FaType.Auto;
    // the V cache made transposed when it is off from the start (attn_v_trans)
    c.v_trans = params.flash_attn == FaType.Disabled;
    c.type_k = params.cache_type_k;
    c.type_v = params.cache_type_v;
    c.swa_full = params.swa_full;
    c.attention_type = params.attention_type;
    c.op_offload = !params.no_op_offload;
    c.rope_in = params.rope;
    if params.n_threads_batch > 0 { c.n_threads_batch = params.n_threads_batch as! i32; }
    c.cpu = params.cpu;
    c.cpu_batch = params.cpu_batch;
    cpu::set_process_priority(params.cpu.prio);    // as common_init_from_params
}

// kv_cache_types: the types a KV cache may have, by their ggml names
let KV_CACHE_TYPE_IDS: i32[10] = [0, 1, 30, 43, 8, 2, 3, 20, 6, 7];   // f32 f16 bf16 f8_e4m3 q8_0 q4_0 q4_1 iq4_nl q5_0 q5_1
fn kv_cache_type_from_str(s: const u8[:]) -> i32 {
    for t in KV_CACHE_TYPE_IDS {
        if ffi::cstr(ggml::type_name(t)) == s {
            // an FP8 cache needs the model's per-layer scales (k_cache_s, v_cache_s)
            if t == 43 { invalid("not ported"); }
            return t;
        }
    }
    runtime(str("Unsupported cache type: ", s));
    return 1;
}

// llama_example: the program whose options are parsed.
enum Example {
    Batched, Debug, Common, Speculative, Completion, Cli, Embedding, Perplexity, Retrieval, Passkey,
    Imatrix, Bench, Server, CvectorGenerator, ExportLora, Mtmd, Lookup, Parallel, Tts, Diffusion,
    Finetune, FitParams, Results, ExportGraphOps, Download, Tokenize,
}

// How an option takes its value: none, a positive or negated name, an
// integer (std::stoi), a string, or two strings.
enum Kind { Void, Bool, Int, Str, StrStr }

enum ConvMode { Auto, Disabled, Enabled }            // common_conversation_mode
enum FaType { Auto, Disabled, Enabled }              // llama_flash_attn_type
enum ReasonFmt { None, Auto, Deepseek, DeepseekLegacy }  // common_reasoning_format
enum GrammarType { None, User, OutputFormat, ToolCalls }  // common_grammar_type

// common_params: the fields the port's programs read. The lists hold their
// strings each ended by a NUL.
root struct Params {
    n_predict: i64 = -1,
    n_ctx: i64 = 0,
    n_batch: i64 = 2048,
    n_ubatch: i64 = 512,
    n_keep: i64 = 0,
    n_chunks: i64 = -1,
    kl_divergence: bool = false,     // perplexity's --kl-divergence
    hellaswag: bool = false,         // --hellaswag, --hellaswag-tasks
    hellaswag_tasks: i64 = 400,
    winogrande: bool = false,        // --winogrande, --winogrande-tasks
    winogrande_tasks: i64 = 0,
    multiple_choice: bool = false,   // --multiple-choice, --multiple-choice-tasks
    multiple_choice_tasks: i64 = 0,
    ppl_stride: i64 = 0,             // --ppl-stride: the strided perplexity (perplexity_v2)
    ppl_output_type: i64 = 0,        // --ppl-output-type
    logits_file: u8[>..] = [],       // --kl-divergence-base: the base model's log-probabilities
    n_parallel: i64 = 1,
    n_sequences: i64 = 1,
    grp_attn_n: i64 = 1,
    grp_attn_w: i64 = 512,
    n_threads: i64 = -1,             // cpuparams.n_threads
    n_threads_batch: i64 = -1,       // cpuparams_batch.n_threads, -t's when not given
    cpu: llama::CpuParams = llama::CpuParams { .. },          // cpuparams' others: -C, -Cr, --cpu-strict, --prio, --poll
    cpu_batch: llama::CpuParams = llama::CpuParams { .. },    // cpuparams_batch's (-Cb...): cpu when -tb is not given
    cpu_draft: llama::CpuParams = llama::CpuParams { .. },    // speculative.draft's (-Cd...), only checked: its
    cpu_draft_batch: llama::CpuParams = llama::CpuParams { .. },    // context takes the main one's
    numa: i32 = 0,                   // --numa: a ggml_numa_strategy
    n_gpu_layers: i64 = -1,
    flash_attn: FaType = FaType.Auto,
    sampling: sampler::Params = sampler::Params { .. },
    grammar: u8[>..] = [],           // sampling.grammar's text
    grammar_type: GrammarType = GrammarType.None,
    json_schema: u8[>..] = [],       // sampling.json_schema: what an output-format grammar was built from
    model_path: u8[>..] = [],        // model.path
    mmproj_path: u8[>..] = [],       // mmproj.path
    model_alias: u8[>..] = [],       // a set: sorted, no repeats
    model_tags: u8[>..] = [],        // a set too (informational)
    prompt: u8[>..] = [],
    system_prompt: u8[>..] = [],
    prompt_file: u8[>..] = [],
    input_prefix: u8[>..] = [],
    input_suffix: u8[>..] = [],
    antiprompt: u8[>..] = [],
    image: u8[>..] = [],             // --image, --audio, --video
    out_file: u8[>..] = [],
    tts_lang: u8[>..] = [],
    tts_voice: u8[>..] = [],
    tts_speaker_file: u8[>..] = [],
    tts_speaker_text: u8[>..] = [],
    server_base: u8[>..] = [],
    usage: bool = false,
    completion: bool = false,
    use_color: bool = false,
    special: bool = false,
    interactive: bool = false,
    interactive_first: bool = false,
    path_prompt_cache: u8[>..] = [],    // --prompt-cache: the session file
    prompt_cache_all: bool = false,
    prompt_cache_ro: bool = false,
    escape: bool = true,
    multiline_input: bool = false,
    cont_batching: bool = true,
    show_timings: bool = true,
    ctx_shift: bool = false,
    kv_unified: bool = false,
    swa_full: bool = false,            // --swa-full: the sliding-window cache as large as the base one
    no_op_offload: bool = false,       // --no-op-offload: ops on host tensors stay on the CPU
    rope: context::RopeOverrides,      // --rope-scaling, --rope-scale, --rope-freq-*, --yarn-*
    cache_ram_mib: i64 = 8192,          // --cache-ram: the server's prompt cache in RAM, -1 no limit, 0 none
    cache_disk_path: u8[>..] = [],      // --cache-disk: the directory of its prompt cache on disk, empty = none
    cache_disk_max_size_mib: i64 = -1,  // -1 = no limit
    cache_disk_min_tokens: i64 = 1024,  // shorter prompts are not saved to disk
    cache_idle_slots: bool = true,
    sleep_idle_seconds: i64 = -1,       // --sleep-idle-seconds: the server sleeps after so long idle, -1 never
    // llama-diffusion-cli (common_params_diffusion)
    diffusion_steps: i64 = 128,
    diffusion_visual: bool = false,
    diffusion_eps: f32 = 0.0,           // the timesteps' epsilon
    diffusion_block_length: i64 = 0,
    diffusion_algorithm: i64 = 4,       // low confidence first
    diffusion_alg_temp: f32 = 0.0,
    diffusion_cfg_scale: f32 = 0.0,     // classifier-free guidance
    diffusion_add_gumbel_noise: bool = false,
    kv_unified_preempt: bool = true,  // pause and recompute a request when the unified KV cache is full
    warmup: bool = true,
    input_prefix_bos: bool = false,
    verbose_prompt: bool = false,
    display_prompt: bool = true,
    single_turn: bool = false,
    conversation_mode: ConvMode = ConvMode.Auto,
    no_mmproj: bool = false,
    mmproj_use_gpu: bool = true,
    n_junk: i64 = 250,
    is_pp_shared: bool = false,
    is_tg_separate: bool = false,
    n_pp: i64[>..] = [],                // batched-bench: the prompt lengths,
    n_tg: i64[>..] = [],                // the generation lengths,
    n_pl: i64[>..] = [],                // and the numbers of parallel prompts
    batched_bench_output_jsonl: bool = false,
    check: bool = false,                // results: check rather than generate
    parse_special: bool = false,        // tokenize: special tokens parsed (on by default there)
    tokenize_ids: bool = false,         // tokenize: the ids alone, as a list
    tokenize_stdin: bool = false,       // tokenize: the prompt from stdin
    tokenize_no_bos: bool = false,      // tokenize: no BOS even if the model adds one
    tokenize_show_count: bool = false,  // tokenize: the number of tokens too
    in_files: u8[>..] = [],             // imatrix: the --in-file files, each ended by a NUL
    n_out_freq: i64 = 10,               // imatrix: save every N chunks,
    n_save_freq: i64 = 0,               // a copy every N chunks,
    imat_dat: i64 = 0,                  // as .dat (1), GGUF (-1), or GGUF warning of another suffix (0)
    process_output: bool = false,       // imatrix: collect the output tensor too,
    load_mtp: bool = false,             // and the NextN layers
    compute_ppl: bool = true,
    i_chunk: i64 = 0,                   // imatrix: the chunks skipped
    show_statistics: bool = false,
    control_vectors: u8[>..] = [],      // --control-vector(-scaled): the files, each ended by a NUL,
    control_strengths: f32[>..] = [],   // and their strengths
    control_vector_layer_start: i64 = -1,
    control_vector_layer_end: i64 = -1,
    lora_paths: u8[>..] = [],           // the LoRA adapters (lora_adapters), each ended by a NUL,
    lora_scales: f32[>..] = [],         // and their scales
    lora_init_without_apply: bool = false,
    verbosity: i64 = 3,                 // LOG_LEVEL_INFO
    cvector_positive_file: u8[>..] = "tools/cvector-generator/positive.txt",
    cvector_negative_file: u8[>..] = "tools/cvector-generator/negative.txt",
    n_pca_batch: i64 = 100,
    n_pca_iterations: i64 = 1000,
    cvector_mean: bool = false,         // the mean rather than PCA
    n_ctx_checkpoints: i64 = 32,
    checkpoint_min_step: i64 = 8192,
    n_cache_reuse: i64 = 0,           // --cache-reuse: the fewest tokens of a chunk moved for reuse
    cache_type_k: i32 = 1,            // -ctk, -ctv: the KV cache's ggml types (f16)
    cache_type_v: i32 = 1,
    timeout_read: i64 = 600,          // -to: the server's read and write timeouts, in seconds
    timeout_write: i64 = 600,
    n_threads_http: i64 = -1,         // --threads-http
    api_prefix: u8[>..] = [],         // --api-prefix: the path the server serves from, without the trailing slash
    port: i64 = 9931,
    hostname: u8[>..] = "127.0.0.1",   // hostnames, comma-separated
    public_path: u8[>..] = [],
    slot_prompt_similarity: f32 = 0.1,
    cache_prompt: bool = true,
    cors_origins: u8[>..] = "*",
    cors_origins_explicit: bool = false,
    cors_methods: u8[>..] = "GET, POST, DELETE, OPTIONS",
    cors_headers: u8[>..] = "*",
    cors_credentials: bool = true,
    api_keys: u8[>..] = [],
    chat_template: u8[>..] = [],
    use_jinja: bool = true,
    enable_chat_template: bool = true,
    reasoning_format: ReasonFmt = ReasonFmt.Deepseek,
    enable_reasoning: i64 = -1,
    // default_template_kwargs: the chat template's kwargs given at startup, each
    // "key\0value\0" with the value as JSON text, at most once each
    template_kwargs: u8[>..] = [],
    preserve_reasoning_specified: bool = false,
    force_pure_content_parser: bool = false,   // --skip-chat-parsing
    reasoning_budget: i64 = -1,         // the reasoning budget's tokens, -1 unlimited
    spm_infill: bool = false,           // /infill's suffix before its prefix
    embedding: bool = false,            // the context's embeddings (--embeddings)
    pooling_type: i64 = -1,             // llama_pooling_type, -1 unspecified
    attention_type: i64 = -1,           // llama_attention_type: -1 unspecified, 0 causal, 1 non-causal
    embd_normalize: i64 = 2,            // -1 none, 0 max absolute int16, 1 taxicab, 2 euclidean, >2 p-norm
    embd_out: u8[>..] = [],             // llama-embedding's output: "", array, json, json+, raw
    embd_sep: u8[>..] = "\n",           // the prompts' separator
    cls_sep: u8[>..] = "\t",            // a classification pair's separator
    reasoning_budget_message: u8[>..] = [],
    prefill_assistant: bool = true,
    chat_input_special: bool = true,    // false: special tokens in the user input of chats tokenized as text
    webui: bool = true,              // ui
    endpoint_slots: bool = true,
    endpoint_metrics: bool = false,
    endpoint_props: bool = false,       // only POST /props, not GET
    media_path: u8[>..] = [],
    media_allow_private_urls: bool = false,
    slot_save_path: u8[>..] = [],       // --slot-save-path, ending with a separator
    kv_unified_per_slot: i64 = 0,       // max context per parallel slot; 0 = unset
    models_dir: u8[>..] = [],           // the router's: a directory of models,
    models_preset: u8[>..] = [],        // an INI file of presets,
    models_max: i64 = 4,                // the most models loaded at once (0: no limit),
    models_memory_margin: i64 = 0,      // MiB kept free per device (0: no memory accounting),
    models_autoload: bool = true,       // a model a request names loaded for it
    log_colors: i64 = -1,               // --log-colors: 1 on, 0 off, -1 auto (the port's logs have no colors)
}

var params = Params { .. };
var spec = speculative::Params { .. };     // params.speculative: what drafts, in the server

// One option as common_arg holds it: its names, value hints, environment
// variable and help are spans of text.
struct Span { at: i64, len: i64 }
struct Arg {
    id: Opt,
    kind: Kind,
    args: Span,         // the names, separated by spaces
    neg: Span,          // the negated names
    hint: Span,
    hint2: Span,
    env: Span,
    help: Span,         // with its "(env: ...)" line
    examples: u64,      // EX_* bits
    flags: u64,         // SAMPLING, SPEC
}

let SAMPLING: u64 = 1;
let SPEC: u64 = 2;

var text: u8[>..] = [];
var opts: Arg[>..] = [];
var ex_cur = Example.Common;
var adding = false;     // whether the last option added takes the help being written

fn bit(ex: Example) -> u64 {
    return match ex {
        Batched => EX_BATCHED, Debug => EX_DEBUG, Common => EX_COMMON, Speculative => EX_SPECULATIVE,
        Completion => EX_COMPLETION, Cli => EX_CLI, Embedding => EX_EMBEDDING, Perplexity => EX_PERPLEXITY,
        Retrieval => EX_RETRIEVAL, Passkey => EX_PASSKEY, Imatrix => EX_IMATRIX, Bench => EX_BENCH,
        Server => EX_SERVER, CvectorGenerator => EX_CVECTOR_GENERATOR, ExportLora => EX_EXPORT_LORA,
        Mtmd => EX_MTMD, Lookup => EX_LOOKUP, Parallel => EX_PARALLEL, Tts => EX_TTS, Diffusion => EX_DIFFUSION,
        Finetune => EX_FINETUNE, FitParams => EX_FIT_PARAMS, Results => EX_RESULTS,
        ExportGraphOps => EX_EXPORT_GRAPH_OPS, Download => EX_DOWNLOAD, Tokenize => EX_TOKENIZE,
    };
}

fn span(s: const u8[:]) -> Span {
    let at = text.len;
    text.append(s);
    return Span { at: at, len: s.len };
}

fn get(s: Span) -> const u8[:] { text[s.at..s.at + s.len] }

// add_opt: the option is kept when it is in the program's examples or the
// common ones, and not excluded from the program; its help follows (h, hi,
// hf), until the next add or close.
fn add(id: Opt, kind: Kind, args: const u8[:], neg: const u8[:], hint: const u8[:], hint2: const u8[:],
       env: const u8[:], examples: u64, excludes: u64, flags: u64) -> bool {
    close();
    guard examples & (bit(ex_cur) | EX_COMMON) != 0 && excludes & bit(ex_cur) == 0 else { return false; }
    let a = span(args);
    let n = span(neg);
    let h1 = span(hint);
    let h2 = span(hint2);
    let e = span(env);
    opts.push(Arg { id: id, kind: kind, args: a, neg: n, hint: h1, hint2: h2, env: e,
                    help: Span { at: text.len, len: 0 }, examples: examples, flags: flags });
    adding = true;
    return true;
}

// set_env's line, and the end of the last option's help.
fn close() {
    guard adding else { return; }
    adding = false;
    let o = opts.len - 1;
    if opts[o].env.len > 0 {
        text.append("\n(env: ");
        let e = opts[o].env;
        var name: u8[>..] = [];
        name.append(text[e.at..e.at + e.len]);
        text.append(name);
        text.append(")");
    }
    opts[o].help.len = text.len - opts[o].help.at;
}

fn h(s: const u8[:]) { text.append(s); }
fn hi(v: i64) { text.append(str(v)); }
fn hf(v: f64, decimals: i64) { format_flt(text, v, decimals); }

// The default chain's names and chars, for the help.
fn sampler_names() -> u8[>..] {
    var out: u8[>..] = [];
    for k, i in params.sampling.order {
        if i > 0 { out.push(';'); }
        out.append(sampler::type_to_str(k));
    }
    return out;
}

fn sampler_chars() -> u8[>..] {
    var out: u8[>..] = [];
    for k in params.sampling.order { out.push(sampler::type_to_chr(k)); }
    return out;
}

// --samplers: common_sampler_types_from_names over the names separated by ;
fn set_samplers(v: const u8[:]) {
    params.sampling.order.clear();
    each_split(v, ';') {
        let k, ok = sampler::kind_from_name(it);
        if !ok {
            var lower: u8[>..] = [];
            for c in it { lower.push(if c >= 'A' && c <= 'Z' { c + 32 } else { c }); }
            write_stderr(str("common_sampler_types_from_names: unable to match sampler by name '", lower, "'\n"));
        } else if params.sampling.order.len < params.sampling.order.cap {
            params.sampling.order.push(k);
        }
    };
    params.sampling.user_set |= sampler::USER_SAMPLERS;
}

// --sampling-seq: common_sampler_types_from_chars
fn set_sampler_chars(v: const u8[:]) {
    params.sampling.order.clear();
    for c in v {
        let k, ok = sampler::kind_from_char(c);
        if !ok {
            write_stderr(str("common_sampler_types_from_chars: unable to match sampler by char '", [c], "'\n"));
        } else if params.sampling.order.len < params.sampling.order.cap {
            params.sampling.order.push(k);
        }
    }
}

// The default DRY sequence breakers, quoted, with a newline as \n.
fn dry_breakers() -> u8[>..] {
    var out: u8[>..] = [];
    var start = 0;
    for c, k in params.sampling.dry_breakers {
        if c != 0 { continue; }
        if out.len > 0 { out.append(", "); }
        out.push('\'');
        let b = params.sampling.dry_breakers[start..k];
        if b == "\n" { out.append("\\n"); } else { out.append(b); }
        out.push('\'');
        start = k + 1;
    }
    if out.len == 0 { out.append("none"); }
    return out;
}

// list_builtin_chat_templates
fn builtin_templates() -> u8[>..] {
    var out: u8[>..] = [];
    for t, i in chat::NAMES {
        if i > 0 { out.append(", "); }
        out.append(t.name);
    }
    return out;
}

let KV_CACHE_TYPES = "f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1";

// common_arg::to_string: the names and hints, padded to column 40, then the
// help in lines of at most 70 characters, each further one indented.
fn to_string(o: Arg, out: u8[>..]&) {
    let start = out.len;
    var names: u8[>..] = [];
    names.append(get(o.args));
    if o.neg.len > 0 { names.push(' '); names.append(get(o.neg)); }
    var count = 0;
    each_split(names, ' ') { count += 1; };
    var i = 0;
    each_split(names, ' ') {
        if i == 0 {
            if count == 1 {
                out.append(it);
            } else {
                out.append(it);
                out.append(", ");
                for _ in max(0, 7 - (it.len + 2)) { out.push(' '); }
            }
        } else {
            out.append(it);
            if i < count - 1 { out.append(", "); }
        }
        i += 1;
    };
    if o.hint.len > 0 { out.push(' '); out.append(get(o.hint)); }
    if o.hint2.len > 0 { out.push(' '); out.append(get(o.hint2)); }
    if out.len - start > 40 - 3 {
        out.push('\n');
        for _ in 40 { out.push(' '); }
    } else {
        for _ in 40 - (out.len - start) { out.push(' '); }
    }
    var first = true;
    break_lines(get(o.help), 70) {
        if !first { for _ in 40 { out.push(' '); } }
        first = false;
        out.append(it);
        out.push('\n');
    };
}

// break_str_into_lines: each line of the text (getline's: no empty last
// one), longer ones wrapped at their words.
fn break_lines<F>(s: const u8[:], width: i64) {
    var start = 0;
    while start < s.len {
        var end = start;
        while end < s.len && s[end] != '\n' { end++; }
        let line = s[start..end];
        if line.len <= width {
            F(line);
        } else {
            var cur: u8[>..] = [];
            var k = 0;
            while k < line.len {
                while k < line.len && ascii::is_space(line[k]) { k++; }
                if k >= line.len { break; }
                let w0 = k;
                while k < line.len && !ascii::is_space(line[k]) { k++; }
                let word = line[w0..k];
                let sep = if cur.len > 0 { 1 } else { 0 };
                if cur.len + sep + word.len > width {
                    if cur.len > 0 { F(cur); }
                    cur.clear();
                    cur.append(word);
                } else {
                    if cur.len > 0 { cur.push(' '); }
                    cur.append(word);
                }
            }
            if cur.len > 0 { F(cur); }
        }
        start = end + 1;
    }
}


fn is_truthy(v: const u8[:]) -> bool { v == "on" || v == "enabled" || v == "true" || v == "1" }
fn is_falsey(v: const u8[:]) -> bool { v == "off" || v == "disabled" || v == "false" || v == "0" }
fn is_autoy(v: const u8[:]) -> bool { v == "auto" || v == "-1" }

// The error of a handler, or of the parse as a whole; runtime is a
// std::runtime_error rather than an std::invalid_argument (the program then
// exits rather than returning false).
struct Fail { runtime: bool }
var err: u8[>..] = [];

// string_split<int>: the values between commas (a last empty one left out,
// as std::getline does), each read as `stream >> int` reads it: blanks
// skipped, a sign, digits up to the first other byte; none, or past an int,
// is an invalid value.
fn split_ints(v: const u8[:], out: i64[>..]&) {
    var start = 0;
    while start < v.len {
        var end = start;
        while end < v.len && v[end] != ',' { end++; }
        let tok = v[start..end];
        var i = 0;
        while i < tok.len && ascii::is_space(tok[i]) { i++; }
        var neg = false;
        if i < tok.len && (tok[i] == '+' || tok[i] == '-') { neg = tok[i] == '-'; i++; }
        let d0 = i;
        var x = 0;
        var ok = true;
        while i < tok.len && ascii::is_digit(tok[i]) {
            if ok {
                x = x * 10 + (tok[i] - '0');
                if x > 2147483648 { ok = false; }
            }
            i++;
        }
        if i == d0 || !ok || (!neg && x > 2147483647) { invalid(str("invalid value: \"", tok, "\"")); }
        out.push(if neg { -x } else { x });
        start = end + 1;
    }
}

fn invalid(msg: const u8[:]) {
    err.clear();
    err.append(msg);
    exception::throw(Fail { runtime: false });
}

fn runtime(msg: const u8[:]) {
    err.clear();
    err.append(msg);
    exception::throw(Fail { runtime: true });
}

fn parse_bool_value(v: const u8[:]) -> bool {
    if is_truthy(v) { return true; }
    if !is_falsey(v) { invalid("invalid boolean value"); }
    return false;
}

// std::stoi, std::stof and std::stoul: the number at the start of the text.
fn stoi(v: const u8[:]) -> i64 {
    var ok = 0;
    let n = number::c_stoi(v, 10, ok);
    if ok == 0 { invalid("stoi"); }
    return n;
}

extern fn c_stof(s: const u8[:], used: i64&) -> f32 = "arg_stof";
extern fn c_atol(s: const u8[:]) -> i64 = "arg_atol";
extern fn c_atof(s: const u8[:]) -> f64 = "arg_atof";
extern fn c_stoul(s: const u8[:], used: i64&) -> u64 = "arg_stoul";

fn stof(v: const u8[:]) -> f32 {
    var used = 0;
    let f = c_stof(v, used);
    if used == 0 { invalid("stof"); }
    if used < 0 { invalid("stof"); }
    return f;
}

fn stoul(v: const u8[:]) -> u64 {
    var used = 0;
    let n = c_stoul(v, used);
    if used <= 0 { invalid("stoul"); }
    return n;
}

fn is_finite(f: f32) -> bool { f == f && f - f == 0.0 }

extern fn c_stoull(s: const u8[:], used: i64&) -> u64 = "arg_stoull";
fn stoull(v: const u8[:]) -> u64 {
    var used = 0;
    let n = c_stoull(v, used);
    if used <= 0 { invalid("stoull"); }
    return n;
}

// parse_cpu_range: lo-hi (either may be left out) added to p's mask
fn parse_cpu_range(range: const u8[:], p: llama::CpuParams&) -> bool {
    fn err(msg: const u8[:]) { write_stderr(str("cmn  parse_cpu_ra: ", msg)); }
    let dash = find(range, "-");
    if dash < 0 {
        err("Format of CPU range is invalid! Expected [<start>]-[<end>].\n");
        return false;
    }
    var start: u64 = 0;
    if dash > 0 {
        start = stoull(range[..dash]);
        if start >= cpu::MAX_N_THREADS as u64 { err("Start index out of bounds!\n"); return false; }
    }
    var end = (cpu::MAX_N_THREADS - 1) as u64;
    if dash != range.len - 1 {
        end = stoull(range[dash + 1..]);
        if end >= cpu::MAX_N_THREADS as u64 { err("End index out of bounds!\n"); return false; }
    }
    let lo = start as! i64;
    let hi = end as! i64;
    for i in lo..hi + 1 { p.mask[i] = 1; }
    return true;
}


// read_file, as a handler reads it.
// On Windows the std::ifstream of a handler reads in text mode: each \r\n
// as \n, and nothing from the first Ctrl+Z (0x1A) on.
fn read_into(path: const u8[:], out: u8[>..]&) {
    out.clear();
    if !read_file(path, out) { runtime(str("error: failed to open file '", path, "'\n")); }
    guard DIR_SEP == '\\' else { return; }
    var n = 0;
    var i = 0;
    while i < out.len {
        let c = out[i];
        if c == 0x1A { break; }
        if c == '\r' && i + 1 < out.len && out[i + 1] == '\n' { i++; continue; }
        out[n] = c;
        n++;
        i++;
    }
    out.resize(n, 0);
}

// parse_csv_row: comma-separated fields, a quoted one keeping its commas,
// "" in it a quote; each appended to out with a NUL.
fn add_csv_row(v: const u8[:], out: u8[>..]&, skip_empty: bool) {
    var field: u8[>..] = [];
    var in_quotes = false;
    var i = 0;
    while i < v.len {
        let c = v[i];
        if c == '"' {
            if in_quotes && i + 1 < v.len && v[i + 1] == '"' { field.push('"'); i++; }
            else { in_quotes = !in_quotes; }
        } else if c == ',' && !in_quotes {
            if !skip_empty || field.len > 0 { out.append(field); out.push(0); }
            field.clear();
        } else {
            field.push(c);
        }
        i++;
    }
    if !skip_empty || field.len > 0 { out.append(field); out.push(0); }
}

fn strip(s: const u8[:]) -> const u8[:] {
    var a = 0;
    var b = s.len;
    while a < b && ascii::is_space(s[a]) { a++; }
    while b > a && ascii::is_space(s[b - 1]) { b--; }
    return s[a..b];
}

// model_alias and model_tags as a std::set: sorted, each once.
fn add_alias(a: const u8[:]) { set_insert(params.model_alias, a); }
fn set_insert(set: u8[>..]&, a: const u8[:]) {
    var names: u8[>..] = [];
    var placed = false;
    var start = 0;
    for c, k in set {
        if c != 0 { continue; }
        let n = set[start..k];
        if n == a { return; }
        if !placed && compare(a, n) < 0 { names.append(a); names.push(0); placed = true; }
        names.append(n);
        names.push(0);
        start = k + 1;
    }
    if !placed { names.append(a); names.push(0); }
    set.clear();
    set.append(names);
}

// -ot, -cmoe and -ncmoe with the CPU alone: the only buffer type is CPU,
// which the overrides already are; they check the names and warn with mmap,
// as llama.cpp does, and place nothing elsewhere. model::load reads them.
let FFN_EXPS_REGEX = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps";    // LLM_FFN_EXPS_REGEX

fn add_override(pattern: const u8[:]) {
    if model::cpu_overrides.len > 0 { model::cpu_overrides.push(','); }
    model::cpu_overrides.append(pattern);
}

var dry_cleared = false;

fn set_dry_breakers(v: const u8[:]) {
    if !dry_cleared { params.sampling.dry_breakers.clear(); dry_cleared = true; }
    if v == "none" { params.sampling.dry_breakers.clear(); return; }
    if params.sampling.dry_breakers.len + v.len + 1 > params.sampling.dry_breakers.cap {
        invalid("the DRY sequence breakers are too long");
    }
    params.sampling.dry_breakers.append(v);
    params.sampling.dry_breakers.push(0);
}

// The limits of the --spec-ngram-* options.
fn ngram_limit(n: i64, lo: i64, what: const u8[:]) -> i64 {
    if n < lo || n > 1024 { invalid(str("ngram ", what, " must be between ", lo, " and 1024 inclusive")); }
    return n;
}
fn ngram_hits(n: i64) -> i64 {
    if n < 1 { invalid("ngram min hits must be at least 1"); }
    return n as! u16;
}

// The handler of option o with its value: v for a string (and v2 for a
// second one), n for an integer, b for a positive or negated name.
fn apply(o: Opt, v: const u8[:], v2: const u8[:], n: i64, b: bool) {
    match o {
        Help => { params.usage = true; },
        Version => {
            write_stderr("version: 1.0.0-dev (build 0, commit goose)\nbuilt with Goose for this target\n");
            exit(0);
        },
        CompletionBash => { params.completion = true; },
        VerbosePrompt => { params.verbose_prompt = true; },
        DisplayPrompt => { params.display_prompt = b; },
        Color => {
            if is_truthy(v) { params.use_color = true; }
            else if is_falsey(v) { params.use_color = false; }
            else if is_autoy(v) { params.use_color = console::tty_can_use_colors(); }
            else { invalid(str("error: unknown value for --color: '", v, "'\n")); }
        },
        Threads => {
            params.n_threads = n;
            if params.n_threads <= 0 { params.n_threads = cpu_count(); }
        },
        ThreadsBatch => {
            params.n_threads_batch = n;
            if params.n_threads_batch <= 0 { params.n_threads_batch = cpu_count(); }
        },
        CpuMask => { if !cpu::parse_cpu_mask(v, params.cpu) { invalid("invalid cpumask"); } },
        CpuRange => { if !parse_cpu_range(v, params.cpu) { invalid("invalid range"); } },
        CpuStrict => { params.cpu.strict = stoul(v) != 0; },
        Prio => {
            if n < -1 || n > 3 { invalid("invalid value"); }
            params.cpu.prio = n as! i32;
        },
        Poll => { params.cpu.poll = (stoul(v) & 0xFFFFFFFF) as! u32; },
        CpuMaskBatch => { if !cpu::parse_cpu_mask(v, params.cpu_batch) { invalid("invalid cpumask"); } },
        CpuRangeBatch => { if !parse_cpu_range(v, params.cpu_batch) { invalid("invalid range"); } },
        CpuStrictBatch => { params.cpu_batch.strict = n != 0; },
        PrioBatch => {
            if n < 0 || n > 3 { invalid("invalid value"); }
            params.cpu_batch.prio = n as! i32;
        },
        PollBatch => { params.cpu_batch.poll = (n & 0xFFFFFFFF) as! u32; },
        SpecDraftCpuMask => { if !cpu::parse_cpu_mask(v, params.cpu_draft) { invalid("invalid cpumask"); } },
        SpecDraftCpuRange => { if !parse_cpu_range(v, params.cpu_draft) { invalid("invalid range"); } },
        SpecDraftCpuStrict => { params.cpu_draft.strict = n != 0; },
        SpecDraftPrio => {
            if n < 0 || n > 3 { invalid("invalid value"); }
            params.cpu_draft.prio = n as! i32;
        },
        SpecDraftPoll => { params.cpu_draft.poll = (n & 0xFFFFFFFF) as! u32; },
        SpecDraftCpuMaskBatch => { if !cpu::parse_cpu_mask(v, params.cpu_draft_batch) { invalid("invalid cpumask"); } },
        SpecDraftCpuStrictBatch => { params.cpu_draft_batch.strict = n != 0; },
        SpecDraftPrioBatch => {
            if n < 0 || n > 3 { invalid("invalid value"); }
            params.cpu_draft_batch.prio = n as! i32;
        },
        SpecDraftPollBatch => { params.cpu_draft_batch.poll = (n & 0xFFFFFFFF) as! u32; },
        Numa => {
            if v == "distribute" || v == "" { params.numa = 1; }
            else if v == "isolate" { params.numa = 2; }
            else if v == "numactl" { params.numa = 3; }
            else { invalid("invalid value"); }
        },
        CtxSize => {
            params.n_ctx = n;
            fit::ctx_flag(n);
        },
        Predict => { params.n_predict = n; },
        BatchSize => { params.n_batch = n; },
        UbatchSize => { params.n_ubatch = n; },
        Keep => { params.n_keep = n; },
        CtxCheckpoints => { params.n_ctx_checkpoints = n; },
        KvUnified => { params.kv_unified = b; },
        OpOffload => { params.no_op_offload = !b; },
        CacheRam => { params.cache_ram_mib = n; },
        SleepIdleSeconds => {
            if n == 0 || n < -1 { invalid("invalid value: cannot be 0 or less than -1"); }
            params.sleep_idle_seconds = n;
        },
        UiAgent => { write_stderr("DEPRECATED: --ui-agent is ignored, Llama Chat no longer needs it\n"); },
        ServiceSock => {
            guard v.len >= 5 && v[v.len - 5..] == ".sock" else { invalid("--service-sock path must end with .sock"); }
            invalid("not ported");
        },
        CacheDisk => {
            if !is_dir(v) { invalid(str("not a directory: ", v)); }
            params.cache_disk_path.clear();
            params.cache_disk_path.append(v);
        },
        CacheDiskMaxSize => {
            if n == 0 || n < -1 { invalid("cache-disk-max-size must be positive or -1 (no limit)"); }
            params.cache_disk_max_size_mib = n;
        },
        CacheDiskMinTokens => {
            if n < 0 { invalid("cache-disk-min-tokens must be non-negative"); }
            params.cache_disk_min_tokens = n;
        },
        CacheIdleSlots => { params.cache_idle_slots = b; },
        KvUnifiedPreempt => { params.kv_unified_preempt = b; },
        Warmup => { params.warmup = b; },
        ContextShift => { params.ctx_shift = b; },
        Chunks => { params.n_chunks = n; },
        FlashAttn => {
            if is_truthy(v) { params.flash_attn = FaType.Enabled; }
            else if is_falsey(v) { params.flash_attn = FaType.Disabled; }
            else if is_autoy(v) { params.flash_attn = FaType.Auto; }
            else { runtime(str("error: unknown value for --flash-attn: '", v, "'\n")); }
        },
        Prompt => { params.prompt.clear(); params.prompt.append(v); },
        SystemPrompt => { params.system_prompt.clear(); params.system_prompt.append(v); },
        ShowTimings => { params.show_timings = b; },
        File => {
            read_into(v, params.prompt);
            params.prompt_file.clear();
            params.prompt_file.append(v);
            if params.prompt.len > 0 && params.prompt[params.prompt.len - 1] == '\n' { params.prompt.resize(params.prompt.len - 1, 0); }
        },
        BinaryFile => {
            // read as it is (std::ios::binary), its size told on stderr
            params.prompt.clear();
            if !read_file(v, params.prompt) { runtime(str("error: failed to open file '", v, "'\n")); }
            params.prompt_file.clear();
            params.prompt_file.append(v);
            write_stderr(str("Read ", params.prompt.len, " bytes from binary file ", v, "\n"));
        },
        Escape => { params.escape = b; },
        ReversePrompt => { params.antiprompt.append(v); params.antiprompt.push(0); },
        Special => { params.special = true; },
        Conversation => { params.conversation_mode = if b { ConvMode.Enabled } else { ConvMode.Disabled }; },
        SingleTurn => { params.single_turn = true; },
        Interactive => { params.interactive = true; },
        InteractiveFirst => { params.interactive_first = true; },
        PromptCache => {
            params.path_prompt_cache.clear();
            params.path_prompt_cache.append(v);
        },
        PromptCacheAll => { params.prompt_cache_all = true; },
        PromptCacheRo => { params.prompt_cache_ro = true; },
        MultilineInput => { params.multiline_input = true; },
        InPrefixBos => { params.input_prefix_bos = true; params.enable_chat_template = false; },
        InPrefix => { params.input_prefix.clear(); params.input_prefix.append(v); params.enable_chat_template = false; },
        InSuffix => { params.input_suffix.clear(); params.input_suffix.append(v); params.enable_chat_template = false; },
        Samplers => { set_samplers(v); },
        SamplerSeq => { set_sampler_chars(v); },
        Seed => { params.sampling.seed = (stoul(v) & 0xFFFFFFFF) as! u32; },
        Temp => {
            params.sampling.temp = max(stof(v), 0.0);
            params.sampling.user_set |= sampler::USER_TEMP;
        },
        TopK => { params.sampling.top_k = n; params.sampling.user_set |= sampler::USER_TOP_K; },
        TopP => { params.sampling.top_p = stof(v); params.sampling.user_set |= sampler::USER_TOP_P; },
        MinP => { params.sampling.min_p = stof(v); params.sampling.user_set |= sampler::USER_MIN_P; },
        TopNsigma => { params.sampling.top_n_sigma = stof(v); },
        XtcProbability => { params.sampling.xtc_probability = stof(v); params.sampling.user_set |= sampler::USER_XTC_PROBABILITY; },
        XtcThreshold => { params.sampling.xtc_threshold = stof(v); params.sampling.user_set |= sampler::USER_XTC_THRESHOLD; },
        Typical => { params.sampling.typ_p = stof(v); },
        RepeatLastN => {
            if n < 0 { runtime(str("error: invalid repeat-last-n = ", n, "\n")); }
            params.sampling.penalty_last_n = n;
            params.sampling.user_set |= sampler::USER_PENALTY_LAST_N;
        },
        RepeatPenalty => {
            let f = stof(v);
            if !is_finite(f) || f <= 0.0 || !is_finite(1.0 / f) {
                runtime("error: repeat-penalty must be finite and greater than 0\n");
            }
            params.sampling.penalty_repeat = f;
            params.sampling.user_set |= sampler::USER_PENALTY_REPEAT;
        },
        PresencePenalty => {
            let f = stof(v);
            if !is_finite(f) { runtime("error: presence-penalty must be finite\n"); }
            params.sampling.penalty_present = f;
        },
        FrequencyPenalty => {
            let f = stof(v);
            if !is_finite(f) { runtime("error: frequency-penalty must be finite\n"); }
            params.sampling.penalty_freq = f;
        },
        DryMultiplier => { params.sampling.dry_multiplier = stof(v); },
        DryBase => {
            let f = stof(v);
            if f >= 1.0 { params.sampling.dry_base = f; }
        },
        DryAllowedLength => { params.sampling.dry_allowed_length = n; },
        DryPenaltyLastN => {
            if n < 0 { runtime(str("error: invalid dry-penalty-last-n = ", n, "\n")); }
            params.sampling.dry_penalty_last_n = n;
        },
        DrySequenceBreaker => { set_dry_breakers(v); },
        DynatempRange => { params.sampling.dynatemp_range = stof(v); },
        AdaptiveTarget => { params.sampling.adaptive_target = stof(v); },
        AdaptiveDecay => { params.sampling.adaptive_decay = stof(v); },
        DynatempExp => { params.sampling.dynatemp_exponent = stof(v); },
        Mirostat => { params.sampling.mirostat = n; params.sampling.user_set |= sampler::USER_MIROSTAT; },
        MirostatLr => { params.sampling.mirostat_eta = stof(v); params.sampling.user_set |= sampler::USER_MIROSTAT_ETA; },
        MirostatEnt => { params.sampling.mirostat_tau = stof(v); params.sampling.user_set |= sampler::USER_MIROSTAT_TAU; },
        IgnoreEos => { params.sampling.ignore_eos = true; },
        KlDivergence => { params.kl_divergence = true; },
        Hellaswag => { params.hellaswag = true; },
        HellaswagTasks => { params.hellaswag_tasks = n; },
        Winogrande => { params.winogrande = true; },
        WinograndeTasks => { params.winogrande_tasks = n; },
        MultipleChoice => { params.multiple_choice = true; },
        MultipleChoiceTasks => { params.multiple_choice_tasks = n; },
        PplStride => { params.ppl_stride = n; },
        PplOutputType => { params.ppl_output_type = n; },
        SaveAllLogits => { params.logits_file.clear(); params.logits_file.append(v); },
        OverrideKv => {
            var items: u8[>..] = [];
            add_csv_row(v, items, false);
            var start = 0;
            for ch, k in items {
                guard ch == 0 else { continue; }
                let item = items[start..k];
                if !parse_kv_override(item) { runtime(str("error: Invalid type for KV override: ", item, "\n")); }
                start = k + 1;
            }
        },
        SwaFull => { params.swa_full = true; },
        RopeScaling => {
            if v == "none" { params.rope.scaling = context::RopeScaling.None; }
            else if v == "linear" { params.rope.scaling = context::RopeScaling.Linear; }
            else if v == "yarn" { params.rope.scaling = context::RopeScaling.Yarn; }
            else { invalid("invalid value"); }
        },
        RopeScale => { params.rope.freq_scale = 1.0 / stof(v); },
        RopeFreqBase => { params.rope.freq_base = stof(v); },
        RopeFreqScale => { params.rope.freq_scale = stof(v); },
        YarnOrigCtx => { params.rope.orig_ctx = n; },
        YarnExtFactor => { params.rope.ext_factor = stof(v); },
        YarnAttnFactor => { params.rope.attn_factor = stof(v); },
        YarnBetaSlow => { params.rope.beta_slow = stof(v); },
        YarnBetaFast => { params.rope.beta_fast = stof(v); },
        LogitBias => { logit_bias(v); },
        Grammar => { params.grammar.clear(); params.grammar.append(v); user_grammar(); },
        GrammarFile => { read_into(v, params.grammar); user_grammar(); },
        JsonSchema => { schema_grammar(v); },
        JsonSchemaFile => {
            var schema: u8[>..] = [];
            read_into(v, schema);
            schema_grammar(schema);
        },
        GrpAttnN => { params.grp_attn_n = n; },
        GrpAttnW => { params.grp_attn_w = n; },
        Repack => { model::repack = b; },
        Parallel => {
            if n == 0 { invalid("error: invalid value for n_parallel\n"); }
            params.n_parallel = n;
        },
        Parallel2 => { params.n_parallel = n; },
        Sequences => { params.n_sequences = n; },
        ContBatching => { params.cont_batching = b; },
        Mmproj => { params.mmproj_path.clear(); params.mmproj_path.append(v); },
        MmprojAuto => { params.no_mmproj = !b; },
        MmprojOffload => { params.mmproj_use_gpu = b; },
        Image => { add_csv_row(v, params.image, false); },
        LoadMode => {
            model::load_mode =
                if v == "auto" { model::LoadMode.Auto }
                else if v == "none" { model::LoadMode.None }
                else if v == "mmap" { model::LoadMode.Mmap }
                else if v == "mlock" { model::LoadMode.Mlock }
                else if v == "mmap+mlock" { model::LoadMode.MmapMlock }
                else if v == "dio" { model::LoadMode.Dio }
                else { invalid("invalid value"); model::LoadMode.Auto };
        },
        LazyMode => {
            model::lazy_mode =
                if v == "on" { model::LazyMode.On }
                else if v == "auto" { model::LazyMode.Auto }
                else if v == "off" { model::LazyMode.Off }
                else { invalid("invalid value"); model::LazyMode.Auto };
        },
        OverrideTensor => {
            // parse_tensor_buffer_overrides: <pattern>=<buffer type>, comma-separated
            each_split(v, ',') {
                let pattern, buft, found = split_once(it, '=');
                if !found { invalid("invalid value"); }
                if buft != "CPU" {
                    write_stdout("Available buffer types:\n  CPU\n");
                    invalid("unknown buffer type");
                }
                add_override(pattern);
            };
        },
        CpuMoe => { add_override(FFN_EXPS_REGEX); },
        NCpuMoe => {
            // llm_add_n_cpu_ffn_overrides: the experts of layers 0 to n - 1
            if n < 0 { invalid("invalid value"); }
            for i in n { add_override(str("blk\\.", i,FFN_EXPS_REGEX)); }
        },
        GpuLayers => {
            if v == "auto" { params.n_gpu_layers = -1; }
            else if v == "all" { params.n_gpu_layers = -2; }
            else { params.n_gpu_layers = stoi(v); }
            if !supports_gpu_offload() {
                write_stderr("warning: no usable GPU found, --gpu-layers option will be ignored\n");
                write_stderr("warning: one possible reason is that llama.cpp was compiled without GPU support\n");
                write_stderr("warning: consult docs/build.md for compilation instructions\n");
            }
        },
        Fit => {
            if is_truthy(v) { fit::enabled = true; }
            else if is_falsey(v) { fit::enabled = false; }
            else { runtime(str("error: unknown value for --fit: '", v, "'\n")); }
        },
        FitPrint => {
            if is_truthy(v) { fit::print = true; }
            else if is_falsey(v) { fit::print = false; }
            else { runtime(str("error: unknown value for --fit-print: '", v, "'\n")); }
        },
        FitTarget => { fit_target(v); },
        FitCtx => { fit::min_ctx = n; },
        Alias => {
            each_split(v, ',') {
                let a = strip(it);
                if a.len > 0 { add_alias(a); }
            };
        },
        Tags => {
            each_split(v, ',') {
                let t = strip(it);
                if t.len > 0 { set_insert(params.model_tags, t); }
            };
        },
        Model => { params.model_path.clear(); params.model_path.append(v); },
        HfRepo => { download::hf_repo.clear(); download::hf_repo.append(v); },
        HfFile => { download::hf_file.clear(); download::hf_file.append(v); },
        HfToken => { download::hf_token.clear(); download::hf_token.append(v); },
        Junk => { params.n_junk = n; },
        Ids => { params.tokenize_ids = true; },
        Stdin => { params.tokenize_stdin = true; },
        NoBos => { params.tokenize_no_bos = true; },
        NoParseSpecial => { params.parse_special = false; },
        ShowCount => { params.tokenize_show_count = true; },
        Pps => { params.is_pp_shared = true; },
        Tgs => { params.is_tg_separate = true; },
        Check => { params.check = true; },
        Npp => { split_ints(v, params.n_pp); },
        Ntg => { split_ints(v, params.n_tg); },
        Npl => { split_ints(v, params.n_pl); },
        BenchOutputFormat => {
            if v == "jsonl" { params.batched_bench_output_jsonl = true; }
            else if v == "md" { params.batched_bench_output_jsonl = false; }
            else { invalid("invalid value"); }
        },
        ServerBase => { params.server_base.clear(); params.server_base.append(v); },
        Output => { params.out_file.clear(); params.out_file.append(v); },
        // the server's /tts is not ported
        TtsLang => {
            if ex_cur != Example.Tts { invalid("not ported"); }
            params.tts_lang.clear();
            params.tts_lang.append(v);
        },
        TtsVoice => {
            if ex_cur != Example.Tts { invalid("not ported"); }
            params.tts_voice.clear();
            params.tts_voice.append(v);
        },
        TtsSpeakerFile => { params.tts_speaker_file.clear(); params.tts_speaker_file.append(v); },
        TtsSpeakerText => { params.tts_speaker_text.clear(); params.tts_speaker_text.append(v); },
        DiffusionSteps => { params.diffusion_steps = n; },
        DiffusionVisual => { params.diffusion_visual = true; },
        DiffusionEps => { params.diffusion_eps = stof(v); },
        DiffusionAlgorithm => { params.diffusion_algorithm = n; },
        DiffusionAlgTemp => { params.diffusion_alg_temp = stof(v); },
        DiffusionBlockLength => { params.diffusion_block_length = n; },
        DiffusionCfgScale => { params.diffusion_cfg_scale = stof(v); },
        DiffusionAddGumbelNoise => { params.diffusion_add_gumbel_noise = stof(v) != 0.0; },
        OutputFrequency => { params.n_out_freq = n; },
        ImatOutputFormat => {
            if v == "gguf" { params.imat_dat = -1; }
            else if v == "dat" { params.imat_dat = 1; }
            else { invalid("invalid output format"); }
        },
        SaveFrequency => { params.n_save_freq = n; },
        ProcessOutput => { params.process_output = true; },
        Nextn => { params.load_mtp = true; },
        Ppl => { params.compute_ppl = b; },
        FromChunk => { params.i_chunk = n; },
        ShowStatistics => { params.show_statistics = true; },
        ParseSpecial => { params.parse_special = true; },
        // the LoRA adapters: every program takes them, those that call common_init_from_params
        // apply them; the verbosity only in export-lora and fit-params so far
        Lora => {
            var items: u8[>..] = [];
            add_csv_row(v, items, false);
            var start = 0;
            for ch, k in items {
                if ch != 0 { continue; }
                params.lora_paths.append(items[start..k]);
                params.lora_paths.push(0);
                params.lora_scales.push(1.0);
                start = k + 1;
            }
        },
        LoraInitWithoutApply => { params.lora_init_without_apply = true; },
        LoraScaled => {
            var items: u8[>..] = [];
            add_csv_row(v, items, false);
            var start = 0;
            for ch, k in items {
                if ch != 0 { continue; }
                // string_split<std::string>(item, ':'): every ':' splits, empty parts kept
                let item = items[start..k];
                start = k + 1;
                var n_parts = 1;
                var colon = -1;
                for c, j in item { if c == ':' { n_parts++; colon = j; } }
                if n_parts != 2 { invalid("lora-scaled format: FNAME:SCALE"); }
                let scale = stof(item[colon + 1..]);
                params.lora_paths.append(item[..colon]);
                params.lora_paths.push(0);
                params.lora_scales.push(scale);
            }
        },
        // the control vectors: every program takes them, those that call
        // common_init_from_params apply them
        ControlVector => {
            var items: u8[>..] = [];
            add_csv_row(v, items, false);
            var start = 0;
            for ch, k in items {
                if ch != 0 { continue; }
                params.control_vectors.append(items[start..k]);
                params.control_vectors.push(0);
                params.control_strengths.push(1.0);
                start = k + 1;
            }
        },
        ControlVectorScaled => {
            var items: u8[>..] = [];
            add_csv_row(v, items, false);
            var start = 0;
            for ch, k in items {
                if ch != 0 { continue; }
                let item = items[start..k];
                start = k + 1;
                var n_parts = 1;
                var colon = -1;
                for c, j in item { if c == ':' { n_parts++; colon = j; } }
                if n_parts != 2 { invalid("control-vector-scaled format: FNAME:SCALE"); }
                let scale = stof(item[colon + 1..]);
                params.control_vectors.append(item[..colon]);
                params.control_vectors.push(0);
                params.control_strengths.push(scale);
            }
        },
        ControlVectorLayerRange => {
            params.control_vector_layer_start = stoi(v);
            params.control_vector_layer_end = stoi(v2);
        },
        PositiveFile => { params.cvector_positive_file.clear(); params.cvector_positive_file.append(v); },
        NegativeFile => { params.cvector_negative_file.clear(); params.cvector_negative_file.append(v); },
        PcaBatch => { params.n_pca_batch = n; },
        PcaIter => { params.n_pca_iterations = n; },
        Method => {
            if v == "pca" { params.cvector_mean = false; }
            else if v == "mean" { params.cvector_mean = true; }
            else { invalid("invalid value"); }
        },
        // and fit-params' trace (-lv 4): the debug logs of -lv 5 and -v are not ported
        Verbose => {
            if ex_cur != Example.ExportLora && ex_cur != Example.FitParams { invalid("not ported"); }
            params.verbosity = 2147483647;
            fit::trace = true;
        },
        Verbosity => {
            if ex_cur != Example.ExportLora && ex_cur != Example.FitParams { invalid("not ported"); }
            params.verbosity = n;
            fit::trace = n >= 4;
        },
        InFile => {
            var items: u8[>..] = [];
            add_csv_row(v, items, false);
            var start = 0;
            for ch, k in items {
                if ch != 0 { continue; }
                let item = items[start..k];
                if !file_exists(item) { runtime(str("error: failed to open file '", item, "'\n")); }
                params.in_files.append(item);
                params.in_files.push(0);
                start = k + 1;
            }
        },
        Host => {
            var hosts: u8[>..] = [];
            add_csv_row(v, hosts, false);
            params.hostname.clear();
            var start = 0;
            for c, k in hosts {
                if c != 0 { continue; }
                let one = strip(hosts[start..k]);
                if one.len > 0 {
                    if params.hostname.len > 0 { params.hostname.push(','); }
                    params.hostname.append(one);
                }
                start = k + 1;
            }
            if params.hostname.len == 0 { invalid("--host requires at least one address"); }
        },
        Port => { params.port = n; },
        Path => { params.public_path.clear(); params.public_path.append(v); },
        ChatTemplateKwargs => {
            jdoc::reset();
            let e = jdoc::parse_error_of(v);
            if e.len > 0 { invalid(e); }
            let o = jdoc::parse(v);
            if jdoc::is_obj(o) {
                for j in jdoc::len(o) {
                    let key = jdoc::key(o, j);
                    if key == "enable_thinking" {
                        write_stderr("Setting 'enable_thinking' via --chat-template-kwargs is deprecated. Use --reasoning on / --reasoning off instead.\n");
                    }
                    if key == "preserve_reasoning" {
                        write_stderr("Setting 'preserve_reasoning' via --chat-template-kwargs is deprecated. Use --reasoning-preserve / --no-reasoning-preserve instead.\n");
                    }
                    var value: u8[>..] = [];
                    jdoc::dump(value, jdoc::at(o, j));
                    kwarg_set(key, value);
                }
            }
        },
        ReasoningEffort => {
            if v == "default" { kwarg_erase("reasoning_effort"); }
            else { var value: u8[>..] = []; jdoc::put_str(value, v); kwarg_set("reasoning_effort", value); }
        },
        SkipChatParsing => { params.force_pure_content_parser = b; },
        ReasoningPreserve => {
            kwarg_set("preserve_reasoning", if b { "true" } else { "false" });
            params.preserve_reasoning_specified = true;
        },
        CorsOrigins => { params.cors_origins.clear(); params.cors_origins.append(v); params.cors_origins_explicit = true; },
        CorsMethods => { params.cors_methods.clear(); params.cors_methods.append(v); },
        CorsHeaders => { params.cors_headers.clear(); params.cors_headers.append(v); },
        CorsCredentials => { params.cors_credentials = b; },
        Ui => { params.webui = b; },
        ApiKey => { add_csv_row(v, params.api_keys, true); },
        ApiKeyFile => {
            // one a line, those starting with a hash comments
            var text: u8[>..] = [];
            read_into(v, text);
            each_split(text, '\n') { if it.len > 0 && it[0] != '#' { params.api_keys.append(it); params.api_keys.push(0); } };
        },
        SlotPromptSimilarity => { params.slot_prompt_similarity = stof(v); },
        CachePrompt => { params.cache_prompt = b; },
        KvUnifiedPerSlot => { params.kv_unified_per_slot = n; },
        CacheReuse => { params.n_cache_reuse = n; },
        CacheTypeK => { params.cache_type_k = kv_cache_type_from_str(v); },
        CacheTypeV => { params.cache_type_v = kv_cache_type_from_str(v); },
        Timeout => { params.timeout_read = n; params.timeout_write = n; },
        ThreadsHttp => { params.n_threads_http = n; },
        ApiPrefix => { params.api_prefix.clear(); params.api_prefix.append(v); },
        CheckpointMinStep => {
            if n < 0 { invalid("checkpoint-min-step must be non-negative"); }
            params.checkpoint_min_step = n;
        },
        Metrics => { params.endpoint_metrics = true; },
        Props => { params.endpoint_props = true; },
        Slots => { params.endpoint_slots = b; },
        MediaPath => {
            params.media_path.clear();
            params.media_path.append(v);
            if !is_dir(params.media_path) { invalid(str("not a directory: ", v)); }
            if params.media_path.len > 0 && params.media_path[params.media_path.len - 1] != DIR_SEP { params.media_path.push(DIR_SEP); }
        },
        MediaAllowPrivateUrls => { params.media_allow_private_urls = true; },
        SlotSavePath => {
            params.slot_save_path.clear();
            params.slot_save_path.append(v);
            if !is_dir(params.slot_save_path) { invalid(str("not a directory: ", v)); }
            if params.slot_save_path.len > 0 && params.slot_save_path[params.slot_save_path.len - 1] != DIR_SEP { params.slot_save_path.push(DIR_SEP); }
        },
        Jinja => { params.use_jinja = b; },
        ReasoningFormat => {
            if v == "none" { params.reasoning_format = ReasonFmt.None; }
            else if v == "auto" { params.reasoning_format = ReasonFmt.Auto; }
            else if v == "deepseek" { params.reasoning_format = ReasonFmt.Deepseek; }
            else if v == "deepseek-legacy" { params.reasoning_format = ReasonFmt.DeepseekLegacy; }
            else { runtime(str("Unknown reasoning format: ", v)); }
        },
        Reasoning => {
            if is_truthy(v) { params.enable_reasoning = 1; kwarg_set("enable_thinking", "true"); }
            else if is_falsey(v) { params.enable_reasoning = 0; kwarg_set("enable_thinking", "false"); }
            else if is_autoy(v) { params.enable_reasoning = -1; }
            else { invalid(str("error: unknown value for --reasoning: '", v, "'\n")); }
        },
        ReasoningBudget => {
            if n < -1 { invalid("invalid value"); }
            params.reasoning_budget = n;
        },
        SpmInfill => { params.spm_infill = true; },
        Embedding => { params.embedding = true; },
        Rerank => {
            params.embedding = true;
            params.pooling_type = 4;
        },
        Pooling => {
            if v == "none" { params.pooling_type = 0; }
            else if v == "mean" { params.pooling_type = 1; }
            else if v == "cls" { params.pooling_type = 2; }
            else if v == "last" { params.pooling_type = 3; }
            else if v == "rank" { params.pooling_type = 4; }
            else { invalid("invalid value"); }
        },
        Attention => {
            if v == "causal" { params.attention_type = 0; }
            else if v == "non-causal" { params.attention_type = 1; }
            else { invalid("invalid value"); }
        },
        EmbdNormalize => { params.embd_normalize = n; },
        EmbdOutputFormat => { params.embd_out.clear(); params.embd_out.append(v); },
        EmbdSeparator => { params.embd_sep.clear(); params.embd_sep.append(v); },
        ClsSeparator => { params.cls_sep.clear(); params.cls_sep.append(v); },
        ReasoningBudgetMessage => { params.reasoning_budget_message.clear(); params.reasoning_budget_message.append(v); },
        ChatTemplate => { params.chat_template.clear(); params.chat_template.append(v); },
        ChatTemplateFile => { read_into(v, params.chat_template); },
        PrefillAssistant => { params.prefill_assistant = b; },
        ChatInputSpecial => { params.chat_input_special = b; },
        Offline => { download::offline = true; },
        ListDevices => { print_devices(); exit(0); },
        Device => {
            // parse_device_list: none (the CPU alone), or devices by name; the
            // port offloads to one, the GPU it picks (model::gpu_device)
            if v == "none" {
                model::use_gpu = false;
            } else {
                var n = 0;
                var name: u8[>..] = [];
                each_split(v, ',') {
                    var found = -1;
                    for i in ggml::dev_count() {
                        let dev = ggml::dev_get(i);
                        name.clear();
                        ffi::cstr(ggml::dev_name(dev), name);
                        if name == it && ggml::dev_type(dev) != ggml::DEV_TYPE_CPU { found = i; }
                    }
                    if found < 0 { invalid(str("invalid device: ", it)); }
                    if found != model::gpu_device() { invalid("not ported"); }
                    n++;
                };
                if n > 1 { invalid("not ported"); }
            }
        },
        // speculative decoding, in the server alone
        SpecType => {
            if ex_cur != Example.Server { invalid("not ported"); }
            var types: speculative::Type[>..] = [];
            var none = false;
            each_split(v, ',') { name =>
                // none is alone, whatever comes with it
                if !none {
                    let t, ok = speculative::type_from_name(name);
                    if !ok { invalid(str("unknown speculative type: ", name)); }
                    if t == speculative::Type.None { none = true; types.clear(); }
                    else if !speculative::is_ported(t) { invalid("not ported"); }
                    types.push(t);
                }
            };
            spec.types.append(types);
        },
        SpecDraftModel => { if ex_cur != Example.Server { invalid("not ported"); } spec.draft_model.clear(); spec.draft_model.append(v); },
        SpecDraftNMax => { if n < 0 { invalid("invalid value"); } spec.draft_n_max = n; },
        SpecDraftNMin => { spec.draft_n_min = n; },
        SpecDraftPMin => { spec.draft_p_min = stof(v); },
        SpecDraftNUbatch => { if n < 0 { invalid("invalid value"); } spec.draft_n_ubatch = n; },
        SpecDraftThreads => {
            spec.draft_threads = n;
            if spec.draft_threads <= 0 { spec.draft_threads = cpu_count(); }
        },
        SpecDraftThreadsBatch => {
            spec.draft_threads_batch = n;
            if spec.draft_threads_batch <= 0 { spec.draft_threads_batch = cpu_count(); }
        },
        SpecDraftNgl => {
            if v == "auto" { spec.draft_ngl = -1; }
            else if v == "all" { spec.draft_ngl = -2; }
            else { spec.draft_ngl = stoi(v); }
            if !supports_gpu_offload() {
                write_stderr("warning: no usable GPU found, --gpu-layers-draft option will be ignored\n");
                write_stderr("warning: one possible reason is that llama.cpp was compiled without GPU support\n");
                write_stderr("warning: consult docs/build.md for compilation instructions\n");
            }
        },
        LookupCacheStatic => { spec.lookup_static.clear(); spec.lookup_static.append(v); },
        LookupCacheDynamic => { spec.lookup_dynamic.clear(); spec.lookup_dynamic.append(v); },
        SpecNgramModNMin => { spec.mod_min = ngram_limit(n, 0, "n-min"); },
        SpecNgramModNMax => { spec.mod_max = ngram_limit(n, 0, "n-max"); },
        SpecNgramModNMatch => { spec.mod_match = ngram_limit(n, 1, "size N"); },
        SpecNgramSimpleSizeN => { spec.simple.n = ngram_limit(n, 1, "size N"); },
        SpecNgramSimpleSizeM => { spec.simple.m = ngram_limit(n, 1, "size M"); },
        SpecNgramSimpleMinHits => { spec.simple.min_hits = ngram_hits(n); },
        SpecNgramMapKSizeN => { spec.map_k.n = ngram_limit(n, 1, "size N"); },
        SpecNgramMapKSizeM => { spec.map_k.m = ngram_limit(n, 1, "size M"); },
        SpecNgramMapKMinHits => { spec.map_k.min_hits = ngram_hits(n); },
        SpecNgramMapK4vSizeN => { spec.map_k4v.n = ngram_limit(n, 1, "size N"); },
        SpecNgramMapK4vSizeM => { spec.map_k4v.m = ngram_limit(n, 1, "size M"); },
        SpecNgramMapK4vMinHits => { spec.map_k4v.min_hits = ngram_hits(n); },
        Draft => { invalid("the argument has been removed. use --spec-draft-n-max or --spec-ngram-mod-n-max"); },
        DraftMin => { invalid("the argument has been removed. use --spec-draft-n-min or --spec-ngram-mod-n-min"); },
        SpecNgramSizeN => { invalid("the argument has been removed. use the respective --spec-ngram-*-size-n"); },
        SpecNgramSizeM => { invalid("the argument has been removed. use the respective --spec-ngram-*-size-m"); },
        SpecNgramMinHits => { invalid("the argument has been removed. use the respective --spec-ngram-*-min-hits"); },
        ModelsDir => { params.models_dir.clear(); params.models_dir.append(v); },
        LogColors => {
            if is_truthy(v) { params.log_colors = 1; }
            else if is_falsey(v) { params.log_colors = 0; }
            else if is_autoy(v) { params.log_colors = -1; }
            else { invalid(str("error: unknown value for --log-colors: '", v, "'\n")); }
        },
        ModelsPreset => { params.models_preset.clear(); params.models_preset.append(v); },
        ModelsMax => { params.models_max = n; },
        ModelsMemoryMargin => { params.models_memory_margin = n; },
        ModelsAutoload => { params.models_autoload = b; },
        _ => { invalid("not ported"); },
    }
}

extern fn c_dir_sep() -> i64 = "arg_dir_sep";
extern fn cpu_count() -> i64 = "arg_hardware_concurrency";
let DIR_SEP: u8 = c_dir_sep() as! u8;

fn schema_grammar(schema: const u8[:]) {
    var g: u8[>..] = [];
    if !json_schema::to_grammar(schema, g) { invalid(json_schema::err); }
    params.grammar.clear();
    params.grammar.append(g);
    params.grammar_type = GrammarType.OutputFormat;
    params.json_schema.clear();
    params.json_schema.append(schema);
}

// -l TOKEN_ID(+/-)BIAS, read as a stringstream does: an int (blanks before it), a
// character that must be the sign, the rest by std::stof
fn logit_bias(v: const u8[:]) {
    var i = 0;
    while i < v.len && ascii::is_space(v[i]) { i += 1; }
    let neg = i < v.len && v[i] == '-';
    if i < v.len && (v[i] == '+' || v[i] == '-') { i += 1; }
    let d0 = i;
    var key: i64 = 0;
    while i < v.len && v[i] >= '0' && v[i] <= '9' && key <= 2147483648 { key = key * 10 + (v[i] - '0'); i += 1; }
    if neg { key = -key; }
    guard i > d0 && key >= -2147483648 && key <= 2147483647 else { invalid("invalid input format"); }
    while i < v.len && ascii::is_space(v[i]) { i += 1; }
    guard i + 1 < v.len && (v[i] == '+' || v[i] == '-') else { invalid("invalid input format"); }
    let sign = v[i];
    var used = 0;
    let f = c_stof(v[i + 1..], used);
    guard used > 0 else { invalid("invalid input format"); }
    let bias = f * (if sign == '-' { -1.0 } else { 1.0 });
    guard params.sampling.logit_bias.len < params.sampling.logit_bias.cap else { abort("more than 1024 logit biases: not supported"); }
    params.sampling.logit_bias.push(sampler::Bias { token: key as i32, bias: bias });
}

// string_parse_kv_override: KEY=TYPE:VALUE, the key under 128 bytes, int (atol), float
// (atof), bool (true or false) or str (under 128 bytes); false, with its error, if not
fn parse_kv_override(data: const u8[:]) -> bool {
    fn err(what: const u8[:], tail: const u8[:] = "") -> bool {
        write_stderr(str("cmn  string_parse: string_parse_kv_override: ", what, " '", data, "'", tail, "\n"));
        return false;
    }
    var eq = -1;
    for c, i in data { if c == '=' { eq = i; break; } }
    guard eq >= 0 && eq < 128 else { return err("malformed KV override"); }
    var o = vocab::KvOverride { tag: vocab::KvType.Int, .. };
    o.key.append(data[..eq]);
    let rest = data[eq + 1..];
    fn after(prefix: const u8[:]) -> bool { rest.len >= prefix.len && rest[..prefix.len] == prefix }
    if after("int:") {
        o.i = c_atol(rest[4..]);
    } else if after("float:") {
        o.tag = vocab::KvType.Float;
        o.f = c_atof(rest[6..]);
    } else if after("bool:") {
        o.tag = vocab::KvType.Bool;
        let b = rest[5..];
        if b == "true" { o.b = true; }
        else if b == "false" { o.b = false; }
        else { return err("invalid boolean value for KV override"); }
    } else if after("str:") {
        o.tag = vocab::KvType.Str;
        guard rest.len - 4 <= 127 else { return err("malformed KV override", ", value cannot exceed 127 chars"); }
        o.s.append(rest[4..]);
    } else {
        return err("invalid type for KV override");
    }
    vocab::kv_overrides.push(o);
    return true;
}

fn user_grammar() {
    params.grammar_type = GrammarType.User;
    params.json_schema.clear();
}

// -fitt: MiB per device, split at , and /; the first is the host's.
fn fit_target(v: const u8[:]) {
    var n_parts = 0;
    var first = -1;
    var start = 0;
    var i = 0;
    while i <= v.len {
        if i == v.len || v[i] == ',' || v[i] == '/' {
            if i > start || i == v.len {
                if first < 0 { first = start; }
                n_parts += 1;
            }
            while i < v.len && (v[i] == ',' || v[i] == '/') { i++; }
            start = i;
            if i == v.len { break; }
            continue;
        }
        i++;
    }
    var end = first;
    while end < v.len && v[end] != ',' && v[end] != '/' { end++; }
    let mib = stoul(v[first..end]);
    fit::target_mib = mib as i64;
}

// The tool's usage after llama.cpp's sections (the print_usage callback).
var usage_text: u8[>..] = [];

// common_params_parse: false after printing why the arguments are invalid.
// Before calling it a program may change params' defaults, which -h shows.
// common_params_parser_init: the options of a program, without parsing
fn init_options(ex: Example) {
    ex_cur = ex;
    text.clear();
    opts.clear();
    add_options(ex);
}

fn parse(args: const u8[:][>..]&, ex: Example) -> bool {
    // common_init: ggml's messages as common_log shows them, before the
    // options (-ngl asks for the devices), and each as it comes
    llama::stderr_unbuffered();
    llama::set_quiet(if llama::quiet { 1 } else { 0 });
    // per-example defaults
    match ex {
        Completion => { params.use_jinja = false; },
        Mtmd => { params.use_jinja = false; params.sampling.temp = 0.2; },
        Server => { params.n_parallel = -1; },
        Tokenize => { params.parse_special = true; },
        Results => { params.escape = false; },
        Tts => {
            params.out_file.clear();
            params.out_file.append("output.wav");
            params.sampling.penalty_repeat = 1.05;
            params.sampling.penalty_last_n = -1;
        },
        _ => {},
    }
    params.use_color = console::tty_can_use_colors();
    init_options(ex);

    var failed = false;
    var exit_code = 0;
    fn body() { parse_ex(args, ex); }
    exception::try<Fail>(body) { f =>
        write_stderr(str(err, "\n"));
        if f.runtime { exit_code = 1; } else { failed = true; }
    };
    if exit_code != 0 { exit(exit_code); }
    if failed { return false; }
    if params.usage {
        var out: u8[>..] = [];
        print_usage(ex, out);
        write_stdout(out);
        write_stdout(usage_text);
        exit(0);
    }
    if params.completion {
        var out: u8[>..] = [];
        print_completion(ex, out);
        write_stdout(out);
        exit(0);
    }
    // llama_numa_init, by the programs that call it after parsing their options
    let numa_init = match ex { Bench, Cli, Completion, CvectorGenerator, FitParams, Imatrix, Perplexity, Results, Server, Tts => true, _ => false };
    if numa_init && params.numa != 0 { llama::numa_init(params.numa); }
    return true;
}

fn find_opt(name: const u8[:]) -> i64, bool {
    for o, k in opts {
        if has_name(get(o.args), name) { return k, true; }
        if has_name(get(o.neg), name) { return k, false; }
    }
    return -1, false;
}

fn has_name(names: const u8[:], name: const u8[:]) -> bool {
    var found = false;
    each_split(names, ' ') { if it == name { found = true; } };
    return found;
}

// The option's environment variable (or its LLAMA_ARG_NO_ one, for an option
// with negated names, which gives "0") into out: whether it is set.
fn env_value(o: Arg, out: u8[>..]&) -> bool {
    guard o.env.len > 0 else { return false; }
    let name = get(o.env);
    if o.neg.len > 0 && starts_with(name, "LLAMA_ARG_") {
        var neg = str("LLAMA_ARG_NO_", name["LLAMA_ARG_".len..]);
        var tmp: u8[>..] = [];
        if env(neg, tmp) { out.clear(); out.append("0"); return true; }
    }
    out.clear();
    return env(name, out);
}

fn parse_ex(args: const u8[:][>..]&, ex: Example) {
    // environment variables
    for k in opts.len {
        var value: u8[>..] = [];
        guard env_value(opts[k], value) else { continue; }
        let o = opts[k];
        fn from_env() {
            match o.kind {
                Void => { if is_truthy(value) { apply(o.id, "", "", 0, true); } },
                Int => { apply(o.id, "", "", stoi(value), true); },
                Bool => { apply(o.id, "", "", 0, parse_bool_value(value)); },
                Str => { apply(o.id, value, "", 0, true); },
                _ => {},
            }
        }
        exception::try<Fail>(from_env) { f =>
            invalid(str("error while handling environment variable \"", get(o.env), "\": ", err, "\n\n"));
        };
    }

    // the command line
    var seen: u8[>..] = [];
    var i = 1;
    while i < args.len {
        var a = str(args[i]);
        if starts_with(a, "--") { for k in a.len { if a[k] == '_' { a[k] = '-'; } } }
        let k, positive = find_opt(a);
        if k < 0 { invalid(str("error: invalid argument: ", a)); }
        var dup = false;
        each_split(seen, 0) { if it == a { dup = true; } };
        if dup {
            if a != "--spec-type" {
                write_stderr(str("DEPRECATED: argument '", a, "' specified multiple times, use comma-separated values instead (only last value will be used)\n"));
            }
        } else {
            seen.append(a);
            seen.push(0);
        }
        let o = opts[k];
        var tmp: u8[>..] = [];
        if env_value(o, tmp) {
            write_stderr(str("warn: ", get(o.env), " environment variable is set, but will be overwritten by command line argument ", a, "\n"));
        }
        fn handle() {
            match o.kind {
                Void => { apply(o.id, "", "", 0, true); },
                Bool => { apply(o.id, "", "", 0, positive); },
                Int => {
                    if i + 1 >= args.len { invalid("expected value for argument"); }
                    i += 1;
                    apply(o.id, "", "", stoi(args[i]), true);
                },
                Str => {
                    if i + 1 >= args.len { invalid("expected value for argument"); }
                    i += 1;
                    apply(o.id, args[i], "", 0, true);
                },
                StrStr => {
                    if i + 1 >= args.len { invalid("expected value for argument"); }
                    i += 1;
                    if i + 1 >= args.len { invalid("expected value for argument"); }
                    i += 1;
                    apply(o.id, args[i - 1], args[i], 0, true);
                },
            }
        }
        exception::try<Fail>(handle) { f =>
            var usage: u8[>..] = [];
            to_string(o, usage);
            invalid(str("error while handling argument \"", a, "\": ", err, "\n\nusage:\n", usage, "\n\nto show complete usage, run with -h"));
        };
        i += 1;
    }

    // postprocess_cpu_params: the batch's parameters the generation's when -tb is not
    // given, the draft's those of the main ones when -td (-tbd) is not
    let n_main = if params.n_threads < 0 { llama::default_threads() as i64 } else { params.n_threads };
    cpu::warn_cpu_mask(params.cpu, n_main);
    if params.n_threads_batch < 0 { params.cpu_batch = params.cpu; }
    let n_batch = if params.n_threads_batch < 0 { n_main } else { params.n_threads_batch };
    cpu::warn_cpu_mask(params.cpu_batch, n_batch);
    if spec.draft_threads < 0 { params.cpu_draft = params.cpu; }
    cpu::warn_cpu_mask(params.cpu_draft, if spec.draft_threads < 0 { n_main } else { spec.draft_threads });
    if spec.draft_threads_batch < 0 { params.cpu_draft_batch = params.cpu_batch; }
    cpu::warn_cpu_mask(params.cpu_draft_batch, if spec.draft_threads_batch < 0 { n_batch } else { spec.draft_threads_batch });

    if params.prompt_cache_all && (params.interactive || params.interactive_first) {
        invalid("error: --prompt-cache-all not supported in interactive mode yet\n");
    }
    if params.sampling.ignore_eos && params.grammar.len > 0 {
        invalid("error: --ignore-eos is not supported with --grammar or --json-schema\n");
    }

    // the model and its download
    if ex != Example.Server && ex != Example.Download && ex != Example.ExportGraphOps {
        // common_models_handler: the mmproj too, for the programs that take one
        let use_mmproj = bit(ex) & (EX_MTMD | EX_SERVER | EX_CLI | EX_TTS) != 0;
        download::resolve(params.model_path, params.mmproj_path, use_mmproj && !params.no_mmproj);
        if !params.usage && !params.completion && params.server_base.len == 0 && params.model_path.len == 0 {
            invalid("error: --model or -hf is required\n");
        }
    }

    if params.escape {
        process_escapes(params.prompt);
        process_escapes(params.input_prefix);
        process_escapes(params.input_suffix);
        process_list_escapes(params.antiprompt);
        var breakers: u8[>..] = [];
        breakers.append(params.sampling.dry_breakers);
        process_list_escapes(breakers);
        params.sampling.dry_breakers.clear();
        params.sampling.dry_breakers.append(breakers);
    }

    if params.chat_template.len > 0 && !verify_template(params.chat_template, params.use_jinja) {
        runtime(str("error: the supplied chat template is not supported: ", params.chat_template,
                    if params.use_jinja { "" } else { "\nnote: llama.cpp was started without --jinja, we only support commonly used templates" }, "\n"));
    }

    // the preserve_reasoning kwarg not given: enabled by default
    if kwarg_at("preserve_reasoning") < 0 { kwarg_set("preserve_reasoning", "true"); }
}

// A map of kwargs in a text, each "key\0value\0" (default_template_kwargs' std::map)
fn kwm_at(m: const u8[:], key: const u8[:]) -> i64, i64, i64 {
    var at = 0;
    while at < m.len {
        let k_end = at + find(m[at..], "\0");
        let v_end = k_end + 1 + find(m[k_end + 1..], "\0");
        if m[at..k_end] == key { return at, k_end, v_end; }
        at = v_end + 1;
    }
    return -1, -1, -1;
}
fn kwm_get(m: const u8[:], key: const u8[:]) -> const u8[:] {
    let at, k_end, v_end = kwm_at(m, key);
    return if at >= 0 { m[k_end + 1..v_end] } else { "" };
}
fn kwm_erase(m: u8[>..]&, key: const u8[:]) {
    let at, k_end, v_end = kwm_at(m, key);
    guard at >= 0 else { return; }
    var rest: u8[>..] = [];
    rest.append(m[v_end + 1..]);
    m.resize(at, 0);
    m.append(rest);
}
fn kwm_set(m: u8[>..]&, key: const u8[:], value: const u8[:]) {
    kwm_erase(m, key);
    m.append(key);
    m.push(0);
    m.append(value);
    m.push(0);
}

// The default template kwargs (default_template_kwargs)
fn kwarg_at(key: const u8[:]) -> i64 {
    let at, k_end, v_end = kwm_at(params.template_kwargs, key);
    return at;
}
fn kwarg_erase(key: const u8[:]) { kwm_erase(params.template_kwargs, key); }
fn kwarg_set(key: const u8[:], value: const u8[:]) { kwm_set(params.template_kwargs, key, value); }

// llama_supports_gpu_offload: a GPU or an integrated one in the registry.
fn supports_gpu_offload() -> bool {
    for i in ggml::dev_count() {
        let t = ggml::dev_type(ggml::dev_get(i));
        if t == ggml::DEV_TYPE_GPU || t == ggml::DEV_TYPE_IGPU { return true; }
    }
    return false;
}

// common_print_available_devices: the devices but the CPU.
fn print_devices() {
    var out = str("Available devices:\n");
    var any = false;
    for i in ggml::dev_count() {
        let dev = ggml::dev_get(i);
        guard ggml::dev_type(dev) != ggml::DEV_TYPE_CPU else { continue; }
        var free = 0;
        var total = 0;
        ggml::dev_memory(dev, free, total);
        out.append("  ");
        ffi::cstr(ggml::dev_name(dev), out);
        out.append(": ");
        ffi::cstr(ggml::dev_description(dev), out);
        out.append(str(" (", total / (1024 * 1024), " MiB, ", free / (1024 * 1024), " MiB free)"));
        out.push(10);
        any = true;
    }
    if !any { out.append("  (none)\n"); }
    write_stdout(out);
}

// common_chat_verify_template: whether the template renders a user message.
fn verify_template(tmpl: const u8[:], use_jinja: bool) -> bool {
    if use_jinja {
        var ts, ok = chat_apply::init(tmpl, "", "", "", false, false);
        var msgs: chat_apply::Message[>..] = [];
        msgs.push(chat_apply::Message { role: "user", content: "test" });
        if ok { ok = chat_apply::apply(ts, chat_apply::Inputs { messages: msgs, .. }); }
        if !ok { write_stderr(str("common_chat_verify_template: failed to apply template: ", chat_apply::err, "\n")); }
        return ok;
    }
    var out: u8[>..] = [];
    let msgs = [chat::Message { role: "user", content: "test" }];
    return chat::apply(tmpl, msgs, true, out);
}

// common_params_print_usage: the sections that have options.
fn print_usage(ex: Example, out: u8[>..]&) {
    var first = true;
    for section in 4 {
        var any = false;
        for o in opts {
            if section_of(o, ex) != section { continue; }
            if !any {
                if !first { out.append("\n\n"); }
                out.append("----- ");
                out.append(match section { 0 => "common params", 1 => "sampling params", 2 => "speculative params", _ => "example-specific params" });
                out.append(" -----\n\n");
                first = false;
                any = true;
            }
            to_string(o, out);
        }
    }
}

fn section_of(o: Arg, ex: Example) -> i64 {
    if o.flags & SAMPLING != 0 { return 1; }
    if o.flags & SPEC != 0 { return 2; }
    if o.examples & bit(ex) != 0 { return 3; }
    return 0;
}

// common_params_print_completion
fn print_completion(ex: Example, out: u8[>..]&) {
    out.append("_llama_completions() {\n");
    out.append("    local cur prev opts\n");
    out.append("    COMPREPLY=()\n");
    out.append("    cur=\"${COMP_WORDS[COMP_CWORD]}\"\n");
    out.append("    prev=\"${COMP_WORDS[COMP_CWORD-1]}\"\n\n");
    out.append("    opts=\"");
    for section in [0, 1, 2, 3] {
        for o in opts {
            if section_of(o, ex) != section { continue; }
            each_split(get(o.args), ' ') { out.append(it); out.push(' '); };
        }
    }
    out.append("\"\n\n");
    out.append("    case \"$prev\" in\n");
    out.append("        --model|-m)\n");
    out.append("            COMPREPLY=( $(compgen -f -X '!*.gguf' -- \"$cur\") $(compgen -d -- \"$cur\") )\n");
    out.append("            return 0\n");
    out.append("            ;;\n");
    out.append("        --grammar-file)\n");
    out.append("            COMPREPLY=( $(compgen -f -X '!*.gbnf' -- \"$cur\") $(compgen -d -- \"$cur\") )\n");
    out.append("            return 0\n");
    out.append("            ;;\n");
    out.append("        --chat-template-file)\n");
    out.append("            COMPREPLY=( $(compgen -f -X '!*.jinja' -- \"$cur\") $(compgen -d -- \"$cur\") )\n");
    out.append("            return 0\n");
    out.append("            ;;\n");
    out.append("        *)\n");
    out.append("            COMPREPLY=( $(compgen -W \"${opts}\" -- \"$cur\") )\n");
    out.append("            return 0\n");
    out.append("            ;;\n");
    out.append("    esac\n");
    out.append("}\n\n");
    for exe in EXECUTABLES {
        out.append("complete -F _llama_completions ");
        out.append(exe);
        out.push('\n');
    }
}

let EXECUTABLES = [
    "llama-batched", "llama-batched-bench", "llama-bench", "llama-cli", "llama-completion",
    "llama-convert-llama2c-to-ggml", "llama-cvector-generator", "llama-debug", "llama-diffusion-cli",
    "llama-embedding", "llama-eval-callback", "llama-export-lora", "llama-finetune", "llama-fit-params",
    "llama-gemma3-cli", "llama-gen-docs", "llama-gguf", "llama-gguf-hash", "llama-gguf-split", "llama-idle",
    "llama-imatrix", "llama-llava-cli", "llama-lookahead", "llama-lookup", "llama-lookup-create",
    "llama-lookup-merge", "llama-lookup-stats", "llama-minicpmv-cli", "llama-mtmd-cli", "llama-parallel",
    "llama-passkey", "llama-perplexity", "llama-q8dot", "llama-quantize", "llama-qwen2vl-cli",
    "llama-retrieval", "llama-save-load-state", "llama-server", "llama-simple", "llama-simple-chat",
    "llama-speculative", "llama-speculative-simple", "llama-tokenize", "llama-tts", "llama-vdot",
];

// string_process_escapes: \n \r \t \' \" \\ and \xHH, in place.
fn process_escapes(s: u8[>..]&) {
    var out: u8[>..] = [];
    var i = 0;
    while i < s.len {
        let c = s[i];
        if c != '\\' || i + 1 >= s.len { out.push(c); i++; continue; }
        i++;
        let e = s[i];
        if e == 'n' { out.push('\n'); }
        else if e == 'r' { out.push('\r'); }
        else if e == 't' { out.push('\t'); }
        else if e == '\'' || e == '"' || e == '\\' { out.push(e); }
        else if e == 'x' && i + 2 < s.len && ascii::hex_value(s[i + 1]) >= 0 && ascii::hex_value(s[i + 2]) >= 0 {
            out.push((ascii::hex_value(s[i + 1]) * 16 + ascii::hex_value(s[i + 2])) as! u8);
            i += 2;
        } else {
            out.push('\\');
            out.push(e);
        }
        i++;
    }
    s.clear();
    s.append(out);
}

// process_escapes on each string of a list, each ended by a NUL.
fn process_list_escapes(list: u8[>..]&) {
    var out: u8[>..] = [];
    var start = 0;
    for c, k in list {
        if c != 0 { continue; }
        var one: u8[>..] = [];
        one.append(list[start..k]);
        process_escapes(one);
        out.append(one);
        out.push(0);
        start = k + 1;
    }
    list.clear();
    list.append(out);
}

