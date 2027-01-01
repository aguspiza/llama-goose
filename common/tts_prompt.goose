// The text a TTS model speaks: the model's "tts" chat template
// (tokenizer.chat_template.tts) with the dictionaries of its tts_dict()
// (tokenizer.tts_dicts), loaded as common_chat_templates_init loads them,
// and rendered as common_chat_get_tts_prompt renders them. tools/tts and the
// server's /tts use it.
// port-of: common/chat.cpp (common_chat_templates_init's tts dictionaries) src/llama-model.cpp (llama_model_meta_arr_n, llama_model_meta_arr_str)
import std;
import exception;
import ggml from "../ggml";
import ggml.gguf;
import llama.vocab;
import llama.sampler;
import .jinja;
import .chat_render;

namespace tts_prompt;

var tmpl = chat_render::Template { .. };
var has_tmpl = false;

// llama_model_meta_arr_n: the length of the string array key of the
// model's metadata (one named tokenizer.tts_dict*, the only ones llama.cpp
// keeps), -1 when there is none.
fn meta_arr_n(meta: gguf::Ctx, key: const u8[:]) -> i64 {
    let id = gguf::find_key(meta, key);
    guard id >= 0 && gguf::get_kv_type(meta, id) == gguf::ARRAY && gguf::get_arr_type(meta, id) == gguf::STRING else { return -1; }
    return gguf::get_arr_n(meta, id);
}

// llama_model_meta_arr_str: its string i, up to a NUL as a C string ends.
fn meta_arr_str(meta: gguf::Ctx, key: const u8[:], i: i64) -> u8[>..] {
    var out: u8[>..] = [];
    gguf::get_arr_str(meta, gguf::find_key(meta, key), i, out);
    let nul = find(out, "\x00");
    if nul >= 0 { out.resize(nul, 0); }
    return out;
}

// The dictionaries of tts_dict(), listed by name in tokenizer.tts_dicts
// (common_chat_templates_init).
fn load_tts_dicts(meta: gguf::Ctx) {
    jinja::tts_dicts_clear();
    for i in max(meta_arr_n(meta, "tokenizer.tts_dicts"), 0) {
        let name = meta_arr_str(meta, "tokenizer.tts_dicts", i);
        let key = str("tokenizer.tts_dict.", name, ".keys");
        let val_key = str("tokenizer.tts_dict.", name, ".values");
        let n = meta_arr_n(meta, key);
        if n < 0 || meta_arr_n(meta, val_key) != n {
            write_stderr(str("common_chat_templates_init: the tts dictionary '", name, "' has no value for each of its keys (ignoring it)\n"));
            continue;
        }
        jinja::tts_dict_begin(name);
        for j in n { jinja::tts_dict_add(meta_arr_str(meta, key, j), meta_arr_str(meta, val_key, j)); }
    }
}

fn piece(t: i32) -> u8[>..] {
    var out: u8[>..] = [];
    vocab::token_to_piece(t, out, 0, true);
    return out;
}

// The model's "tts" template and its dictionaries, if it has one; one that
// does not parse is ignored, with a warning (common_chat_templates_init).
fn load(meta: gguf::Ctx) {
    has_tmpl = false;
    var src: u8[>..] = [];
    guard sampler::meta_str(meta, "tokenizer.chat_template.tts", src) else { return; }
    load_tts_dicts(meta);
    let bos = if vocab::special_bos_id != vocab::TOKEN_NULL { piece(vocab::special_bos_id) } else { str("") };
    let eos = if vocab::special_eos_id != vocab::TOKEN_NULL { piece(vocab::special_eos_id) } else { str("") };
    fn make_tmpl() {
        tmpl = chat_render::make_template(src, bos, eos);
        has_tmpl = true;
    }
    exception::try<jinja::Fail>(make_tmpl) { f =>
        write_stderr(str("common_chat_templates_init: failed to parse the tts chat template (ignoring it): ", jinja::err, "\n"));
    };
}

// common_chat_get_tts_prompt: the text through the template, with the
// language and the voice; out empty without a template. False when the
// template fails, with jinja::err.
fn render(text: const u8[:], language: const u8[:], voice: const u8[:], out: u8[>..]&) -> bool {
    out.clear();
    guard has_tmpl else { return true; }
    return chat_render::tts_prompt(tmpl, text, language, voice, out);
}
