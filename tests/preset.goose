// common/preset: INI presets, the cache's and a directory's models, the
// command line, and the arguments they give, as common/preset.cpp gives them.
import std;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import llama from "../llama";
import platform from "../llama/platform";
import common from "../common";
import common.arg;
import common.preset;

var failed = 0;

fn check(name: const u8[:], ok: bool) {
    if !ok { failed++; print("FAIL ", name); }
}

fn args_of(p: preset::Preset) -> u8[>..] {
    var out: u8[>..] = [];
    let ok = preset::to_args(p, "bin", out);
    for k in out.len { if out[k] == 0 { out[k] = ' '; } }
    return out;
}

fn ini_of(p: preset::Preset) -> u8[>..] {
    var out: u8[>..] = [];
    preset::to_ini(p, out);
    return out;
}

fn main() {
    var none: const u8[:][>..] = ["llama-server"];
    if !arg::parse(none, arg::Example.Server) { exit(1); }
    let ini = "version = 1\n; a comment\n[*]\nc = 8192\n\n[my-model:q4_k_m]  # tag in lower case\nmodel = /m/a.gguf\nno-context-shift = true\nflash-attn = on\nload-on-startup = 1\n[other]\nhf-repo = a/b\ntemp=0.5 ; trailing\nn-gpu-layers = 10\n";
    let path = "preset_test.ini";
    write_file(path, ini);
    var list: preset::Preset[>..] = [];
    var global = preset::Preset { name: preset::keep("") };
    let err = preset::load_from_ini(path, list, global);
    check("ini parses", err == "");
    if err != "" { print(err); }
    check("two presets and the default with version only dropped", list.len == 2);
    check("names sorted, tag canonical", list.len == 2 && preset::name_of(list[0]) == "my-model:Q4_K_M" && preset::name_of(list[1]) == "other");
    check("global", preset::name_of(global) == "*" && args_of(global) == "bin --ctx-size 8192 ");
    let cascaded = preset::cascade_over(global, list);
    // options ordered by their first name: -c, -fa, -m, -ngl, --temp, -hfr...
    // the options in strcmp order of their first names ("--context-shift" < "-c"), each by its last name
    check("args 1", args_of(cascaded[0]) == "bin --no-context-shift --ctx-size 8192 --flash-attn on --model /m/a.gguf ");
    check("args 2", args_of(cascaded[1]) == "bin --temperature 0.5 --ctx-size 8192 --hf-repo a/b --n-gpu-layers 10 ");
    check("ini", ini_of(cascaded[0]) == "[my-model:Q4_K_M]\ncontext-shift = false\nctx-size = 8192\nflash-attn = on\nmodel = /m/a.gguf\nload-on-startup = 1\n\n");
    var v: u8[>..] = [];
    check("preset-only option", preset::get_option(cascaded[0], preset::LOAD_ON_STARTUP, v) && v == "1");
    check("bad option", preset::load_from_ini(path, list, global) == "");
    write_file(path, "[x]\nnot-an-option = 3\n");
    var l2: preset::Preset[>..] = [];
    check("unknown key", preset::load_from_ini(path, l2, global) == "option 'not-an-option' not recognized in preset 'x'");
    write_file(path, "[x\n");
    check("parse error", preset::load_from_ini(path, l2, global) == "failed to parse server config file: preset_test.ini");
    delete_file(path);
    var argv: const u8[:][>..] = ["llama-server", "--port", "8080", "-c", "4096", "--models-dir", "/d"];
    var base = preset::Preset { name: preset::keep("") };
    check("args", preset::load_from_args(argv, base) == "");
    check("from args", args_of(base) == "bin --models-dir /d --port 8080 --ctx-size 4096 ");
    if failed > 0 { print(failed, " failed"); exit(1); }
}
