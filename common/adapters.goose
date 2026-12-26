// LoRA adapters (--lora, --lora-scaled): loaded after the model, before
// its context is made, as common_init_result does, and applied with their
// scales once it is (common_set_adapter_lora).
// port-of: common/common.cpp (common_set_adapter_lora, and common_init_result's loading of the adapters)
import std;
import llama.model;
import llama.context;
import llama.lora;
import .arg;
namespace adapters;

// The adapters of --lora and --lora-scaled, for model m: false when one
// cannot be loaded, the error written (no context is made then).
fn load(m: model::Model&) -> bool {
    let paths = arg::params.lora_paths;
    var start = 0;
    for c, k in paths {
        if c != 0 { continue; }
        let path = paths[start..k];
        start = k + 1;
        if lora::init(m, path) < 0 {
            write_stderr(str("cmn  common_init_: failed to load lora adapter '", path, "'\n"));
            return false;
        }
    }
    return true;
}

// llama_init_from_model's checks, when the adapters are loaded: a context it
// does not make has its error twice, from common_init_result and from
// common_init_from_params (the caller writes the second)
fn context_ok(c: context::Context&, m: model::Model&) -> bool {
    guard context::init_checks(c, m) else { no_context(); return false; }
    return true;
}

// llama_init's error then: the context it does not make.
fn no_context() {
    write_stderr(str("cmn  common_init_: failed to create context with model '", arg::params.model_path, "'\n"));
}

// common_set_adapter_lora: every adapter loaded, with its scale; not with
// --lora-init-without-apply (the server's).
fn apply() {
    guard !arg::params.lora_init_without_apply else { return; }
    var ads: i64[>..] = [];
    for k in lora::n_adapters() { ads.push(k); }
    context::set_loras(ads, arg::params.lora_scales);
}
