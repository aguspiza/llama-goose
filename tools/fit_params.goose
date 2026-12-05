// llama.cpp's tools/fit-params: the arguments --fit picks for a model on
// the free memory now (common/fit): the context, the layers on the GPU and
// the tensors left in host memory, printed to stdout as -c, -ngl and -ot;
// with -fitp on, the memory each device and the host would take instead
// (the model's, the context's, the compute buffers', in MiB). -lv 4 logs
// each step of the fit.
//   fit_params -m model.gguf [-c N] [-np N] [-fitt MiB] [-fitc N] [-fitp on] [-lv 4]
// port-of: tools/fit-params/fit-params.cpp tools/fit-params/main.cpp
import std;
import os;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import ggml.gguf;
import llama from "../llama";
import platform from "../llama/platform";
import llama.model;
import llama.context;
import common from "../common";
import common.arg;
import common.console;
import common.fit;

fn main() {
    let args = console::utf8_args();
    if !arg::parse(args, arg::Example.FitParams) { exit(1); }
    let p = arg::params;

    // common_context_params_to_llama
    model::n_gpu_layers = p.n_gpu_layers;
    var c = context::Context { .. };
    arg::context_flash_attn(c);
    c.unified = p.kv_unified;
    c.n_seq_max = p.n_parallel;
    c.n_ubatch = min(p.n_ubatch, p.n_batch);

    if fit::print {
        write_stderr("llama_fit_params: printing estimated memory in MiB to stdout (device, model, context, compute) ...\n");
        fit::print_memory(c, p.model_path, p.n_ctx);
        return;
    }
    var n_ctx = 0;
    if !fit::fit_params(c, p.model_path, p.n_ctx, n_ctx) {
        write_stderr("llama_fit_params: failed to fit CLI arguments to free memory, exiting...\n");
        exit(1);
    }
    write_stderr("llama_fit_params: printing fitted CLI arguments to stdout...\n");
    var out = str("-c ", n_ctx, " -ngl ", model::n_gpu_layers);
    // the overrides, each to the CPU's buffer type
    var first = true;
    if model::cpu_overrides.len > 0 {
        each_split(model::cpu_overrides, ',') {
            out.append(if first { " -ot \"" } else { "," });
            out.append(str(it, "=CPU"));
            first = false;
        };
    }
    if !first { out.push('"'); }
    out.push('\n');
    write_stdout(out);
}
