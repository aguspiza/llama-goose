// llama.cpp's --fit: before the model is loaded, its memory and a context's
// are measured without allocating anything (the model loaded with no_alloc,
// context::measure), against the free memory of its device, the GPU (or,
// without one, the host memory's total). When that would leave less than
// the target (-fitt, 1024 MiB), a context size left to the model (-c 0, or
// no -c where 0 is the default) is cut first, interpolated between the
// trained one and -fitc (4096) per stream, down to a multiple of 256 per
// stream; then the layers the GPU takes (-ngl) are filled back to front,
// for a MoE model with the experts' tensors left in host memory (-ot)
// first, then as many of them as fit moved to the GPU. A size, -ngl or -ot
// the user set is kept, with a warning. Each step's measures are logged at
// -lv 4 (fit-params), as LOG_TRC's.
// Not ported: several devices (-ts, overflowing to the next device), a
// draft model's memory (speculative decoding), the JSON breakdown of
// --log-jsonl.
// port-of: common/fit.cpp (common_params_fit_impl, common_fit_params, common_get_device_memory_data, common_memory_breakdown_print, common_fit_print, common_fit_measure, common_measure_memory), common/common.cpp (common_fit_apply)
import std;
import os;
import ffi;
import llama from "../llama";
import llama.model;
import llama.backend;
import ggml from "../ggml";
import llama.context;
import .number;

namespace fit;

var enabled = true;             // -fit on|off
var extra_target: i64 = 0;      // bytes more to leave free on the GPU: the server's mmproj (mtmd_get_memory_usage)
var print = false;              // -fitp: fit-params prints the memory instead
var target_mib = 1024;          // -fitt: the memory to leave free
var min_ctx = 4096;             // -fitc: the smallest context per stream; -c 0 asks for the full one
var trace = false;              // -lv 4 and above: LOG_TRC's lines

let FULL = 4294967295;          // UINT32_MAX: min_ctx after -c 0, no cut
let MiB = 1024 * 1024;

// -c n: n == 0 asks for the trained context, which --fit then does not cut.
fn ctx_flag(n: i64) {
    if n == 0 { min_ctx = FULL; }
}

fn trc(s: const u8[:]) { if trace { write_stderr(s); } }

fn spaces(out: u8[>..]&, n: i64) {
    var k = 0;
    while k < n { out.push(' '); k++; }
}

// printf's %<w>d
fn d(out: u8[>..]&, v: i64, w: i64) {
    var t: u8[>..] = [];
    format(t, v);
    spaces(out, w - t.len);
    out.append(t);
}

// A device's memory, or the host's (llama_device_memory_data): free and
// total, and what the model, the context and the compute buffers take.
struct Mem {
    free: i64 = 0,
    total: i64 = 0,
    model: i64 = 0,
    context: i64 = 0,
    compute: i64 = 0,
}

fn used(x: Mem) -> i64 { x.model + x.context + x.compute }

// What the last measure found of the model: its devices (1 with a GPU,
// else 0), the layers the loader counts (n_layer), its context and experts,
// and the device's name and description.
var nd = 0;
var hp_ngl = 0;
var hp_nct = 0;
var hp_nex = 0;
var dev_label: u8[>..] = [];

// cparams.n_ctx as the fit goes, 0 for the model's
var cur_ctx = 0;

// common_get_device_memory_data_impl: the model loaded with no_alloc, with
// the layers and overrides model:: has now, and a context like c of
// cur_ctx cells, measured; dev the GPU's memory, host the host's.
fn get_memory(c: context::Context&, path: const u8[:], dev: Mem&, host: Mem&) {
    let was_quiet = llama::quiet;
    llama::quiet = true;
    model::no_alloc = true;
    var m = model::Model { .. };
    model::load(m, path);
    model::no_alloc = false;
    llama::quiet = was_quiet;
    hp_ngl = m.hp.n_layer;
    hp_nct = m.hp.n_ctx_train;
    hp_nex = m.hp.n_expert;
    // llama_init_from_model's checks, on the context made to measure (a quantized V turns flash attention on)
    var probe = c;
    measure_failed = !context::init_checks(probe, m, false);
    guard !measure_failed else { model::free(m); return; }
    let mem = context::measure(probe, m, if cur_ctx > 0 { cur_ctx } else { hp_nct });
    // read once the context is made, which a custom YaRN scaling re-adjusts (llama_init_from_model)
    hp_nct = m.hp.n_ctx_train;
    host = Mem { total: llama::host_memory_total(), model: mem.host_model, context: mem.host_context, compute: mem.host_compute };
    nd = if m.gpu >= 0 { 1 } else { 0 };
    dev = Mem { .. };
    dev_label.clear();
    if nd > 0 {
        let gd = ggml::dev_get(m.gpu);
        var free = 0;
        var total = 0;
        ggml::dev_memory(gd, free, total);
        dev = Mem { free: free, total: total, model: mem.gpu_model, context: mem.gpu_context, compute: mem.gpu_compute };
        ffi::cstr(ggml::dev_name(gd), dev_label);
        if free == 0 && total == 0 {
            // a GPU with an unknown budget is given nothing
            write_stderr(str("common_get_device_memory_data_impl: device ", dev_label, " did not report memory; --fit will not use it\n"));
        }
        dev_label.append(" (");
        ffi::cstr(ggml::dev_description(gd), dev_label);
        dev_label.push(')');
    }
    if trace { print_breakdown(m, dev, host); }
    model::free(m);
}

// common_fit_measure: the memory of the model and a context like c of n_ctx
// cells (0 for the trained size) as common_memory_breakdown_rows gives it,
// measured without allocating; the context's size and the trained one.
fn measure_rows(c: context::Context&, path: const u8[:], n_ctx: i64, rows: context::MemRow[>..]&) -> i64, i64 {
    cur_ctx = n_ctx;
    var dev = Mem { .. };
    var host = Mem { .. };
    let was_quiet = llama::quiet;
    llama::quiet = true;
    model::no_alloc = true;
    var m = model::Model { .. };
    model::load(m, path);
    model::no_alloc = false;
    llama::quiet = was_quiet;
    let n_ctx_train = m.hp.n_ctx_train as i64;
    let n = if n_ctx > 0 { n_ctx } else { n_ctx_train };
    // the context as llama_init_from_model makes it (a quantized V turns flash attention on)
    var probe = c;
    context::init_checks(probe, m, false);
    let mem = context::measure(probe, m, n);
    rows.clear();
    if m.gpu >= 0 {
        let gd = ggml::dev_get(m.gpu);
        var r = context::MemRow { kind: context::MemKind.Device, name: [], model: mem.gpu_model, context: mem.gpu_context, compute: mem.gpu_compute };
        r.name.append(ffi::cstr(ggml::dev_name(gd)));
        ggml::dev_memory(gd, r.free, r.total);
        rows.push(r);
    }
    var h = context::MemRow { kind: context::MemKind.Host, name: [], model: mem.host_model, context: mem.host_context, compute: mem.host_compute };
    h.name.append("Host");
    rows.push(h);
    // the weights in the other buffer types (CPU_REPACK's), by the buffer type's address
    var others: context::MemRow[>..] = [];
    var keys: i64[>..] = [];
    for buf, k in m.bufs {
        guard buf.p != 0 else { break; }
        let bt = ggml::backend_buffer_get_type(buf);
        guard !ggml::buft_is_host(bt) && (m.gpu < 0 || bt.p != m.gpu_buft.p) else { continue; }
        var at = -1;
        for key, j in keys { if key == bt.p { at = j; } }
        if at < 0 {
            var r = context::MemRow { kind: context::MemKind.BufferType, name: [] };
            r.name.append(ffi::cstr(ggml::buft_name(bt)));
            others.push(r);
            keys.push(bt.p);
            at = others.len - 1;
        }
        others[at].model += m.buf_sizes[k];
    }
    var order: i64[>..] = [];
    for k in keys.len { order.push(k); }
    stable_sort(order) { a, b => keys[a] < keys[b] };
    for k in order { rows.push(others[k]); }
    model::free(m);
    return n, n_ctx_train;
}

// common_memory_breakdown_print: a table of the memory by device, the host,
// and the other buffer types (CPU_REPACK's weights).
fn print_breakdown(m: model::Model&, dev: Mem, host: Mem) {
    var other_buft: ggml::Buft[..8] = [];
    var other_size: i64[..8] = [];
    for buf, k in m.bufs {
        guard buf.p != 0 else { break; }
        let bt = ggml::backend_buffer_get_type(buf);
        guard !ggml::buft_is_host(bt) && (nd == 0 || bt.p != m.gpu_buft.p) else { continue; }
        var at = -1;
        for o, k2 in other_buft { if o.p == bt.p { at = k2; } }
        if at >= 0 { other_size[at] += m.buf_sizes[k]; } else { other_buft.push(bt); other_size.push(m.buf_sizes[k]); }
    }
    let n_rows = 1 + nd + 1 + other_buft.len;
    // row r's cell j: the header, the device, the host, the others
    fn cell(r: i64, j: i64, out: u8[>..]&) {
        if r == 0 {
            out.append(["memory breakdown [MiB]", "total", "free", "self", "model", "context", "compute", "unaccounted"][j - 1]);
            return;
        }
        if nd > 0 && r == 1 {
            let own = used(dev);
            if j == 1 {
                out.append("  - ");
                var desc: u8[>..] = [];
                let gd = ggml::dev_get(m.gpu);
                ffi::cstr(ggml::dev_description(gd), desc);
                var at = 0;
                for prefix in ["NVIDIA ", "GeForce ", "Tesla ", "AMD ", "Radeon ", "Instinct "] {
                    if starts_with(desc[at..], prefix) { at += prefix.len; }
                }
                ffi::cstr(ggml::dev_name(gd), out);
                out.append(" (");
                out.append(desc[at..]);
                out.push(')');
                return;
            }
            let v = [dev.total, dev.free, own, dev.model, dev.context, dev.compute, dev.total - dev.free - own][j - 2];
            format(out, v / MiB);
            return;
        }
        let ro = r - 1 - nd;
        if ro == 0 {
            if j == 1 { out.append("  - Host"); return; }
            if j == 2 || j == 3 || j == 8 { return; }
            format(out, [used(host), host.model, host.context, host.compute][j - 4] / MiB);
            return;
        }
        if j == 1 { out.append("  - "); ffi::cstr(ggml::buft_name(other_buft[ro - 1]), out); return; }
        if j == 2 || j == 3 || j == 8 { return; }
        format(out, [other_size[ro - 1], other_size[ro - 1], 0, 0][j - 4] / MiB);
    }
    var width: i64[9] = [0; 9];
    var t: u8[>..] = [];
    for r in n_rows {
        for j in 1..9 {
            t.clear();
            cell(r, j, t);
            width[j] = max(width[j], t.len);
        }
    }
    var out: u8[>..] = [];
    for r in n_rows {
        let seps = if r == 0 { ["   ", "    ", "   ", "   ", "   ", "    "] }
                   else if nd > 0 && r == 1 { [" = ", " + (", " = ", " + ", " + ", ") + "] }
                   else { ["   ", "    ", " = ", " + ", " + ", "    "] };
        out.append("common_memory_breakdown_print: | ");
        for j in 1..9 {
            t.clear();
            cell(r, j, t);
            if j > 1 { spaces(out, width[j] - t.len); }
            out.append(t);
            if j == 1 { spaces(out, width[j] - t.len); out.append(" | "); }
            else if j < 8 { out.append(seps[j - 2]); }
        }
        out.append(" |\n");
    }
    write_stderr(out);
}

// enum common_layer_fraction_t: the part of a partial layer left in host memory
let LF_ATTN = 1;     // all its feed forward: the attention stays
let LF_UP = 2;       // and the up projection
let LF_GATE = 3;     // and the gate
let LF_MOE = 4;      // its experts only

// The tensors of layer il, part lf, as a pattern (get_overflow_pattern).
fn overflow_pattern(il: i64, lf: i64, out: u8[>..]&) {
    out.append(str("blk\\.", il, "\\."));
    if lf == LF_ATTN { out.append("ffn_(gate|up|gate_up|down).*"); }
    else if lf == LF_UP { out.append("ffn_(gate|gate_up|down).*"); }
    else if lf == LF_GATE { out.append("ffn_down.*"); }
    else { out.append("ffn_(up|down|gate_up|gate)_(ch|)exps"); }
}

// ngl_t: a device's layers, n_part of them partial, the first of those
// with `overflow` of it left in host memory, the others their experts.
struct Ngl {
    n_layer: i64 = 0,
    n_part: i64 = 0,
    overflow: i64 = LF_MOE,
}

// Why the fit stopped: common_params_fit_exception's message (kind 1, a
// warning) or a runtime_error's (kind 2, an error).
var fail_kind = 0;
var measure_failed = false;     // the context to measure was not made (llama_init_from_model's checks)
var fail_msg: u8[>..] = [];

fn fail(kind: i64, msg: const u8[:]) -> bool {
    fail_kind = kind;
    fail_msg.clear();
    fail_msg.append(msg);
    return false;
}

// set_ngl_tensor_split_tbo: the GPU's layers into model::n_gpu_layers, the
// partial ones' parts into model::cpu_overrides (the experts of all but
// the first, which leaves `overflow` of it).
fn set_ngl_tbo(ngl: Ngl) -> bool {
    model::n_gpu_layers = ngl.n_layer;
    model::cpu_overrides.clear();
    var il0 = hp_ngl + 1 - ngl.n_layer;
    il0 += ngl.n_layer - ngl.n_part;
    var itbo = 0;
    for il in il0..il0 + ngl.n_part {
        guard il < 1000 else { return fail(2, "at most 1000 model layers are supported"); }
        guard itbo + 1 < 4096 else { return fail(1, "llama_max_tensor_buft_overrides() == 4096 is insufficient for model"); }
        if itbo > 0 { model::cpu_overrides.push(','); }
        overflow_pattern(il, if il == il0 { ngl.overflow } else { LF_MOE }, model::cpu_overrides);
        itbo++;
    }
    return true;
}

// get_memory_for_layers: the GPU's memory with these layers; out the bytes
fn memory_for_layers(c: context::Context&, path: const u8[:], ngl: Ngl, out: i64&) -> bool {
    let ngl0 = model::n_gpu_layers;
    var over0: u8[>..] = [];
    over0.append(model::cpu_overrides);
    let ok = set_ngl_tbo(ngl);
    var dev = Mem { .. };
    var host = Mem { .. };
    if ok { get_memory(c, path, dev, host); }
    model::n_gpu_layers = ngl0;
    model::cpu_overrides.clear();
    model::cpu_overrides.append(over0);
    guard ok else { return false; }
    out = used(dev);
    trc("common_params_fit_impl: memory for test allocation by device:\n");
    if trace {
        var s: u8[>..] = [];
        s.append("common_params_fit_impl: id=0, n_layer=");
        d(s, ngl.n_layer, 2);
        s.append(", n_part=");
        d(s, ngl.n_part, 2);
        s.append(str(", overflow_type=", ngl.overflow, ", mem="));
        d(s, out / MiB, 6);
        s.append(" MiB\n");
        write_stderr(s);
    }
    return true;
}

// The step of the method of false position from lo (mem) towards hi
// (mem_hi), delta layers apart: uint32_t's, at least 1, at most delta - 1.
fn step_size(delta: i64, target: i64, mem: i64, mem_hi: i64) -> i64 {
    var step = (delta * (target - mem) / (mem_hi - mem)) & 0xFFFFFFFF;
    step = max(step, 1);
    return min(step, delta - 1);
}

// common_params_fit_impl, for the one device the port offloads to (or none).
fn fit_impl(c: context::Context&, path: const u8[:]) -> bool {
    let n_streams = if c.unified { 1 } else { max(1, c.n_seq_max) };
    let n_ctx_auto = cur_ctx == 0;
    let margin = target_mib * MiB + extra_target;

    // step 1: the memory with the parameters as they are
    trc("common_params_fit_impl: getting device memory data for initial parameters:\n");
    var full = Mem { .. };
    var host = Mem { .. };
    get_memory(c, path, full, host);
    guard !measure_failed else { return fail(2, "failed to create llama_context from model"); }
    let n_ctx_max = min(hp_nct * n_streams, FULL);
    let n_ctx_min_total = min(min_ctx * n_streams, FULL);
    if n_ctx_auto {
        cur_ctx = n_ctx_max;
        if n_streams > 1 {
            trc(str("common_params_fit_impl: context size unset and KV cache not unified -> using ", n_ctx_max, " for ", n_streams, " sequences:\n"));
            get_memory(c, path, full, host);
        }
    }

    var sum_free = 0;
    var sum_projected_free = 0;
    var sum_projected_used = 0;
    if nd == 0 {
        sum_projected_used = used(host);
        sum_free = host.total;
        sum_projected_free = sum_free - sum_projected_used;
        trc(str("common_params_fit_impl: projected to use ", sum_projected_used / MiB, " MiB of host memory vs. ", sum_free / MiB, " MiB of total host memory\n"));
        if sum_projected_free >= margin {
            trc(str("common_params_fit_impl: will leave ", sum_projected_free / MiB, " >= ", margin / MiB, " MiB of system memory, no changes needed\n"));
            return true;
        }
    } else {
        sum_projected_used = used(full);
        sum_free = full.free;
        sum_projected_free = full.free - sum_projected_used;
        trc(str("common_params_fit_impl: projected to use ", sum_projected_used / MiB, " MiB of device memory vs. ", sum_free / MiB, " MiB of free device memory\n"));
        if sum_projected_free >= margin {
            trc(str("common_params_fit_impl: will leave ", sum_projected_free / MiB, " >= ", margin / MiB, " MiB of free device memory, no changes needed\n"));
            return true;
        }
    }

    // step 2: a smaller context
    let global_surplus = sum_projected_free - margin;
    if global_surplus < 0 {
        trc(str("common_params_fit_impl: cannot meet free memory target of ", margin / MiB, " MiB, need to reduce device memory by ", -global_surplus / MiB, " MiB\n"));
        if n_ctx_auto {
            if n_ctx_max > n_ctx_min_total {
                let sum_used_target = sum_free - margin;
                cur_ctx = n_ctx_min_total;
                var dev_min = Mem { .. };
                var host_min = Mem { .. };
                get_memory(c, path, dev_min, host_min);
                let used_min = if nd == 0 { used(host_min) } else { used(dev_min) };
                if sum_used_target > used_min {
                    // linear interpolation between the smallest and the largest context
                    cur_ctx += (n_ctx_max - n_ctx_min_total) * (sum_used_target - used_min) / (sum_projected_used - used_min);
                    cur_ctx &= 0xFFFFFFFF;
                    // rounded down for CUDA, divisible by the streams
                    let align = 256 * n_streams;
                    cur_ctx = max(cur_ctx - cur_ctx % align, n_ctx_min_total);
                    let bytes_per_ctx = (sum_projected_used - used_min) / (n_ctx_max - n_ctx_min_total);
                    let memory_reduction = (n_ctx_max - cur_ctx) * bytes_per_ctx;
                    trc(str("common_params_fit_impl: context size reduced from ", n_ctx_max, " to ", cur_ctx, " -> need ", memory_reduction / MiB, " MiB less memory in total\n"));
                    trc("common_params_fit_impl: entire model can be fit by reducing context\n");
                    return true;
                }
                let memory_reduction = sum_projected_used - used_min;
                trc(str("common_params_fit_impl: context size reduced from ", n_ctx_max, " to ", cur_ctx, " -> need ", memory_reduction / MiB, " MiB less memory in total\n"));
            } else if min_ctx == FULL {
                trc(str("common_params_fit_impl: user has requested full context size of ", n_ctx_max, " -> no change\n"));
            } else {
                trc(str("common_params_fit_impl: default model context size is ", n_ctx_max, " which is <= the min. context size of ", n_ctx_min_total, " -> no change\n"));
            }
        } else {
            trc(str("common_params_fit_impl: context size set by user to ", cur_ctx, " -> no change\n"));
        }
    }
    guard nd > 0 else { return fail(1, "was unable to fit model into system memory by reducing context, abort"); }
    guard model::n_gpu_layers == -1 else { return fail(1, str("n_gpu_layers already set by user to ", model::n_gpu_layers, ", abort")); }
    guard model::cpu_overrides.len == 0 else { return fail(1, "model_params::tensor_buft_overrides already set by user, abort"); }

    // step 3: the layers filled back to front, dense ones (a MoE model's
    // with its experts in host memory)
    var global_surplus_cpu_moe = 0;
    if hp_nex > 0 {
        model::cpu_overrides.append("blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps");
        trc("common_params_fit_impl: getting device memory data with all MoE tensors moved to system memory:\n");
        var dev_moe = Mem { .. };
        var host_moe = Mem { .. };
        get_memory(c, path, dev_moe, host_moe);
        global_surplus_cpu_moe = dev_moe.free - (used(dev_moe) + margin);
        if global_surplus_cpu_moe > 0 {
            trc(str("common_params_fit_impl: with only dense weights in device memory there is a total surplus of ", global_surplus_cpu_moe / MiB, " MiB\n"));
        } else {
            trc(str("common_params_fit_impl: with only dense weights in device memory there is still a total deficit of ", -global_surplus_cpu_moe / MiB, " MiB\n"));
        }
        model::cpu_overrides.clear();
    }
    let target = full.free - margin;
    trc(str("common_params_fit_impl: id=0, target=", target / MiB, " MiB\n"));

    var ngl = Ngl { .. };
    var mem = 0;
    guard memory_for_layers(c, path, ngl, mem) else { return false; }
    trc(if hp_nex == 0 { "common_params_fit_impl: filling dense layers back-to-front:\n" } else { "common_params_fit_impl: filling dense-only layers back-to-front:\n" });
    {
        let n_unassigned = hp_ngl + 1;
        var high = ngl;
        high.n_layer = n_unassigned;
        if hp_nex > 0 { high.n_part = high.n_layer - 1; }
        if high.n_layer > 0 {
            var mem_high = 0;
            guard memory_for_layers(c, path, high, mem_high) else { return false; }
            if mem_high > target {
                var delta = high.n_layer - ngl.n_layer;
                trc(str("common_params_fit_impl: start filling device 0, delta=", delta, "\n"));
                while delta > 1 {
                    let step = step_size(delta, target, mem, mem_high);
                    var test = ngl;
                    test.n_layer += step;
                    if hp_nex > 0 { test.n_part += if test.n_part == 0 { step - 1 } else { step }; }   // the output layer stays whole
                    var mem_test = 0;
                    guard memory_for_layers(c, path, test, mem_test) else { return false; }
                    if mem_test <= target {
                        ngl = test;
                        mem = mem_test;
                        trc(str("common_params_fit_impl: set ngl_per_device[0].n_layer=", ngl.n_layer, "\n"));
                    } else {
                        high = test;
                        mem_high = mem_test;
                        trc(str("common_params_fit_impl: set ngl_per_device_high[0].n_layer=", high.n_layer, "\n"));
                    }
                    delta = high.n_layer - ngl.n_layer;
                }
            } else {
                ngl = high;
                mem = mem_high;
                trc(str("common_params_fit_impl: set ngl_per_device[0].n_layer=", ngl.n_layer, "\n"));
            }
        }
        if trace {
            var s: u8[>..] = [];
            s.append(str("common_params_fit_impl:   - ", dev_label, ": "));
            d(s, ngl.n_layer, 2);
            s.append(" layers, ");
            d(s, mem / MiB, 6);
            s.append(" MiB used, ");
            d(s, (full.free - mem) / MiB, 6);
            s.append(" MiB free\n");
            write_stderr(s);
        }
    }
    if hp_nex == 0 || global_surplus_cpu_moe <= 0 { return set_ngl_tbo(ngl); }

    // step 4: a MoE model whose dense tensors all fit: its dense-only layers
    // made whole front to back, and part of one more if it fits
    var dense_start = if ngl.n_layer > 0 { 0 } else { 1 };
    trc("common_params_fit_impl: converting dense-only layers to full layers and filling them front-to-back with overflow to next device/system memory:\n");
    if dense_start == 0 {
        var high = ngl;
        high.n_part = 0;
        var dense_start_high = 0;
        var mem_high = 0;
        guard memory_for_layers(c, path, high, mem_high) else { return false; }
        if mem_high > target {
            var delta = (high.n_layer - high.n_part) - (ngl.n_layer - ngl.n_part);
            while delta > 1 {
                let step = step_size(delta, target, mem, mem_high);
                var test = ngl;
                var dense_start_test = dense_start;
                let n_convert = min(step, test.n_part);
                test.n_part -= n_convert;
                if test.n_part == 0 { dense_start_test = 1; }
                var mem_test = 0;
                guard memory_for_layers(c, path, test, mem_test) else { return false; }
                if mem_test <= target {
                    ngl = test;
                    mem = mem_test;
                    dense_start = dense_start_test;
                    trc(str("common_params_fit_impl: set ngl_per_device[0].(n_layer, n_part)=(", ngl.n_layer, ", ", ngl.n_part, "), id_dense_start=", dense_start, "\n"));
                } else {
                    high = test;
                    mem_high = mem_test;
                    dense_start_high = dense_start_test;
                    trc(str("common_params_fit_impl: set ngl_per_device_high[0].(n_layer, n_part)=(", high.n_layer, ", ", high.n_part, "), id_dense_start_high=", dense_start_high, "\n"));
                }
                delta = (high.n_layer - high.n_part) - (ngl.n_layer - ngl.n_part);
            }
        } else {
            ngl = high;
            mem = mem_high;
            dense_start = dense_start_high;
            trc(str("common_params_fit_impl: set ngl_per_device[0].(n_layer, n_part)=(", ngl.n_layer, ", ", ngl.n_part, "), id_dense_start=", dense_start, "\n"));
        }

        // part of one more layer: its attention, and its up and gate if they fit
        if dense_start == 0 && ngl.n_layer > 1 {
            var test = ngl;
            var dense_start_test = dense_start;
            if test.n_part == 0 { dense_start_test++; }
            test.overflow = LF_UP;
            trc("common_params_fit_impl: trying to fit one extra layer with overflow_type=LAYER_FRACTION_UP\n");
            var mem_test = 0;
            guard memory_for_layers(c, path, test, mem_test) else { return false; }
            if mem_test < target {
                ngl = test;
                mem = mem_test;
                dense_start = dense_start_test;
                trc(str("common_params_fit_impl: set ngl_per_device[0].(n_layer, n_part, overflow_type)=(", ngl.n_layer, ", ", ngl.n_part, ", UP), id_dense_start=", dense_start, "\n"));
                test.overflow = LF_GATE;
                trc("common_params_fit_impl: trying to fit one extra layer with overflow_type=LAYER_FRACTION_GATE\n");
                guard memory_for_layers(c, path, test, mem_test) else { return false; }
                if mem_test < target {
                    ngl = test;
                    mem = mem_test;
                    dense_start = dense_start_test;
                    trc(str("common_params_fit_impl: set ngl_per_device[0].(n_layer, n_part, overflow_type)=(", ngl.n_layer, ", ", ngl.n_part, ", GATE), id_dense_start=", dense_start, "\n"));
                }
            } else {
                test.overflow = LF_ATTN;
                trc("common_params_fit_impl: trying to fit one extra layer with overflow_type=LAYER_FRACTION_ATTN\n");
                guard memory_for_layers(c, path, test, mem_test) else { return false; }
                if mem_test < target {
                    ngl = test;
                    mem = mem_test;
                    dense_start = dense_start_test;
                    trc(str("common_params_fit_impl: set ngl_per_device[0].(n_layer, n_part, overflow_type)=(", ngl.n_layer, ", ", ngl.n_part, ", ATTN), id_dense_start=", dense_start, "\n"));
                }
            }
        }
        if trace {
            var s: u8[>..] = [];
            s.append(str("common_params_fit_impl:   - ", dev_label, ": "));
            d(s, ngl.n_layer, 2);
            s.append(" layers (");
            d(s, ngl.n_part, 2);
            s.append(" overflowing), ");
            d(s, mem / MiB, 6);
            s.append(" MiB used, ");
            d(s, (full.free - mem) / MiB, 6);
            s.append(" MiB free\n");
            write_stderr(s);
        }
    }
    return set_ngl_tbo(ngl);
}

// common_fit_params: the context size to make (0 for the model's), with
// model::n_gpu_layers and model::cpu_overrides set to what fits; whether it
// fitted (with a warning, or an error, if not).
fn fit_params(c: context::Context&, path: const u8[:], n_ctx: i64, fitted: i64&) -> bool {
    let t0 = clock();
    cur_ctx = n_ctx;
    fail_kind = 0;
    let ok = fit_impl(c, path);
    if ok {
        trc("common_fit_params: successfully fit params to free device memory\n");
    } else if fail_kind == 1 {
        write_stderr(str("common_fit_params: failed to fit params to free device memory: ", fail_msg, "\n"));
    } else {
        write_stderr(str("common_fit_params: encountered an error while trying to fit params to free device memory: ", fail_msg, "\n"));
    }
    if trace {
        var s: u8[>..] = [];
        s.append("common_fit_params: fitting params to free memory took ");
        number::fmt_f(s, 0, 2, clock() - t0);
        s.append(" seconds\n");
        write_stderr(s);
    }
    fitted = cur_ctx;
    return ok;
}

// common_fit_apply: with --fit, the context (0 for the model's), the
// layers on the GPU and the overrides fitted to the free memory, before the
// model is loaded; c is the context to be made (its sequences, whether
// unified, its ubatch).
fn apply(c: context::Context&, path: const u8[:], n_ctx: i64) -> i64 {
    guard enabled else { return n_ctx; }
    trc("cmn  common_fit_a: fitting params to device memory ...\n");
    trc("cmn  common_fit_a: (for bugs during this step try to reproduce them with -fit off, or provide --verbose logs if the bug only occurs with -fit on)\n");
    var fitted = 0;
    fit_params(c, path, n_ctx, fitted);
    return fitted;
}

// common_fit_print: the memory of each device and the host's, in MiB: the
// model's, the context's, the compute buffers'.
fn print_memory(c: context::Context&, path: const u8[:], n_ctx: i64) {
    cur_ctx = n_ctx;
    var dev = Mem { .. };
    var host = Mem { .. };
    get_memory(c, path, dev, host);
    var out: u8[>..] = [];
    if nd > 0 {
        let name_end = find(dev_label[..], " (");
        out.append(dev_label[..name_end]);
        format(out, " ", dev.model / MiB, " ", dev.context / MiB, " ", dev.compute / MiB, " \n");
    }
    format(out, "Host ", host.model / MiB, " ", host.context / MiB, " ", host.compute / MiB, " \n");
    write_stdout(out);
}

// What a program that does not ask for the GPU's layers needs to know of the
// model before it sizes its context: the model, loaded only to measure.
fn load_measured(m: model::Model&, path: const u8[:]) {
    let was_quiet = llama::quiet;
    llama::quiet = true;
    model::no_alloc = true;
    model::load(m, path);
    model::no_alloc = false;
    llama::quiet = was_quiet;
}
