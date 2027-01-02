// The weights placed in the buffer types llama.cpp picks and read from the
// file, as its loader does: llama_model's buffers (load_tensors) and
// llama_model_loader's load_all_data. The operating system's side (the
// mapping, mlock, the reads) is load.c's, through one-call wrappers in
// shim.c.
// port-of: src/llama-model-loader.cpp (load_all_data's buffers and reads, weight_buft_supported)
import std;
import ffi;
import ggml from "../ggml";
import ggml.gguf;
import .tensor_info;
namespace llama;

// llama_load_mode's numbers
let LOAD_NONE = 0;
let LOAD_MMAP = 1;
let LOAD_MLOCK = 2;
let LOAD_MMAP_MLOCK = 3;
let LOAD_DIO = 4;

let BUFFER_USAGE_WEIGHTS: i32 = 1;

// a tensor's group when it is the lazy one, and when no one reads it
let GROUP_LAZY = -1;
let GROUP_UNUSED = -2;

// The C side, one call each (shim.c, load.c).
extern fn cpu_extra_bufts(out: ggml::Buft[:]) -> i64 = "lg_cpu_extra_bufts";
extern fn tensor_set_buffer(t: ggml::Tensor, buf: ggml::Buffer) = "lg_tensor_set_buffer";
extern fn buft_alloc_buffer_n(buft: ggml::Buft, ts: const ggml::Tensor[:]) -> ggml::Buffer = "lg_buft_alloc_buffer_n";
extern fn map_file(path: const u8[:], size: i64&, prefetch: bool, lazy_first: i64, lazy_last: i64) -> u64 = "lg_w_map_file";
extern fn unmap_fragment(addr: u64, size: i64, first: i64, last: i64) = "lg_unmap_fragment";
extern fn unmap_file(addr: u64, size: i64) = "lg_unmap_file";
extern fn mlock_new(addr: u64) -> u64 = "lg_mlock_new";
extern fn mlock_grow(m: u64, target: i64) = "lg_mlock_grow";
extern fn mlock_free(m: u64) = "lg_mlock_free";
extern fn dio_open(path: const u8[:], alignment: i64&) -> u64 = "lg_w_dio_open";
extern fn dio_read_tensor(d: u64, t: ggml::Tensor, offset: i64, alignment: i64) -> bool = "lg_dio_read_tensor";
extern fn dio_close(d: u64) = "lg_dio_close";
extern fn fmt_f(out: u8[:], width: i64, prec: i64, v: f64) -> i64 = "lg_q_fmt_f";
extern fn prefetch(addr: const u64[:], size: const i64[:]) = "lg_w_prefetch";
extern fn tensor_data(t: ggml::Tensor) -> u64 = "lg_tensor_data";
extern fn tensor_buffer(t: ggml::Tensor) -> ggml::Buffer = "lg_tensor_buffer";

// The model's mapping, kept until free_weights; the buffers over it, and
// the memory locked (llama_model's mappings, mlock_bufs and mlock_mmaps).
var map_addr: u64 = 0;
var map_size: i64 = 0;
var mapped: ggml::Buffer[>..] = [];
var locks: u64[>..] = [];

// "%8.2f"
fn mib(out: u8[>..]&, bytes: i64) {
    var buf: u8[64] = [0; 64];
    let b: f64 = bytes;
    let n = fmt_f(buf[..], 8, 2, b / 1024.0 / 1024.0);
    out.append(buf[..n]);
}

// "%12s"
fn pad12(out: u8[>..]&, s: const u8[:]) {
    for _ in max(0, 12 - s.len) { out.push(' '); }
    out.append(s);
}

fn cstr(p: u64) -> u8[>..] {
    var s: u8[>..] = [];
    ffi::cstr(p, s);
    return s;
}

fn buft_label(b: ggml::Buft) -> u8[>..] { cstr(ggml::buft_name(b)) }

fn show_buffer(name: const u8[:], bytes: i64) {
    var line: u8[>..] = [];
    line.append("load_tensors: ");
    pad12(line, name);
    line.append(" model buffer size = ");
    mib(line, bytes);
    line.append(" MiB\n");
    write_stderr(line);
}

// What the weights' ops take of the model: whether its ssm_a is read by
// ssm_scan and its indexer_compressor_ape added (tensor_op), and the
// hparams weight_buft_supported's made-up inputs are shaped by.
struct WeightOps {
    ssm_scan: bool,
    kpool_ape: bool,
    router_no_scale: bool,   // gemma4's: its ffn_gate_inp takes no scale
    n_expert_used: i64,      // n_expert_used_max()
    n_embd_head_v: i64,
    n_head: i64,             // layer 0's
    ssm_d_state: i64,
    ssm_d_inner: i64,
    ssm_n_group: i64,
    n_embd_inp: i64,
}

// Whether dev runs op on the weight w in a buffer of buft (llama.cpp's
// weight_buft_supported): the op built on w and inputs of no memory; a
// product with the weight's scale sc, if it has one.
fn weight_supported(w: ggml::Tensor, op: WeightOp, wo: WeightOps, buft: ggml::Buft, dev: ggml::Dev,
                    sc: ggml::Tensor = ggml::NONE) -> bool {
    guard op != WeightOp.None else { return true; }
    let c = ggml::init(ggml::tensor_overhead() * 8, true);
    let ne0 = ggml::ne(w, 0);
    let ne1 = ggml::ne(w, 1);
    let s = if sc.p != 0 { ggml::new_tensor_4d(c, ggml::TYPE_F32, ggml::ne(sc, 0), ggml::ne(sc, 1), ggml::ne(sc, 2), ggml::ne(sc, 3)) }
            else { ggml::NONE };
    var t = ggml::NONE;
    match op {
        GetRows => { t = ggml::get_rows(c, w, ggml::new_tensor_1d(c, ggml::TYPE_I32, 512)); },
        SetRows => {
            // w holds the row indices (eagle3's d2t)
            t = ggml::set_rows(c, ggml::new_tensor_2d(c, ggml::TYPE_F32, 1, ne0), ggml::new_tensor_2d(c, ggml::TYPE_F32, 1, ne0), w);
        },
        MulMat => {
            t = ggml::mul_mat_ext(c, w, ggml::new_tensor_4d(c, ggml::TYPE_F32, ne0, 512, ggml::ne(w, 2), ggml::ne(w, 3)), s, ggml::NONE);
        },
        MulMatId => {
            let b = ggml::new_tensor_3d(c, ggml::TYPE_F32, ne0, wo.n_expert_used, 512);
            t = ggml::mul_mat_id_ext(c, w, b, ggml::new_tensor_2d(c, ggml::TYPE_I32, wo.n_expert_used, 512), s, ggml::NONE);
        },
        Add => {
            t = ggml::add(c, ggml::new_tensor_4d(c, ggml::TYPE_F32, ne0, ne1, ggml::ne(w, 2), ggml::ne(w, 3)), w);
        },
        AddId => {
            let a = ggml::new_tensor_3d(c, ggml::TYPE_F32, ne0, wo.n_expert_used, 512);
            t = ggml::add_id(c, a, w, ggml::new_tensor_2d(c, ggml::TYPE_I32, wo.n_expert_used, 512));
        },
        Mul => {
            t = ggml::mul(c, ggml::new_tensor_4d(c, ggml::TYPE_F32, ne0, ne1, ggml::ne(w, 2), ggml::ne(w, 3)), w);
        },
        Div => { t = ggml::div(c, ggml::new_tensor_1d(c, ggml::TYPE_F32, ne0), w); },
        Rope => {
            let a = ggml::new_tensor_3d(c, ggml::TYPE_F32, wo.n_embd_head_v, wo.n_head, 512);
            t = ggml::rope_ext(c, a, ggml::new_tensor_1d(c, ggml::TYPE_I32, 512), w, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        },
        SsmConv => { t = ggml::ssm_conv(c, ggml::new_tensor_3d(c, ggml::TYPE_F32, ne0 - 1 + 512, ne1, 3), w); },
        SsmScan => {
            // w is ssm_a, whose shape tells Mamba-1 (d_state wide) from Mamba-2 (1)
            let d_state = if ne0 == 1 { wo.ssm_d_state } else { ne0 };
            let n_head = ne1;
            let head_dim = wo.ssm_d_inner / n_head;
            let n_group = if wo.ssm_n_group != 0 { wo.ssm_n_group } else { 1 };
            let s = ggml::new_tensor_4d(c, ggml::TYPE_F32, d_state, head_dim, n_head, 3);
            let x = ggml::new_tensor_4d(c, ggml::TYPE_F32, head_dim, n_head, 512, 3);
            let dt = ggml::new_tensor_3d(c, ggml::TYPE_F32, n_head, 512, 3);
            let b = ggml::new_tensor_4d(c, ggml::TYPE_F32, d_state, n_group, 512, 3);
            let cc = ggml::new_tensor_4d(c, ggml::TYPE_F32, d_state, n_group, 512, 3);
            t = ggml::ssm_scan(c, s, x, dt, w, b, cc, ggml::new_tensor_1d(c, ggml::TYPE_I32, 3), 1);
        },
        RwkvWkv6 => {
            // llama.cpp's made-up sizes (its FIXME)
            let k = ggml::new_tensor_3d(c, ggml::TYPE_F32, 123, 123, 123);
            let v = ggml::new_tensor_3d(c, ggml::TYPE_F32, 123, 123, 123);
            let r = ggml::new_tensor_3d(c, ggml::TYPE_F32, 123, 123, 123);
            let td = ggml::new_tensor_3d(c, ggml::TYPE_F32, 123, 123, 123);
            t = ggml::rwkv_wkv6(c, k, v, r, w, td, ggml::new_tensor_4d(c, ggml::TYPE_F32, 123, 123, 123, 123));
        },
        Im2col => {
            let b = ggml::new_tensor_4d(c, ggml::TYPE_F32, wo.n_embd_inp, ne1, 1, 1);
            t = ggml::im2col(c, w, b, 1, 0, 0, 0, 1, 0, false, ggml::TYPE_F16);
        },
        Scale => { t = ggml::scale(c, w, 1.0); },
        _ => {},
    }
    let ok = supported_on(w, t, buft, dev);
    ggml::free(c);
    return ok;
}

// The weights that take no scale (TENSOR_NO_SCALE): inkling2's and zaya1's,
// and gemma4's router (router_no_scale), whose ".scale" is its input's own.
let NO_SCALE_WEIGHTS = ["output_res_query", "blk.%d.attn_rel_bias", "blk.%d.attn_res_query", "blk.%d.ffn_res_query",
                        "blk.%d.loop_msg_query", "blk.%d.cca_conv_grp"];

// Whether the product's weight called base (its name without ".weight")
// takes the scales of its file.
fn takes_scale(base: const u8[:], router_no_scale: bool) -> bool {
    return !any(NO_SCALE_WEIGHTS) { name_is(base, it) } && !(router_no_scale && name_is(base, "blk.%d.ffn_gate_inp"));
}

// The base of a scale's name ("blk.0.attn_q" of "blk.0.attn_q.scale" and of
// "blk.0.attn_q.input_scale"), empty for another name.
fn scale_base(name: const u8[:]) -> const u8[:] {
    if name.len > 6 && name[name.len - 6..] == ".scale" { return name[..name.len - 6]; }
    if name.len > 12 && name[name.len - 12..] == ".input_scale" { return name[..name.len - 12]; }
    return name[..0];
}

fn index_of(ts: const ggml::Tensor[:], t: ggml::Tensor) -> i64 {
    for x, i in ts { if x.p == t.p { return i; } }
    return -1;
}

// op asked of dev with w in a buffer of buft (of no memory), for the question only.
fn supported_on(w: ggml::Tensor, op: ggml::Tensor, buft: ggml::Buft, dev: ggml::Dev) -> bool {
    let buf = ggml::buft_alloc_buffer(buft, 0);
    tensor_set_buffer(w, buf);
    let ok = ggml::dev_supports_op(dev, op);
    ggml::backend_buffer_free(buf);
    tensor_set_buffer(w, ggml::Buffer { p: 0 });
    return ok;
}

// [first, last) of the file
struct Range { first: i64, last: i64 }

// merge_ranges: sorted by their start, the overlapping and touching ones joined.
fn merge_ranges(r: Range[>..]&) {
    stable_sort(r) { a, b => a.first < b.first };
    var m = 0;
    for i in r.len {
        if m > 0 && r[i].first <= r[m - 1].last {
            if r[i].last > r[m - 1].last { r[m - 1].last = r[i].last; }
        } else {
            r[m] = r[i];
            m++;
        }
    }
    r.resize(m, Range { first: 0, last: 0 });
}

// sub_ranges: a less sub (both merged), into out.
fn sub_ranges(a: const Range[:], sub: const Range[:], out: Range[>..]&) {
    for ra in a {
        var cur = ra.first;
        for s in sub {
            guard !(s.last <= cur || s.first >= ra.last) else { continue; }
            if s.first > cur { out.push(Range { first: cur, last: s.first }); }
            if s.last > cur { cur = s.last; }
        }
        if cur < ra.last { out.push(Range { first: cur, last: ra.last }); }
    }
}

// get_mapping_ranges: buffers over the runs of the mapping that hold the
// tensors of group g (group[i] for the i-th of ts) and none of the
// others', appended to mapped, with their names and sizes to show.
fn map_group(ts: const ggml::Tensor[:], offs: const i64[:], group: const i64[:], g: i64,
             shown_name: u8[>..]&, shown_size: i64[>..]&) -> bool {
    var own: Range[>..] = [];
    var other: Range[>..] = [];
    for t, i in ts {
        let r = Range { first: offs[i], last: offs[i] + ggml::nbytes(t) };
        if group[i] == g { own.push(r); } else if group[i] != GROUP_UNUSED { other.push(r); }
    }
    merge_ranges(own);
    merge_ranges(other);
    var runs: Range[>..] = [];
    sub_ranges(own, other, runs);
    for r in runs {
        let buf = ggml::cpu_buffer_from_ptr(map_addr + r.first as u64, r.last - r.first);
        guard buf.p != 0 else { return false; }
        ggml::backend_buffer_set_usage(buf, BUFFER_USAGE_WEIGHTS);
        mapped.push(buf);
        shown_name.append(cstr(ggml::backend_buffer_name(buf)));
        shown_name.push(0);
        shown_size.push(r.last - r.first);
    }
    return true;
}

// A tensor given its data in the mapping, in the mapped buffer that holds it.
fn place(t: ggml::Tensor, data: u64) {
    for buf in mapped {
        let base = ggml::backend_buffer_get_base(buf);
        if base <= data && data + ggml::nbytes(t) as u64 <= base + ggml::backend_buffer_get_size(buf) as u64 {
            ggml::backend_tensor_alloc(buf, t, data);
            return;
        }
    }
}

// Places the tensors of ctx as llama.cpp does and reads them from path, the
// GGUF of meta: each in the first buffer type of its layer's list whose
// device runs the op that reads it (wo, tensor_op): the GPU's for the
// tensors in gpu, then its host one (pinned memory; with mmap the CPU's
// instead), the CPU's extra ones (CPU_REPACK) when repack, and the CPU's,
// with mode 1 or 3 (mmap, mmap+mlock) the file mapped in memory. mode is
// llama_load_mode's number (0 none, 2 mlock, 4 dio). warn_overrides: some
// tensors match a -ot override to the CPU (a warning with mmap). tied: the
// token embeddings when they are the output too (p == 0 if not); output
// gets the output, a copy of them where mul_mat takes another buffer type
// than their get_rows (llama.cpp's TENSOR_DUPLICATED). lazy: a tensor read
// from the mapping as it is used, whatever the mode (p == 0 for none).
// unused: tensors of ctx no one reads, neither placed nor read (with a
// warning). bufs gets the buffers allocated, ending with p == 0, and sizes
// the size of each; host_bytes the host buffer types' share, as --fit counts
// it. no_alloc: the tensors placed in buffers of no memory, nothing read
// (llama.cpp's no_alloc, to measure). gpu_dups: tensors of ctx kept off
// the GPU that its layers read too (the rope factors of a layer 0 left on
// the CPU): a copy of each in the GPU's buffer, read from the same data,
// into gpu_copies (llama.cpp's TENSOR_DUPLICATED, one per buffer type).
// the prefix of an owned model's tensors in their file (mtmd's layers of an mmproj, which
// llama.cpp renames without it), "" for a model's own
var name_prefix: u8[>..] = [];

fn load_weights<Progress: fn(f32)>(meta: gguf::Ctx, ctx: ggml::Ctx, path: const u8[:], wo: WeightOps, mode: i32, repack: bool, warn_overrides: bool, tied: ggml::Tensor, lazy: ggml::Tensor,
                unused: const ggml::Tensor[:], gpu_index: i64, gpu: const ggml::Tensor[:], output_gpu: bool,
                no_alloc: bool, bufs: ggml::Buffer[:], sizes: i64[:], host_bytes: i64&, output: ggml::Tensor&,
                gpu_dups: const ggml::Tensor[:], gpu_copies: ggml::Tensor[>..]&) -> bool {
    let n_bufs = min(bufs.len, sizes.len);
    let dev = ggml::dev_by_type(ggml::DEV_TYPE_CPU);
    // the buffer types: the CPU's extra ones (CPU_REPACK) when repack, the CPU's,
    // then the GPU's and its host one (pinned memory)
    var bufts: ggml::Buft[>..] = [];
    if repack {
        var extra: ggml::Buft[16] = [ggml::Buft { p: 0 }; 16];
        let n_extra = cpu_extra_bufts(extra[..5]);       // llama.cpp's list, at most 5 kept
        for k in n_extra { bufts.push(extra[k]); }
    }
    let cpu = bufts.len;
    bufts.push(ggml::dev_buffer_type(dev));
    var gpu_b = -1;
    var host_b = -1;
    if gpu_index >= 0 {
        let gdev = ggml::dev_get(gpu_index);
        gpu_b = bufts.len;
        bufts.push(ggml::dev_buffer_type(gdev));
        let host = ggml::dev_host_buffer_type(gdev);
        if host.p != 0 {
            host_b = bufts.len;
            bufts.push(host);
        }
    }
    let n = bufts.len;
    guard n_bufs >= n + 1 else { return false; }
    let use_mmap = mode == LOAD_MMAP || mode == LOAD_MMAP_MLOCK;
    // the buffer types a weight is offered, with the device asked of each
    // (make_cpu_buft_list, make_gpu_buft_list): the CPU layers' (the
    // input's, those not offloaded) and the GPU's, which ends with them
    var cpu_list: i64[>..] = [];
    var devs: ggml::Dev[>..] = [];
    for b in n { devs.push(dev); }
    if host_b >= 0 {
        cpu_list.push(host_b);
        devs[host_b] = ggml::dev_get(gpu_index);
    }
    for b in cpu { cpu_list.push(b); }
    cpu_list.push(cpu);
    var gpu_list: i64[>..] = [];
    if gpu_b >= 0 {
        gpu_list.push(gpu_b);
        devs[gpu_b] = ggml::dev_get(gpu_index);
    }
    for b in cpu_list { gpu_list.push(b); }
    // the first of list whose device runs op on t (select_weight_buft), -1
    // for none; its host buffer type the CPU's with mmap
    fn select(t: ggml::Tensor, op: WeightOp, list: const i64[:], sc: ggml::Tensor = ggml::NONE) -> i64 {
        for b in list {
            guard weight_supported(t, op, wo, bufts[b], devs[b], sc) else { continue; }
            return if b == host_b && use_mmap { cpu } else { b };
        }
        return -1;
    }
    let use_mlock = mode == LOAD_MLOCK || mode == LOAD_MMAP_MLOCK;

    // the tensors of ctx, the buffer type of each and where its data is in the file
    var ts: ggml::Tensor[>..] = [];
    var t0 = ggml::get_first_tensor(ctx);
    while t0.p != 0 {
        ts.push(t0);
        t0 = ggml::get_next_tensor(ctx, t0);
    }
    let n_tensors = ts.len;
    var pick: i64[>..] = [];
    var offs: i64[>..] = [];
    let data_offset = gguf::get_data_offset(meta);
    var size: i64[>..] = [];
    size.resize(n, 0);
    // the lazy tensor, read from the mapping as it is used (in CPU memory, a
    // group of its own: llama.cpp's lazy context)
    var lazy_i = -1;
    var lazy_size = 0;
    var tname: u8[>..] = [];
    // the scales of the products' weights (".scale", ".input_scale"): placed
    // where their weight is, after it (llama_model_loader::create_tensor)
    var scales: i64[>..] = [];
    var scaled: i64[>..] = [];      // the index in ts of each one's weight
    for t, i in ts {
        pick.push(cpu);
        tname.clear();
        ggml::tensor_name(t, tname);
        offs.push(data_offset + gguf::get_tensor_offset(meta, gguf::find_tensor(meta, tname)));
        if has_tensor(unused, t) {
            pick[i] = GROUP_UNUSED;
            continue;
        }
        // an owned model's tensor (mtmd's): its op by its name past the prefix, the
        // name llama.cpp gives it (mtmd_owned_llama_load)
        var oname: u8[>..] = [];
        oname.append(if name_prefix.len > 0 && starts_with(tname, name_prefix) { tname[name_prefix.len..] } else { tname[..] });
        var op = tensor_op(oname, wo.ssm_scan, wo.kpool_ape);
        let base = scale_base(oname);
        var sc = ggml::NONE;
        if (op == WeightOp.MulMat || op == WeightOp.MulMatId) && base.len > 0 {
            let w = ggml::get_tensor(ctx, str(name_prefix, base, ".weight"));
            let wi = if w.p != 0 && !has_tensor(unused, w) && takes_scale(base, wo.router_no_scale) { index_of(ts, w) } else { -1 };
            if wi >= 0 {
                scales.push(i);
                scaled.push(wi);
                continue;
            }
            op = WeightOp.Mul;      // a scale without its weight
        } else if (op == WeightOp.MulMat || op == WeightOp.MulMatId) && oname.len > 7 && oname[oname.len - 7..] == ".weight" &&
                  takes_scale(oname[..oname.len - 7], wo.router_no_scale) {
            sc = ggml::get_tensor(ctx, str(name_prefix, oname[..oname.len - 7], ".scale"));
        }
        // the lazy one in the CPU's (llama.cpp's lazy_read::buft)
        if t.p != lazy.p {
            pick[i] = select(t, op, if has_tensor(gpu, t) { gpu_list } else { cpu_list }, sc);
            guard pick[i] >= 0 else {
                write_stderr(str("llama_model_load: error loading model: failed to find a compatible buffer type for tensor ", tname, "\n"));
                return false;
            }
        }
        let align = ggml::buft_get_alignment(bufts[pick[i]]);
        let bytes = pad_align(ggml::buft_get_alloc_size(bufts[pick[i]], t), align);
        if t.p == lazy.p {
            lazy_i = i;
            lazy_size = bytes;
        } else {
            size[pick[i]] += bytes;
        }
    }
    for i, k in scales {
        // the CPU's extra buffer types (repack) only hold the layouts of their weights
        pick[i] = if pick[scaled[k]] < cpu { cpu } else { pick[scaled[k]] };
        let align = ggml::buft_get_alignment(bufts[pick[i]]);
        size[pick[i]] += pad_align(ggml::buft_get_alloc_size(bufts[pick[i]], ts[i]), align);
    }
    // a tied output, the token embeddings that get_rows reads, read by
    // mul_mat too: a copy of its own where that takes another buffer type
    // (llama.cpp's TENSOR_DUPLICATED), kept in a context of its own
    output = tied;
    // the copies (the tied output's, the GPU's), each with its buffer type and data
    var dups: ggml::Tensor[>..] = [];
    var dup_picks: i64[>..] = [];
    var dup_offs: i64[>..] = [];
    if tied.p != 0 {
        // the output layer's buffer type, picked as a weight of its layer
        // read by mul_mat is
        let dup_pick = select(tied, WeightOp.MulMat, if output_gpu { gpu_list } else { cpu_list });
        var tied_pick = cpu;
        var tied_offs = 0;
        for t, i in ts {
            if t.p == tied.p {
                tied_pick = pick[i];
                tied_offs = offs[i];
            }
        }
        if dup_pick != tied_pick {
            output = copy_of(tied, bufts[dup_pick], size[dup_pick]);
            dups.push(output);
            dup_picks.push(dup_pick);
            dup_offs.push(tied_offs);
        }
    }
    // one for each of gpu_dups, p == 0 where none is needed
    gpu_copies.clear();
    for src in gpu_dups {
        var d = ggml::NONE;
        for t, i in ts {
            guard gpu_b >= 0 && t.p == src.p && pick[i] != GROUP_UNUSED else { continue; }
            // picked as a weight of an offloaded layer, read by rope
            let b = select(src, WeightOp.Rope, gpu_list);
            guard b >= 0 && b != pick[i] else { continue; }
            d = copy_of(src, bufts[b], size[b]);
            dups.push(d);
            dup_picks.push(b);
            dup_offs.push(offs[i]);
        }
        gpu_copies.push(d);
    }
    host_bytes = lazy_size;
    for b in n {
        if ggml::buft_is_host(bufts[b]) { host_bytes += size[b]; }
    }
    // the buffers, by the name of their type (llama.cpp's ctx_map order)
    var by_name: i64[>..] = [];
    for b in n { by_name.push(b); }
    stable_sort(by_name) { x, y => compare(buft_label(bufts[x]), buft_label(bufts[y])) < 0 };

    // no_alloc (llama.cpp's memory-fit pass): a buffer of no memory for each
    // buffer type, given to its tensors so that graphs over them can be
    // measured, and the size it would take (the lazy tensor's in its type's,
    // as no mapping is made); nothing read
    if no_alloc {
        var nb = 0;
        for b in by_name {
            let bytes = size[b] + (if lazy_i >= 0 && pick[lazy_i] == b { lazy_size } else { 0 });
            guard bytes != 0 else { continue; }
            let buf = ggml::buft_alloc_buffer(bufts[b], 0);
            guard buf.p != 0 else { return false; }
            ggml::backend_buffer_set_usage(buf, BUFFER_USAGE_WEIGHTS);
            for t, i in ts {
                if pick[i] == b { tensor_set_buffer(t, buf); }
            }
            for d, k in dups { if dup_picks[k] == b { tensor_set_buffer(d, buf); } }
            if !quiet { show_buffer(buft_label(bufts[b]), bytes); }
            sizes[nb] = bytes;
            bufs[nb] = buf;
            nb++;
        }
        bufs[nb] = ggml::Buffer { p: 0 };
        return true;
    }

    // llama.cpp opens the file before it loads the tensors
    var dio_align = 1;
    let dio = if mode == LOAD_DIO { dio_open(path, dio_align) } else { 0 };
    let mode_names = ["none", "mmap", "mlock", "mmap+mlock", "dio"];
    if !quiet {
        write_stderr(str("load_tensors: loading model tensors, this can take a while... (load_mode = ", mode_names[mode], ")\n"));
        for t, i in ts {
            guard pick[i] == GROUP_UNUSED else { continue; }
            tname.clear();
            ggml::tensor_name(t, tname);
            write_stderr(str("model has unused tensor ", tname, " (size = ", ggml::nbytes(t), " bytes) -- ignoring\n"));
        }
    }
    if warn_overrides && use_mmap && !quiet {
        write_stderr("llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance\n");
    }
    if lazy_i >= 0 && !quiet {
        tname.clear();
        ggml::tensor_name(lazy, tname);
        write_stderr(str("add: tensor ", tname, " (size = ", ggml::nbytes(lazy) / 1024 / 1024, " MiB) lazy read enabled\n"));
        write_stderr(str("load_tensors: enabling prefetch for '", tname, "'\n"));
    }
    var ok = true;
    var map_lock: u64 = 0;
    // mapped with mmap, or for the lazy tensor whatever the mode
    if use_mmap || lazy_i >= 0 {
        let lazy_first = if lazy_i >= 0 { offs[lazy_i] } else { 0 };
        let lazy_last = if lazy_i >= 0 { offs[lazy_i] + ggml::nbytes(lazy) } else { 0 };
        map_addr = map_file(path, map_size, use_mmap, lazy_first, lazy_last);
        ok = map_addr != 0;
        if ok && use_mlock && use_mmap {
            map_lock = mlock_new(map_addr);
            locks.push(map_lock);
        }
    }

    // each tensor's group: its buffer type, or GROUP_LAZY
    var group: i64[>..] = [];
    for i in n_tensors { group.push(if i == lazy_i { GROUP_LAZY } else { pick[i] }); }
    var nb = 0;
    var shown_name: u8[>..] = [];    // each name ended by a NUL
    var shown_size: i64[>..] = [];
    for b in by_name {
        guard ok else { break; }
        guard size[b] != 0 else { continue; }
        if use_mmap && b == cpu {
            ok = map_group(ts, offs, group, cpu, shown_name, shown_size);
            continue;
        }
        // the buffer type's tensors in ctx order (the copies last), placed in
        // buffers of at most its max size, as ggml_backend_alloc_ctx_tensors_from_buft does
        var placed: ggml::Tensor[>..] = [];
        for t, j in ts {
            if pick[j] == b && j != lazy_i { placed.push(t); }
        }
        for d, k in dups { if dup_picks[k] == b { placed.push(d); } }
        let buf = buft_alloc_buffer_n(bufts[b], placed);
        ok = buf.p != 0;
        guard ok else { break; }
        ggml::backend_buffer_set_usage(buf, BUFFER_USAGE_WEIGHTS);
        // mlock: the buffer's weights locked, when it is host memory
        if use_mlock && !use_mmap && ggml::backend_buffer_is_host(buf) {
            let lock = mlock_new(ggml::backend_buffer_get_base(buf));
            mlock_grow(lock, size[b]);
            if locks.len < 16 { locks.push(lock); }
        }
        shown_name.append(buft_label(bufts[b]));
        shown_name.push(0);
        shown_size.push(size[b]);
        sizes[nb] = size[b];
        bufs[nb] = buf;
        nb++;
    }
    // the lazy context comes after the others
    if ok && lazy_i >= 0 { ok = map_group(ts, offs, group, GROUP_LAZY, shown_name, shown_size); }
    bufs[nb] = ggml::Buffer { p: 0 };
    if !quiet {
        var at = 0;
        for s in shown_size {
            var e = at;
            while shown_name[e] != 0 { e++; }
            show_buffer(shown_name[at..e], s);
            at = e + 1;
        }
    }

    // the data, with Progress(the share read) before each tensor and 1 at the end
    // (load_all_data's progress_callback)
    var size_data: i64 = 0;
    for t, i in ts { if pick[i] != GROUP_UNUSED { size_data += ggml::nbytes(t); } }
    for d in dups { size_data += ggml::nbytes(d); }
    var size_done: i64 = 0;
    fn step(t: ggml::Tensor) {
        Progress((size_done as f32) / (size_data as f32));
        size_done += ggml::nbytes(t);
    }
    if ok && use_mmap {
        var used_first: i64 = -1;
        var used_last: i64 = 0;
        for t, i in ts {
            let nt = ggml::nbytes(t);
            let data = map_addr + offs[i] as u64;
            guard pick[i] != GROUP_UNUSED else { continue; }
            step(t);
            if pick[i] != cpu {
                ggml::backend_tensor_set_ptr(t, data, 0, nt);
                continue;
            }
            place(t, data);
            // locking a lazy tensor would fault all of it in, which is what lazy avoids
            if map_lock != 0 && i != lazy_i { mlock_grow(map_lock, offs[i] + nt); }
            if used_first < 0 || offs[i] < used_first { used_first = offs[i]; }
            if offs[i] + nt > used_last { used_last = offs[i] + nt; }
        }
        for d, k in dups {
            step(d);
            ggml::backend_tensor_set_ptr(d, map_addr + dup_offs[k] as u64, 0, ggml::nbytes(d));
        }
        // the pages the weights in place do not use: the metadata, and those copied out
        unmap_fragment(map_addr, map_size, 0, if used_first < 0 { 0 } else { used_first });
        if used_last != 0 { unmap_fragment(map_addr, map_size, used_last, map_size); }
    } else if ok {
        let f = if dio != 0 { 0 } else { gguf::file_open(path) };
        ok = dio != 0 || f != 0;
        // the tensors of ctx and the copy, with where their data is; the lazy one stays in the mapping
        var reads: ggml::Tensor[>..] = [];
        var at: i64[>..] = [];
        for t, i in ts {
            if i == lazy_i {
                step(t);
                place(t, map_addr + offs[i] as u64);
                continue;
            }
            guard pick[i] != GROUP_UNUSED else { continue; }
            reads.push(t);
            at.push(offs[i]);
        }
        for d, k in dups {
            reads.push(d);
            at.push(dup_offs[k]);
        }
        for t, r in reads {
            guard ok else { break; }
            step(t);
            ok = if dio != 0 { dio_read_tensor(dio, t, at[r], dio_align) } else { gguf::file_read_tensor(f, t, at[r]) };
        }
        if f != 0 { gguf::file_close(f); }
    }
    if dio != 0 { dio_close(dio); }
    if ok { Progress(1.0); }
    return ok;
}

// ~llama_model: the weights' buffers (bufs, ended by p == 0), those over
// the mapping, the memory locked and the mapping, so that another model can
// be loaded.
fn free_weights(bufs: ggml::Buffer[:]) {
    for k in bufs.len {
        guard bufs[k].p != 0 else { break; }
        ggml::backend_buffer_free(bufs[k]);
        bufs[k] = ggml::Buffer { p: 0 };
    }
    for buf in mapped { ggml::backend_buffer_free(buf); }
    mapped.clear();
    for l in locks { mlock_free(l); }
    locks.clear();
    if map_addr != 0 {
        unmap_file(map_addr, map_size);
        map_addr = 0;
        map_size = 0;
    }
}

// llama_prefetch_rows: the pages of these rows of t, a matrix in host
// memory (a lazy tensor's), read ahead.
fn prefetch_rows(t: ggml::Tensor, rows: const i32[:]) {
    guard t.p != 0 && rows.len > 0 else { return; }
    let data = tensor_data(t);
    let buf = tensor_buffer(t);
    guard data != 0 && buf.p != 0 && ggml::backend_buffer_is_host(buf) else { return; }
    let row_bytes = ggml::row_size(ggml::tensor_type(t), ggml::ne(t, 0));
    let nb1 = ggml::nb(t, 1);
    var addr: u64[>..] = [];
    var size: i64[>..] = [];
    for r in rows {
        let row: i64 = r;
        addr.push(data + (row * nb1) as u64);
        size.push(row_bytes);
    }
    prefetch(addr, size);
}

// A copy of t, its name too, in a context of its own, for buffer type buft;
// its size added to size.
fn copy_of(t: ggml::Tensor, buft: ggml::Buft, size: i64&) -> ggml::Tensor {
    let d = ggml::dup_tensor(ggml::init(ggml::tensor_overhead(), true), t);
    var name: u8[>..] = [];
    ggml::tensor_name(t, name);
    ggml::set_name(d, name);
    size += pad_align(ggml::buft_get_alloc_size(buft, d), ggml::buft_get_alignment(buft));
    return d;
}

fn has_tensor(ts: const ggml::Tensor[:], t: ggml::Tensor) -> bool {
    for x in ts { if x.p == t.p { return true; } }
    return false;
}

// GGML_PAD
fn pad_align(x: i64, n: i64) -> i64 { (x + n - 1) / n * n }
