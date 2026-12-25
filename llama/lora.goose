// LoRA adapters (llama_adapter_lora): each adapter's pairs of low-rank
// matrices, A and B, for the weights it names, read from its GGUF file into
// a buffer of the weight's buffer type; and the adapters a context applies,
// with their scales (llama_set_adapters_lora). The graph adds
// scale * B (A x) to each product with such a weight (context::mm).
// port-of: src/llama-adapter.cpp (llama_adapter_lora)
import std;
import ffi;
import ggml from "../ggml";
import ggml.gguf;
import .model;
import .weights;
namespace lora;

// A weight's pair in an adapter: the model's tensor, its A and B.
struct Pair { w: ggml::Tensor, a: ggml::Tensor, b: ggml::Tensor }

var pairs: Pair[>..] = [];
var by_weight = dictionary<i64, i64> {};   // (adapter << 48) + the weight's address -> its pair
var alpha: f32[>..] = [];                  // each adapter's (0: none)
var n_pairs: i64[>..] = [];
var task_names: u8[>..] = [];              // adapter.lora.task_name and prompt_prefix, each ended by a NUL
var prompt_prefixes: u8[>..] = [];
var alora_at: i64[>..] = [];               // aLoRA: each adapter's invocation tokens, from alora_at[k], alora_n[k] of them
var alora_n: i64[>..] = [];
var alora_tokens: i32[>..] = [];
var ctxs: ggml::Ctx[>..] = [];
var bufs: ggml::Buffer[>..] = [];

// The adapters applied, with their scales (llama_adapter_loras), none of 0.
var active: i64[>..] = [];
var active_scale: f32[>..] = [];

fn n_adapters() -> i64 { alpha.len }

// The adapters' buffers and tensors, forgotten with them, so that another
// model can be loaded (llama.cpp frees them with their model).
fn free_all() {
    for b in bufs { ggml::backend_buffer_free(b); }
    for x in ctxs { ggml::free(x); }
    bufs.clear();
    ctxs.clear();
    pairs.clear();
    by_weight.clear();
    alpha.clear();
    n_pairs.clear();
    task_names.clear();
    prompt_prefixes.clear();
    alora_at.clear();
    alora_n.clear();
    alora_tokens.clear();
    active.clear();
    active_scale.clear();
}

// The nodes their products add to a graph (llama_adapter_lora::get_n_nodes):
// every pair of every adapter, a and b, the scale, the add, two products.
fn n_nodes() -> i64 { pairs.len * 6 }

fn key(ad: i64, w: ggml::Tensor) -> i64 { (ad << 48) + w.p }

// The pair of adapter ad for weight w, -1 if it has none.
fn find(ad: i64, w: ggml::Tensor) -> i64 {
    let k = by_weight.get(key(ad, w));
    return if k { k } else { -1 };
}

// llama_adapter_lora_weight::get_scale
fn scale_of(ad: i64, p: Pair, adapter_scale: f32) -> f32 {
    let rank = ggml::ne(p.b, 0) as f32;
    return if alpha[ad] != 0.0 { adapter_scale * alpha[ad] / rank } else { adapter_scale };
}

// llama_set_adapters_lora: the adapters, by number, and their scales; those
// of scale 0 are left out. False if they are the ones already applied
// (adapters_lora_are_same), true if the graph has to change.
fn set_active(ads: const i64[:], scales: const f32[:]) -> bool {
    var n_non_zero = 0;
    var same = true;
    for ad, i in ads {
        if scales[i] == 0.0 { continue; }
        n_non_zero++;
        var k = 0;
        while k < active.len && active[k] != ad { k++; }
        if k == active.len || active_scale[k] != scales[i] { same = false; }
    }
    if same && n_non_zero == active.len { return false; }
    active.clear();
    active_scale.clear();
    for ad, i in ads {
        if scales[i] != 0.0 {
            active.push(ad);
            active_scale.push(scales[i]);
        }
    }
    return true;
}

fn ends_with_s(s: const u8[:], suffix: const u8[:]) -> bool {
    s.len >= suffix.len && s[s.len - suffix.len..] == suffix
}

fn meta_str(meta: gguf::Ctx, key: const u8[:], out: u8[>..]&) {
    let id = gguf::find_key(meta, key);
    if id >= 0 { gguf::get_val_str(meta, id, out); }
}

// llama_adapter_lora_init: the adapter of path for model m, its number; -1
// with llama.cpp's error written when it cannot be loaded.
fn init(m: model::Model&, path: const u8[:]) -> i64 {
    // (its INFO lines, like this one's "loading lora adapter", are not written: llama.cpp's
    // programs leave them out at the default verbosity)
    guard file_exists(path) else {
        write_stderr(str("llama_adapter_lora_init: failed to open '", path, "': No such file or directory\n"));
        return -1;
    }
    var why: u8[>..] = [];
    let ad = init_impl(m, path, why);
    if ad < 0 {
        write_stderr(str("llama_adapter_lora_init_from_file_ptr: failed to apply lora adapter: ", why, "\n"));
    }
    return ad;
}

// llama_adapter_lora_init_impl: -1 and why if the file is not a LoRA
// adapter of the model's.
fn init_impl(m: model::Model&, path: const u8[:], why: u8[>..]&) -> i64 {
    var ctx = ggml::Ctx { p: 0 };
    let meta = gguf::init_with_tensors(path, true, ctx);
    guard meta.p != 0 else { why.append("failed to load lora adapter from file"); return -1; }
    let ad = load(m, path, meta, ctx, why);
    ggml::free(ctx);
    gguf::free(meta);
    return ad;
}

fn load(m: model::Model&, path: const u8[:], meta: gguf::Ctx, ctx: ggml::Ctx, why: u8[>..]&) -> i64 {
    // the metadata (its dump is not written, as the model's is not)
    var general_type: u8[>..] = [];
    meta_str(meta, "general.type", general_type);
    guard general_type == "adapter" else { why.append(str("expect general.type to be 'adapter', but got: ", general_type)); return -1; }
    var arch: u8[>..] = [];
    var model_arch: u8[>..] = [];
    meta_str(meta, "general.architecture", arch);
    meta_str(m.meta, "general.architecture", model_arch);
    guard arch == model_arch else { why.append("model arch and LoRA arch mismatch"); return -1; }
    var adapter_type: u8[>..] = [];
    meta_str(meta, "adapter.type", adapter_type);
    guard adapter_type == "lora" else { why.append(str("expect adapter.type to be 'lora', but got: ", adapter_type)); return -1; }
    let id_alpha = gguf::find_key(meta, "adapter.lora.alpha");
    let a_alpha: f32 = if id_alpha >= 0 { gguf::get_val_f32(meta, id_alpha) } else { 0.0 };
    let id_alora = gguf::find_key(meta, "adapter.alora.invocation_tokens");
    var alora: i32[>..] = [];
    if id_alora >= 0 {
        guard gguf::get_kv_type(meta, id_alora) == gguf::ARRAY else { why.append("invalid gguf type for adapter.alora.invocation_tokens"); return -1; }
        guard gguf::get_arr_type(meta, id_alora) == gguf::UINT32 else { why.append("invalid gguf element type for adapter.alora.invocation_tokens"); return -1; }
        alora.resize(gguf::get_arr_n(meta, id_alora), 0);
        gguf::get_arr_i32(meta, id_alora, alora);
    }

    // the pairs, by the weight's name (llama.cpp's std::map: sorted)
    var names: u8[>..] = [];     // each ended by a NUL
    var name_at: i64[>..] = [];
    var pa: ggml::Tensor[>..] = [];
    var pb: ggml::Tensor[>..] = [];
    var tname: u8[>..] = [];
    var t = ggml::get_first_tensor(ctx);
    while t.p != 0 {
        tname.clear();
        ggml::tensor_name(t, tname);
        let is_a = ends_with_s(tname, ".lora_a");
        let is_b = ends_with_s(tname, ".lora_b");
        if is_a || is_b {
            let base = tname[..tname.len - 7];
            var k = 0;
            while k < name_at.len && cstr_at(names, name_at[k]) != base { k++; }
            if k == name_at.len {
                name_at.push(names.len);
                names.append(base);
                names.push(0);
                pa.push(ggml::Tensor { p: 0 });
                pb.push(ggml::Tensor { p: 0 });
            }
            if is_a { pa[k] = t; } else { pb[k] = t; }
        } else if !ends_with_s(tname, "_norm.weight") {
            why.append(str("LoRA tensor '", tname, "' has unexpected suffix"));
            return -1;
        }
        t = ggml::get_next_tensor(ctx, t);
    }
    var order: i64[>..] = [];
    for k in name_at.len { order.push(k); }
    sort(order) { x, y => compare(cstr_at(names, name_at[x]), cstr_at(names, name_at[y])) < 0 };

    // the CPU's extra buffer types (repacking), which LoRA tensors do not take
    var extra: ggml::Buft[16] = [ggml::Buft { p: 0 }; 16];
    let n_extra = llama::cpu_extra_bufts(extra[..5]);
    let cpu_buft = ggml::dev_buffer_type(ggml::dev_by_type(ggml::DEV_TYPE_CPU));

    // a context for each buffer type, in the order of their addresses (llama.cpp's std::map)
    var bufts: ggml::Buft[>..] = [];
    var bctxs: ggml::Ctx[>..] = [];
    var ws: ggml::Tensor[>..] = [];
    var da: ggml::Tensor[>..] = [];
    var db: ggml::Tensor[>..] = [];
    let n_tensors = gguf::get_n_tensors(meta);
    for k in order {
        let name = cstr_at(names, name_at[k]);
        let a = pa[k];
        let b = pb[k];
        let is_token_embd = ends_with_s(name, "token_embd.weight");
        guard a.p != 0 && b.p != 0 else { why.append(str("LoRA tensor pair for '", name, "' is missing one component")); return -1; }
        let w = ggml::get_tensor(m.ctx, name);
        guard w.p != 0 else { why.append(str("LoRA tensor '", name, "' does not exist in base model (hint: maybe wrong base model?)")); return -1; }
        var buft = ggml::backend_buffer_get_type(llama::tensor_buffer(w));
        for e in extra[..n_extra] {
            if e.p == buft.p {
                write_stderr(str("llama_adapter_lora_init_impl: lora for '", name, "' cannot use buft '",
                                 llama::cstr(ggml::buft_name(buft)), "', fallback to CPU\n"));
                buft = cpu_buft;
                break;
            }
        }
        var j = 0;
        while j < bufts.len && bufts[j].p != buft.p { j++; }
        if j == bufts.len {
            bufts.push(buft);
            bctxs.push(ggml::init(n_tensors * ggml::tensor_overhead(), true));
        }
        // the shapes
        if is_token_embd {
            // B not transposed, A and B the other way round (inp_embd)
            guard ggml::ne(w, 0) == ggml::ne(b, 1) && ggml::ne(w, 1) == ggml::ne(a, 1) else {
                why.append(str("tensor '", name, "' has incorrect shape (hint: maybe wrong base model?)"));
                return -1;
            }
        } else {
            guard ggml::ne(w, 0) == ggml::ne(a, 0) && ggml::ne(w, 1) == ggml::ne(b, 1) else {
                why.append(str("tensor '", name, "' has incorrect shape (hint: maybe wrong base model?)"));
                return -1;
            }
            guard ggml::ne(a, 1) == ggml::ne(b, 0) else {
                why.append("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
                return -1;
            }
            guard ggml::ne(w, 2) == ggml::ne(a, 2) && ggml::ne(w, 2) == ggml::ne(b, 2) else {
                why.append(str("tensor '", name, "' has incorrect expert count (hint: maybe wrong base model?)"));
                return -1;
            }
        }
        let ta = ggml::dup_tensor(bctxs[j], a);
        let tb = ggml::dup_tensor(bctxs[j], b);
        tname.clear(); ggml::tensor_name(a, tname); ggml::set_name(ta, tname);
        tname.clear(); ggml::tensor_name(b, tname); ggml::set_name(tb, tname);
        ws.push(w);
        da.push(ta);
        db.push(tb);
    }

    // the buffers, then the data, read from the file
    var order_b: i64[>..] = [];
    for j in bufts.len { order_b.push(j); }
    sort(order_b) { x, y => bufts[x].p < bufts[y].p };
    var new_bufs: ggml::Buffer[>..] = [];
    for j in order_b {
        let buf = ggml::backend_alloc_ctx_tensors_from_buft(bctxs[j], bufts[j]);
        guard buf.p != 0 else { why.append("failed to allocate buffer for lora adapter\n"); return -1; }
        new_bufs.push(buf);
    }
    let f = gguf::file_open(path);
    let data_offset = gguf::get_data_offset(meta);
    fn read(src: ggml::Tensor, dst: ggml::Tensor) -> bool {
        tname.clear();
        ggml::tensor_name(src, tname);
        let off = data_offset + gguf::get_tensor_offset(meta, gguf::find_tensor(meta, tname));
        if gguf::file_read_tensor(f, dst, off) { return true; }
        why.append(str("LoRA tensor '", tname, "' data is not within the file bounds, file is corrupted or incomplete"));
        return false;
    }
    var ok = true;
    for k, i in order {
        ok = ok && read(pa[k], da[i]) && read(pb[k], db[i]);
    }
    gguf::file_close(f);
    guard ok else { return -1; }

    // the adapter, registered
    let ad = alpha.len;
    alpha.push(a_alpha);
    n_pairs.push(ws.len);
    meta_str(meta, "adapter.lora.task_name", task_names);
    task_names.push(0);
    meta_str(meta, "adapter.lora.prompt_prefix", prompt_prefixes);
    prompt_prefixes.push(0);
    alora_at.push(alora_tokens.len);
    alora_n.push(alora.len);
    alora_tokens.append(alora);
    for w, i in ws {
        by_weight.insert(key(ad, w), pairs.len);
        pairs.push(Pair { w: w, a: da[i], b: db[i] });
    }
    for c in bctxs { ctxs.push(c); }
    for b in new_bufs { bufs.push(b); }
    return ad;
}

// The text that starts at at in s, up to its NUL.
fn cstr_at(s: const u8[:], at: i64) -> const u8[:] {
    var e = at;
    while s[e] != 0 { e++; }
    return s[at..e];
}
