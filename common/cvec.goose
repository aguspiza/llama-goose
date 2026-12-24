// Control vectors: their files read and summed, then set in the context, as
// common_init_from_params does with --control-vector.
// port-of: common/common.cpp (common_control_vector_load, common_control_vector_load_one)
import std;
import ggml from "../ggml";
import ggml.gguf;
import llama.model;
import llama.context;
import .arg;
import .number;
namespace cvec;

fn err(msg: const u8[:]) { write_stderr(str("cmn  common_contr: ", msg, "\n")); }

// common_control_vector_load_one: a file's direction tensors, each layer's
// at (layer - 1) * n_embd, times the strength; n_embd -1 if they are not
// right (the reason written).
fn load_one(fname: const u8[:], strength: f32, n_layer: i64, data: f32[>..]&) -> i64 {
    var n_embd = -1;
    var ctx = ggml::Ctx { p: 0 };
    let meta = gguf::init_with_tensors(fname, false, ctx);
    if meta.p == 0 {
        err(str("failed to load control vector file from ", fname));
        return -1;
    }
    let n_tensors = gguf::get_n_tensors(meta);
    if n_tensors == 0 { write_stderr(str("cmn  common_contr: no direction tensors found in ", fname, "\n")); }
    for i in n_tensors {
        var name: u8[>..] = [];
        gguf::get_tensor_name(meta, i, name);
        // "direction.N": its layer, -1 if not that
        var layer_idx = -1;
        let dot = find(name, ".");
        if dot >= 0 && name[..dot] == "direction" {
            // std::stoi: what it cannot read is -1
            var ok: i64 = 0;
            let n = number::c_stoi(name[dot + 1..], 10, ok);
            layer_idx = if ok != 0 { n } else { -1 };
        }
        if layer_idx < 0 {
            err(str("invalid/unparsable direction tensor layer index in ", fname));
            n_embd = -1;
            break;
        } else if layer_idx == 0 {
            err(str("invalid (zero) direction tensor layer index in ", fname));
            n_embd = -1;
            break;
        } else if layer_idx > n_layer {
            err(str("direction tensor layer index ", layer_idx, " exceeds the model layer count ", n_layer, " in ", fname));
            n_embd = -1;
            break;
        }
        let t = ggml::get_tensor(ctx, name);
        if ggml::tensor_type(t) != ggml::TYPE_F32 {
            err(str("invalid (non-F32) direction tensor type in ", fname));
            n_embd = -1;
            break;
        }
        if ggml::n_dims(t) != 1 {
            err(str("invalid (non-1D) direction tensor shape in ", fname));
            n_embd = -1;
            break;
        }
        let ne = ggml::nelements(t);
        if n_embd == -1 {
            n_embd = ne;
        } else if ne != n_embd {
            err(str("direction tensor in ", fname, " does not match previous dimensions"));
            n_embd = -1;
            break;
        }
        // extended to the layer if need be; layer 1's first (none for layer 0)
        if data.len < n_embd * layer_idx { data.resize(n_embd * layer_idx, 0.0); }
        var src: f32[>..] = [];
        src.resize(n_embd, 0.0);
        ggml::read_f32(t, src);
        let at = n_embd * (layer_idx - 1);
        for v, j in src { data[at + j] += v * strength; }
    }
    if n_embd == -1 {
        write_stderr(str("cmn  common_contr: skipping ", fname, " due to invalid direction tensors\n"));
        data.clear();
    }
    gguf::free(meta);
    ggml::free(ctx);
    return n_embd;
}

// common_control_vector_load: the files' directions summed; n_embd -1 if one is not right.
fn load(n_layer: i64, data: f32[>..]&) -> i64 {
    var n_embd = -1;
    var start = 0;
    var k = 0;
    for ch, i in arg::params.control_vectors {
        guard ch == 0 else { continue; }
        let fname = arg::params.control_vectors[start..i];
        start = i + 1;
        var cur: f32[>..] = [];
        let n = load_one(fname, arg::params.control_strengths[k], n_layer, cur);
        k++;
        if n == -1 {
            n_embd = -1;
            break;
        }
        if n_embd != -1 && n_embd != n {
            err(str("control vectors in ", fname, " does not match previous dimensions"));
            n_embd = -1;
            break;
        }
        if n_embd == -1 {
            n_embd = n;
            data.clear();
            data.append(cur);
        } else {
            if data.len < cur.len { data.resize(cur.len, 0.0); }
            for v, j in cur { data[j] += v; }
        }
    }
    if n_embd == -1 {
        err("no valid control vector files passed");
        data.clear();
    }
    return n_embd;
}

// common_init_from_params' control vectors, after the context: false if they
// cannot be set, and it returns there (no warmup), the context without them.
fn apply(m: model::Model&) -> bool {
    guard arg::params.control_vectors.len > 0 else { return true; }
    let n_layer = m.hp.n_layer as i64;
    // the defaults written back, as into the params common_init_from_params takes (the server's
    // disk cache names its files with them)
    if arg::params.control_vector_layer_start <= 0 { arg::params.control_vector_layer_start = 1; }
    if arg::params.control_vector_layer_end <= 0 { arg::params.control_vector_layer_end = n_layer; }
    let start = arg::params.control_vector_layer_start;
    let end = arg::params.control_vector_layer_end;
    var data: f32[>..] = [];
    let n_embd = load(n_layer, data);
    guard n_embd != -1 else { return false; }
    return context::set_cvec(m, data, n_embd, start, end);
}
