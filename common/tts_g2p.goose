// tiny-voca's unknown-word model (g2p.py of dizione): the letters of a word
// (a-z and ', others skipped) into CMUdict phonemes, a bidirectional GRU
// over two positions per letter, read greedily as CTC. Its weights are the
// mmproj's, set by mtmd when it loads one; the TTS templates reach it through
// tts_g2p(word), which gives none without them.
// port-of: tools/mtmd/models/tiny-voca.cpp (g2p, tiny_voca_gru)
import std;
import math;
namespace tts_g2p;

let N_SLOT = 2;      // positions per letter
let N_LETTER = 27;
let N_SYMBOL = 69;
let LETTERS = "abcdefghijklmnopqrstuvwxyz'";
let SYMBOLS = ["AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1", "AO2", "AW0", "AW1", "AW2", "AY0", "AY1", "AY2",
               "B", "CH", "D", "DH", "EH0", "EH1", "EH2", "ER0", "ER1", "ER2", "EY0", "EY1", "EY2", "F", "G", "HH",
               "IH0", "IH1", "IH2", "IY0", "IY1", "IY2", "JH", "K", "L", "M", "N", "NG", "OW0", "OW1", "OW2", "OY0", "OY1", "OY2",
               "P", "R", "S", "SH", "T", "TH", "UH0", "UH1", "UH2", "UW0", "UW1", "UW2", "V", "W", "Y", "Z", "ZH"];

// the weights: width and hidden sizes, the letters' and slots' embeddings, each GRU
// direction's four tensors one after another (layer by layer, forward then reverse),
// the output layer
var n_width = 0;
var n_hidden = 0;
var embd: f32[>..] = [];
var slot: f32[>..] = [];
var w_ih: f32[>..] = [];
var w_hh: f32[>..] = [];
var b_ih: f32[>..] = [];
var b_hh: f32[>..] = [];
var n_dirs = 0;
var out_w: f32[>..] = [];
var out_b: f32[>..] = [];

fn clear() {
    n_width = 0;
    n_hidden = 0;
    n_dirs = 0;
    embd.clear();
    slot.clear();
    w_ih.clear();
    w_hh.clear();
    b_ih.clear();
    b_hh.clear();
    out_w.clear();
    out_b.clear();
}

fn loaded() -> bool { n_width > 0 && n_dirs > 0 }

// One direction d of a GRU layer over x [n, n_in] -> y [n, n_hidden], written at column
// offset of rows of width stride. The products summed in double and rounded once, as
// llama.cpp does to keep close to the reference's float32 (two symbols can be almost as
// likely).
fn gru(d: i64, x: const f32[:], n: i64, n_in: i64, reverse: bool, y: f32[:], offset: i64, stride: i64) {
    let h = n_hidden;
    let h3 = 3 * h;
    // the input weights of direction d: those of the directions before it
    var ih0 = 0;
    for k in d { ih0 += (if k < 2 { n_width } else { 2 * h }) * h3; }
    let wi = w_ih[ih0..ih0 + n_in * h3];
    let wh = w_hh[d * h * h3..(d + 1) * h * h3];
    let bi = b_ih[d * h3..(d + 1) * h3];
    let bh = b_hh[d * h3..(d + 1) * h3];
    var inp: f32[>..] = [];
    inp.resize(n * h3, 0.0);
    for t in n {
        for r in h3 {
            var acc: f64 = 0.0;
            for c in n_in { acc += wi[r * n_in + c] as f64 * x[t * n_in + c] as f64; }
            inp[t * h3 + r] = acc as f32 + bi[r];
        }
    }
    var state: f32[>..] = [];
    state.resize(h, 0.0);
    var rec: f32[>..] = [];
    rec.resize(h3, 0.0);
    for s in n {
        let t = if reverse { n - 1 - s } else { s };
        for r in h3 {
            var acc: f64 = 0.0;
            for c in h { acc += wh[r * h + c] as f64 * state[c] as f64; }
            rec[r] = acc as f32 + bh[r];
        }
        let i0 = t * h3;
        for k in h {
            let reset: f32 = 1.0 / (1.0 + exp(-(inp[i0 + k] + rec[k])));
            let update: f32 = 1.0 / (1.0 + exp(-(inp[i0 + h + k] + rec[h + k])));
            let cand = tanh(inp[i0 + 2 * h + k] + reset * rec[2 * h + k]);
            state[k] = (1.0 - update) * cand + update * state[k];
        }
        for k in h { y[t * stride + offset + k] = state[k]; }
    }
}

// The phonemes of word, separated by spaces; "" without a model or a letter.
fn g2p(word: const u8[:], out: u8[>..]&) {
    out.clear();
    guard loaded() else { return; }
    let w = n_width;
    let h = n_hidden;
    var ids: i64[>..] = [];
    for ch in word {
        let c = if ch >= 'A' && ch <= 'Z' { ch + 32 } else { ch };
        for l, i in LETTERS { if l == c { ids.push(i + 1); } }
    }
    guard ids.len > 0 else { return; }
    // each letter takes N_SLOT positions: its embedding plus the slot's
    let n = ids.len * N_SLOT;
    var x: f32[>..] = [];
    x.resize(n * w, 0.0);
    for id, l in ids {
        for s in N_SLOT {
            let row = (l * N_SLOT + s) * w;
            for c in w { x[row + c] = embd[id * w + c] + slot[s * w + c]; }
        }
    }
    var n_in = w;
    var d = 0;
    while d + 1 < n_dirs {
        var y: f32[>..] = [];
        y.resize(n * 2 * h, 0.0);
        gru(d, x, n, n_in, false, y, 0, 2 * h);
        gru(d + 1, x, n, n_in, true, y, h, 2 * h);
        x.clear();
        x.append(y);
        n_in = 2 * h;
        d += 2;
    }
    // CTC, read greedily: a label repeated, or the blank (0), is no new symbol
    var prev = 0;
    for t in n {
        var best = 0;
        var best_v: f32 = -1.0 / 0.0;
        for k in N_SYMBOL + 1 {
            var sum: f64 = 0.0;
            for c in n_in { sum += out_w[k * n_in + c] as f64 * x[t * n_in + c] as f64; }
            let acc = sum as f32 + out_b[k];
            if acc > best_v {
                best_v = acc;
                best = k;
            }
        }
        if best != prev && best != 0 {
            if out.len > 0 { out.push(' '); }
            out.append(SYMBOLS[best - 1]);
        }
        prev = best;
    }
}
