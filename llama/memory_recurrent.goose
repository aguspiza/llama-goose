// The recurrent memory's cells (llama_memory_recurrent): a state per cell,
// a cell per sequence or shared by several, each sequence's last cell its
// tail. find_slot gives a ubatch's sequences consecutive cells from head,
// copying a state into an empty cell where a sequence shares its own, and
// says which cell each reads its state from (src0) and which is set to zero
// for those with none (rs_z). Without rollback snapshots (n_rs_seq 0): a
// state cannot go back, only be dropped whole.
// port-of: src/llama-memory-recurrent.cpp
import std;
namespace rec;

// mem_cell: pos the last position written, src the cell its state is read
// from (-1 none, set to zero), tail (in a sequence's own cell) the cell of
// its last state, seqs a bit per sequence
struct Cell { pos: i64 = -1, src: i64 = -1, src0: i64 = -1, tail: i64 = -1, seqs: u64 = 0 }

var cells: Cell[>..] = [];
var size = 1;
var n_seq_max = 1;
var head = 0;
var used = 0;
var n = 0;          // the cells of the last slot, from head
var rs_z = -1;      // the cell set to zero for the states read from none, -1 none

fn is_empty(c: Cell) -> bool { c.seqs == 0 }
fn has_seq(c: Cell, s: i64) -> bool { c.seqs & ((1 as u64) << s) != 0 }

// llama_memory_recurrent: max(1, n_seq_max) cells
fn init(seq_max: i64) {
    n_seq_max = seq_max;
    size = max(1, seq_max);
    cells.clear();
    for _ in size { cells.push(Cell { .. }); }
    head = 0;
    used = 0;
    n = 0;
    rs_z = -1;
}

fn clear() {
    for i in size { cells[i] = Cell { .. }; }
    head = 0;
    used = 0;
}

let POS_MAX: i64 = 2147483647;

// seq_rm: the states of seq s at positions p0..p1 dropped (s < 0: every
// sequence's); false when only the end of one would go (it cannot go back)
fn seq_rm(s: i64, p0_in: i64, p1_in: i64) -> bool {
    var new_head = size;
    let p0 = if p0_in < 0 { 0 } else { p0_in };
    let p1 = if p1_in < 0 { POS_MAX } else { p1_in };
    if s >= n_seq_max { return false; }
    if s >= size { return false; }
    if s >= 0 {
        let tail_id = cells[s].tail;
        if tail_id >= 0 {
            let cell = cells[tail_id];
            // a partial rollback: no snapshots to go back to
            if 0 < p0 && p0 <= cell.pos && p1 > cell.pos { return false; }
            if p0 <= cell.pos && cell.pos < p1 { cells[s].tail = -1; }
        }
    } else if p0 != p1 && (p0 != 0 || p1 != POS_MAX) {
        return false;
    }
    for i in size {
        guard cells[i].pos >= p0 && cells[i].pos < p1 else { continue; }
        if s < 0 { cells[i].seqs = 0; }
        else if has_seq(cells[i], s) { cells[i].seqs &= ~((1 as u64) << s); }
        else { continue; }
        if is_empty(cells[i]) {
            if cells[i].pos >= 0 { used--; }
            cells[i].pos = -1;
            cells[i].src = -1;
            if new_head == size { new_head = i; }
        }
    }
    if new_head != size && new_head < head { head = new_head; }
    return true;
}

// seq_cp: dst shares src's state (its own dropped first)
fn seq_cp(src: i64, dst: i64) {
    guard src != dst && dst < size && src < size && src >= 0 && dst >= 0 else { return; }
    if cells[dst].tail >= 0 {
        let t = cells[dst].tail;
        cells[t].seqs &= ~((1 as u64) << dst);
        cells[dst].tail = -1;
        if cells[t].seqs == 0 {
            cells[t].pos = -1;
            cells[t].src = -1;
            used -= 1;
        }
    }
    if cells[src].tail >= 0 {
        let t = cells[src].tail;
        cells[t].seqs |= (1 as u64) << dst;
        cells[dst].tail = t;
    }
}

// seq_keep: only seq s's state kept
fn seq_keep(s: i64) {
    var new_head = size;
    for i in size {
        if i != s { cells[i].tail = -1; }
        if !has_seq(cells[i], s) {
            if cells[i].pos >= 0 { used--; }
            cells[i].pos = -1;
            cells[i].src = -1;
            cells[i].seqs = 0;
            if new_head == size { new_head = i; }
        } else {
            cells[i].seqs = (1 as u64) << s;
        }
    }
    if new_head != size && new_head < head { head = new_head; }
}

// seq_add, seq_div: only the position of seq s's state moves
fn seq_add(s: i64, p0_in: i64, p1_in: i64, shift: i64) {
    guard shift != 0 else { return; }
    let p0 = if p0_in < 0 { 0 } else { p0_in };
    let p1 = if p1_in < 0 { POS_MAX } else { p1_in };
    guard p0 != p1 && s >= 0 && s < size else { return; }
    let t = cells[s].tail;
    if t >= 0 && has_seq(cells[t], s) && p0 <= cells[t].pos && cells[t].pos < p1 { cells[t].pos += shift; }
}

fn seq_div(s: i64, p0_in: i64, p1_in: i64, d: i64) {
    guard d != 1 else { return; }
    let p0 = if p0_in < 0 { 0 } else { p0_in };
    let p1 = if p1_in < 0 { POS_MAX } else { p1_in };
    guard p0 != p1 && s >= 0 && s < size else { return; }
    let t = cells[s].tail;
    if t >= 0 && has_seq(cells[t], s) && p0 <= cells[t].pos && cells[t].pos < p1 { cells[t].pos = cells[t].pos / d; }
}

fn pos_min(s: i64) -> i64 {
    var r = POS_MAX;
    for c in cells { if has_seq(c, s) { r = min(r, c.pos); } }
    return if r == POS_MAX { -1 } else { r };
}

fn pos_max(s: i64) -> i64 {
    var r: i64 = -1;
    for c in cells { if has_seq(c, s) { r = max(r, c.pos); } }
    return r;
}

// find_slot for a ubatch of n_seqs sets of sequences, n_seq_tokens tokens
// each: the bits of each set (its first token's), its first sequence
// (seq_id[i][0]) and its last position. False when a sequence is past the
// cells, with llama.cpp's error.
// n_pos: the ubatch's positions per token (the model's n_pos_per_embd, 4 under M-RoPE)
fn find_slot(set_bits: const u64[:], set_first: const i64[:], last_pos: const i64[:], n_seq_tokens: i64, n_pos: i64 = 1) -> bool {
    let n_seqs = set_bits.len;
    if head > used + 2 * n_seqs { head = 0; }
    var lo = size - 1;
    var hi = 0;
    for bits, sset in set_bits {
        var j = 0;
        var b = bits;
        // its sequences in the order the batch gives them: the first, then the others
        var ids: i64[..64] = [];
        ids.push(set_first[sset]);
        while b != 0 {
            let q = ctz(b);
            b &= b - 1;
            if q != set_first[sset] { ids.push(q); }
        }
        for q in ids {
            if q < 0 || q >= size {
                write_stderr(str("find_slot: seq_id=", q, " >= n_seq_max=", n_seq_max, " Try using a bigger --parallel value\n"));
                return false;
            }
            if j > 0 && cells[q].tail >= 0 {
                // a sequence that becomes shared leaves its cell
                let t = cells[q].tail;
                cells[t].seqs &= ~((1 as u64) << q);
                cells[q].tail = -1;
                if cells[t].seqs == 0 {
                    cells[t].pos = -1;
                    cells[t].src = -1;
                    used -= 1;
                }
            }
            j++;
        }
    }
    // the next empty cell
    var next_empty = head;
    for _ in size {
        if next_empty >= size { next_empty -= size; }
        if is_empty(cells[next_empty]) { break; }
        next_empty += 1;
    }
    // a cell of its own for each set's first sequence
    for sset in n_seqs {
        let q = set_first[sset];
        var has_cell = false;
        if cells[q].tail >= 0 {
            let t = cells[q].tail;
            assert(has_seq(cells[t], q));
            if popcount(cells[t].seqs) == 1 { has_cell = true; }
        }
        if !has_cell {
            assert(is_empty(cells[next_empty]));
            // its state copied into the empty cell
            if cells[q].tail >= 0 {
                let t = cells[q].tail;
                cells[next_empty].pos = cells[t].pos;
                cells[next_empty].src = cells[t].src;
                cells[t].seqs &= ~((1 as u64) << q);
                cells[next_empty].seqs |= (1 as u64) << q;
                assert(!is_empty(cells[t]));
            }
            cells[q].tail = next_empty;
            if sset + 1 < n_seqs {
                for _ in size {
                    next_empty += 1;
                    if next_empty >= size { next_empty -= size; }
                    if is_empty(cells[next_empty]) { break; }
                }
            }
        }
        lo = min(lo, cells[q].tail);
        hi = max(hi, cells[q].tail);
    }
    // gathered from lo, in the ubatch's order
    for sset in n_seqs {
        let dst = sset + lo;
        let src = cells[set_first[sset]].tail;
        if dst != src {
            let a = cells[dst];
            cells[dst].pos = cells[src].pos;
            cells[dst].src = cells[src].src;
            cells[dst].seqs = cells[src].seqs;
            cells[src].pos = a.pos;
            cells[src].src = a.src;
            cells[src].seqs = a.seqs;
            for k in size {
                if cells[k].tail == src { cells[k].tail = dst; }
                else if cells[k].tail == dst { cells[k].tail = src; }
            }
        }
    }
    // the positions of the cells used
    for sset in n_seqs {
        let id = sset + lo;
        let lp = last_pos[sset];
        if n_pos == 1 && cells[id].pos >= 0 && lp != cells[id].pos + n_seq_tokens {
            write_stderr(str("find_slot: non-consecutive token position ", lp, " after ", cells[id].pos, " for sequence ",
                             set_first[sset], " with ", n_seq_tokens, " new tokens\n"));
        }
        cells[id].pos = lp;
        cells[id].seqs = set_bits[sset];
        var b = set_bits[sset];
        while b != 0 {
            let q = ctz(b);
            b &= b - 1;
            cells[q].tail = id;
        }
    }
    // the first cell no state is read from, set to zero for those with none
    var refs: i64[>..] = [];
    refs.resize(size, 0);
    for c in cells { if c.src >= 0 { refs[c.src] += 1; } }
    rs_z = -1;
    for i in lo..hi + 1 {
        if refs[i] == 0 { rs_z = i; break; }
    }
    for i in lo..hi + 1 {
        if cells[i].src < 0 {
            assert(rs_z >= 0);
            cells[i].src0 = rs_z;
        } else {
            cells[i].src0 = cells[i].src;
        }
        cells[i].src = i;
    }
    head = lo;
    n = hi - lo + 1;
    used = 0;
    for c in cells { if !is_empty(c) { used++; } }
    return n >= n_seqs;
}

// get_rs_in_place: the ubatch's states already in their cells, none zeroed nor extra
fn in_place(n_seqs: i64) -> bool {
    guard rs_z < 0 && n == n_seqs else { return false; }
    for i in n { if cells[head + i].src0 != head + i { return false; } }
    return true;
}

// s_copy(i): the cell the state of cell head + i is read from
fn s_copy(i: i64) -> i64 { cells[head + i].src0 }
