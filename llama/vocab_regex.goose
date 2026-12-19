// The pre-tokenizers' regex engine: codepoint sets and expressions built in
// code (the functions below stand for the C++ DSL's operators: + is cat,
// | is alt or set_or, - is set_minus, ~ is set_not), compiled by Thompson's
// construction into a program that a Pike VM runs over codepoints, with no
// backtracking: leftmost-first matching, as PCRE and Oniguruma.
// port-of: src/llama-vocab-regex.cpp src/llama-vocab-regex.h
import std;
import .unicode;
namespace vocab_regex;

//
// codepoint sets
//

let CAT_N: u32 = 1 << 0;
let CAT_LU: u32 = 1 << 1;
let CAT_LL: u32 = 1 << 2;
let CAT_LO: u32 = 1 << 3;       // Lt, Lm and Lo are not told apart
let CAT_M: u32 = 1 << 4;
let CAT_P: u32 = 1 << 5;
let CAT_S: u32 = 1 << 6;
let CAT_SPACE: u32 = 1 << 7;    // White_Space property
let CAT_DIGIT: u32 = 1 << 8;    // ASCII digits only
let CAT_WORD: u32 = 1 << 9;     // letter, mark, number or '_', for \b
let CAT_HAN: u32 = 1 << 10;

fn cats_from_cpt(cpt: u32) -> u32 {
    let f = unicode::flags(cpt);
    var res: u32 = 0;
    if unicode::is(f, unicode::NUMBER) { res |= CAT_N; }
    if unicode::is(f, unicode::LETTER) {
        res |= if unicode::is(f, unicode::UPPERCASE) { CAT_LU } else if unicode::is(f, unicode::LOWERCASE) { CAT_LL } else { CAT_LO };
    }
    if unicode::is(f, unicode::ACCENT_MARK) { res |= CAT_M; }
    if unicode::is(f, unicode::PUNCTUATION) { res |= CAT_P; }
    if unicode::is(f, unicode::SYMBOL) { res |= CAT_S; }
    if unicode::is(f, unicode::WHITESPACE) { res |= CAT_SPACE; }
    if '0' <= cpt && cpt <= '9' { res |= CAT_DIGIT; }
    if (res & (CAT_LU | CAT_LL | CAT_LO | CAT_M | CAT_N)) != 0 || cpt == '_' { res |= CAT_WORD; }
    if unicode::is_han(cpt) { res |= CAT_HAN; }
    return res;
}

// A range list is a run of the arena below: sorted, not overlapping.
struct Range { lo: u32, hi: u32 }
struct Run { first: i64, len: i64 }
var range_arena: Range[>..] = [];

fn new_run(rs: const Range[:]) -> Run {
    let first = range_arena.len;
    range_arena.append(rs);
    return Run { first: first, len: rs.len };
}

fn run_of(r: Run) -> const Range[:] { range_arena[r.first..r.first + r.len] }

fn ranges_contain(r: Run, cpt: u32) -> bool {
    let rs = run_of(r);
    // upper_bound by lo, then the range before it
    let it = lower_bound(rs) { x => x.lo <= cpt };
    return it > 0 && cpt <= rs[it - 1].hi;
}

fn ranges_merge(a: Run, b: Run) -> Run {
    var all: Range[>..] = [];
    all.append(run_of(a));
    all.append(run_of(b));
    sort(all) { x, y => x.lo < y.lo || (x.lo == y.lo && x.hi < y.hi) };
    var res: Range[>..] = [];
    for r in all {
        if res.len > 0 && r.lo <= res[res.len - 1].hi + 1 {
            if r.hi > res[res.len - 1].hi { res[res.len - 1].hi = r.hi; }
        } else {
            res.push(r);
        }
    }
    return new_run(res);
}

// A set: (ranges or cats) minus (ex_ranges or ex_cats), then optionally negated.
struct CsetData { ranges: Run, cats: u32, ex_ranges: Run, ex_cats: u32, negated: bool }
struct Set { i: i64 }
var set_arena: CsetData[>..] = [];

let NO_RUN = Run { first: 0, len: 0 };

fn new_set(d: CsetData) -> Set {
    set_arena.push(d);
    return Set { i: set_arena.len - 1 };
}

fn empty_set() -> Set { new_set(CsetData { ranges: NO_RUN, cats: 0, ex_ranges: NO_RUN, ex_cats: 0, negated: false }) }

fn cpt_set(cpt: u32) -> Set {
    let r = new_run([Range { lo: cpt, hi: cpt }]);
    return new_set(CsetData { ranges: r, cats: 0, ex_ranges: NO_RUN, ex_cats: 0, negated: false });
}

fn set_match(s: Set, cpt: u32, cpt_cats: u32) -> bool {
    let d = set_arena[s.i];
    var res = (cpt_cats & d.cats) != 0 || ranges_contain(d.ranges, cpt);
    if res && ((cpt_cats & d.ex_cats) != 0 || ranges_contain(d.ex_ranges, cpt)) { res = false; }
    return res != d.negated;
}

fn is_plain(s: Set) -> bool {
    let d = set_arena[s.i];
    return !d.negated && d.ex_ranges.len == 0 && d.ex_cats == 0;
}

fn range_cpt(lo: u32, hi: u32) -> Set {
    if hi < lo { abort("llama_vocab_regex: bad range"); }
    let r = new_run([Range { lo: lo, hi: hi }]);
    return new_set(CsetData { ranges: r, cats: 0, ex_ranges: NO_RUN, ex_cats: 0, negated: false });
}

fn range_str(lo: const u8[:], hi: const u8[:]) -> Set {
    let cpts_lo = unicode::cpts_from_utf8(lo);
    let cpts_hi = unicode::cpts_from_utf8(hi);
    if cpts_lo.len != 1 || cpts_hi.len != 1 { abort("llama_vocab_regex: range needs one codepoint at each end"); }
    return range_cpt(cpts_lo[0], cpts_hi[0]);
}

// The codepoints of a class body as in a regex: "a-z" is a range, other
// codepoints stand for themselves.
fn ranges(utf8: const u8[:]) -> Set {
    let cpts = unicode::cpts_from_utf8(utf8);
    var res = empty_set();
    var i = 0;
    while i < cpts.len {
        if i + 2 < cpts.len && cpts[i + 1] == '-' {
            res = set_or(res, range_cpt(cpts[i], cpts[i + 2]));
            i += 2;
        } else {
            res = set_or(res, cpt_set(cpts[i]));
        }
        i += 1;
    }
    return res;
}

fn cats(mask: u32) -> Set { new_set(CsetData { ranges: NO_RUN, cats: mask, ex_ranges: NO_RUN, ex_cats: 0, negated: false }) }

fn set_or(a: Set, b: Set) -> Set {
    if !is_plain(a) || !is_plain(b) { abort("llama_vocab_regex: union needs sets without difference or complement"); }
    let da = set_arena[a.i];
    let db = set_arena[b.i];
    let r = ranges_merge(da.ranges, db.ranges);
    return new_set(CsetData { ranges: r, cats: da.cats | db.cats, ex_ranges: NO_RUN, ex_cats: 0, negated: false });
}

fn set_minus(a: Set, b: Set) -> Set {
    if set_arena[a.i].negated || !is_plain(b) { abort("llama_vocab_regex: difference needs a set without complement"); }
    var d = set_arena[a.i];
    let db = set_arena[b.i];
    d.ex_ranges = ranges_merge(d.ex_ranges, db.ranges);
    d.ex_cats = d.ex_cats | db.cats;
    return new_set(d);
}

fn set_not(a: Set) -> Set {
    var d = set_arena[a.i];
    d.negated = !d.negated;
    return new_set(d);
}

fn any_of(sets: const Set[:]) -> Set {
    var res = empty_set();
    for s in sets { res = set_or(res, s); }
    return res;
}

fn none_of(sets: const Set[:]) -> Set { set_not(any_of(sets)) }

// \p{..} classes and \s \d
fn L() -> Set { cats(CAT_LU | CAT_LL | CAT_LO) }
fn Lu() -> Set { cats(CAT_LU) }
fn Ll() -> Set { cats(CAT_LL) }
fn Lt() -> Set { cats(CAT_LO) }
fn Lm() -> Set { cats(CAT_LO) }
fn Lo() -> Set { cats(CAT_LO) }
fn M() -> Set { cats(CAT_M) }
fn N() -> Set { cats(CAT_N) }
fn P() -> Set { cats(CAT_P) }
fn S() -> Set { cats(CAT_S) }
fn space() -> Set { cats(CAT_SPACE) }
fn digit() -> Set { cats(CAT_DIGIT) }
fn han() -> Set { cats(CAT_HAN) }

//
// expressions
//

enum NodeType { Set, Cat, Alt, Repeat, Look, Eol, WordB }
struct NodeData { t: NodeType, set: Set, kid0: i64, nkids: i64, min: i32, max: i32, negated: bool }
struct Expr { i: i64 }
var node_arena: NodeData[>..] = [];
var kid_arena: i64[>..] = [];
var kid_scratch: i64[>..<] = [];

let MAX_REPEAT = 1000;

fn new_node(t: NodeType) -> NodeData { NodeData { t: t, set: Set { i: -1 }, kid0: kid_arena.len, nkids: 0, min: 0, max: 0, negated: false } }

fn make(n: NodeData) -> Expr {
    node_arena.push(n);
    return Expr { i: node_arena.len - 1 };
}

fn empty_expr() -> Expr { make(new_node(NodeType.Cat)) }

fn of_set(s: Set) -> Expr {
    var n = new_node(NodeType.Set);
    n.set = s;
    return make(n);
}

fn of_cpt(cpt: u32) -> Expr { of_set(cpt_set(cpt)) }

// The kids of a CAT or ALT node of type t made of a then b: nested nodes of
// the same type are flattened, so long chains do not make deep trees.
fn joined(t: NodeType, a: Expr, b: Expr) -> Expr {
    var n = new_node(t);
    n.kid0 = kid_arena.len;
    for e in [a, b] {
        let d = node_arena[e.i];
        if d.t == t {
            for k in d.nkids { let kid = kid_arena[d.kid0 + k]; kid_arena.push(kid); }
        } else {
            kid_arena.push(e.i);
        }
    }
    n.nkids = kid_arena.len - n.kid0;
    return make(n);
}

fn cat(a: Expr, b: Expr) -> Expr { joined(NodeType.Cat, a, b) }    // a then b
fn alt(a: Expr, b: Expr) -> Expr { joined(NodeType.Alt, a, b) }    // a, else b

// The codepoints of utf8, in order.
fn lit(utf8: const u8[:]) -> Expr {
    var kids: i64[>..] = [];
    for cpt in unicode::cpts_from_utf8(utf8) { kids.push(of_cpt(cpt).i); }
    var n = new_node(NodeType.Cat);
    n.kid0 = kid_arena.len;
    kid_arena.append(kids);
    n.nkids = kids.len;
    return make(n);
}

// Groups of codepoints that are equal with (?i), as the C and S entries of
// CaseFolding.txt: the codepoints linked by the simple case mappings,
// without the Turkic i (U+0130, U+0131), plus the S entries the case
// mappings do not link. Built on first use: the codepoints in order, with
// their group, and each group's members.
var cg_cpts: u32[>..] = [];
var cg_group: i64[>..] = [];
var cg_first: i64[>..] = [];
var cg_members: u32[>..] = [];

fn case_groups() {
    guard cg_cpts.len == 0 else { return; }
    var pairs: Range[>..] = [];
    for i in unicode::LOWER_FROM.len { pairs.push(Range { lo: unicode::at(unicode::LOWER_FROM, i) as u32, hi: unicode::at(unicode::LOWER_TO, i) as u32 }); }
    for i in unicode::UPPER_FROM.len { pairs.push(Range { lo: unicode::at(unicode::UPPER_FROM, i) as u32, hi: unicode::at(unicode::UPPER_TO, i) as u32 }); }
    pairs.push(Range { lo: 0x1FD3, hi: 0x0390 });
    pairs.push(Range { lo: 0x1FE3, hi: 0x03B0 });
    pairs.push(Range { lo: 0xFB05, hi: 0xFB06 });
    // every codepoint the joins name, as upstream's find() adds each one to the map
    var cpts: u32[>..] = [];
    for p in pairs { cpts.push(p.lo); cpts.push(p.hi); }
    sort(cpts);
    var uniq: u32[>..] = [];
    for c in cpts { if uniq.len == 0 || uniq[uniq.len - 1] != c { uniq.push(c); } }
    fn index(c: u32) -> i64 { let i, found = binary_search(uniq, c); assert(found); return i; }
    var parent: i64[>..] = [];
    for i in uniq.len { parent.push(i); }
    fn find(x0: i64) -> i64 {
        var x = x0;
        while parent[x] != x { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    }
    for p in pairs {
        if p.lo == 0x0130 || p.lo == 0x0131 || p.hi == 0x0130 || p.hi == 0x0131 { continue; }
        let ra = find(index(p.lo));
        let rb = find(index(p.hi));
        parent[ra] = rb;
    }
    // groups numbered by their smallest codepoint, members in order
    var group_of_root: i64[>..] = [];
    group_of_root.resize(uniq.len, -1);
    var n_groups = 0;
    var group: i64[>..] = [];
    for i in uniq.len {
        let r = find(i);
        if group_of_root[r] < 0 { group_of_root[r] = n_groups; n_groups += 1; }
        group.push(group_of_root[r]);
    }
    var count: i64[>..] = [];
    count.resize(n_groups + 1, 0);
    for g in group { count[g + 1] += 1; }
    for g in n_groups { count[g + 1] += count[g]; }
    cg_first.append(count);
    cg_members.resize(uniq.len, 0);
    var fill: i64[>..] = [];
    fill.append(count[..n_groups]);
    for i in uniq.len {
        let g = group[i];
        cg_members[fill[g]] = uniq[i];
        fill[g] += 1;
    }
    cg_cpts.append(uniq);
    cg_group.append(group);
}

fn fold_ranges(r: Run) -> Run {
    case_groups();
    var extra: Range[>..] = [];
    for c, i in cg_cpts {
        if ranges_contain(r, c) {
            let g = cg_group[i];
            for k in cg_first[g]..cg_first[g + 1] { extra.push(Range { lo: cg_members[k], hi: cg_members[k] }); }
        }
    }
    let e = new_run(extra);
    return ranges_merge(r, e);
}

recursive fn fold_node(n: i64) -> i64 {
    var res = node_arena[n];
    if res.t == NodeType.Set {
        var d = set_arena[res.set.i];
        d.ranges = fold_ranges(d.ranges);
        d.ex_ranges = fold_ranges(d.ex_ranges);
        res.set = new_set(d);
    }
    let base = kid_scratch.len;
    for k in res.nkids {
        let kid = kid_arena[res.kid0 + k];
        let folded = fold_node(kid);
        kid_scratch.push(folded);
    }
    res.kid0 = kid_arena.len;
    for k in res.nkids { let kid = kid_scratch[base + k]; kid_arena.push(kid); }
    kid_scratch.pop_n(res.nkids);
    node_arena.push(res);
    return node_arena.len - 1;
}

// (?i:e), case-insensitive with Unicode simple case folding; the categories
// (\p{Lu}, ...) are not changed.
fn icase(e: Expr) -> Expr { Expr { i: fold_node(e.i) } }

// max < 0: no limit
fn rep(e: Expr, min: i32, max: i32) -> Expr {
    if min < 0 || min > MAX_REPEAT || max > MAX_REPEAT || (max >= 0 && max < min) { abort("llama_vocab_regex: bad repeat range"); }
    var n = new_node(NodeType.Repeat);
    n.min = min;
    n.max = max;
    n.kid0 = kid_arena.len;
    kid_arena.push(e.i);
    n.nkids = 1;
    return make(n);
}

fn opt(e: Expr) -> Expr { rep(e, 0, 1) }
fn star(e: Expr) -> Expr { rep(e, 0, -1) }
fn plus(e: Expr) -> Expr { rep(e, 1, -1) }

fn make_look(e: Expr, negated: bool) -> Expr {
    var n = new_node(NodeType.Look);
    n.negated = negated;
    n.kid0 = kid_arena.len;
    kid_arena.push(e.i);
    n.nkids = 1;
    return make(n);
}

fn ahead(e: Expr) -> Expr { make_look(e, false) }       // (?=e)
fn not_ahead(e: Expr) -> Expr { make_look(e, true) }    // (?!e)
fn eol() -> Expr { make(new_node(NodeType.Eol)) }       // $, end of the text
fn word_b() -> Expr { make(new_node(NodeType.WordB)) }  // \b

//
// program
//

enum Op { Set, Match, Jmp, Split, Eol, WordB, Look }
struct Inst { op: Op, x: i32, y: i32 }   // Set: x the set; Jmp: x the target; Split: x preferred, y other; Look: x the lookahead
struct LookData { pc: i32, end: i32, set: i32, negated: bool }   // body [pc, end), ending in Match; set >= 0: a single set

// A program's sets, code and lookaheads, as runs of the arenas.
struct Prog { set0: i64, nsets: i64, code0: i64, ncode: i64, look0: i64, nlooks: i64 }
var prog_sets: Set[>..] = [];
var prog_code: Inst[>..] = [];
var prog_looks: LookData[>..] = [];

let MAX_CODE = 100000;

// The hand-written splitters that give the same pieces as their regex, faster.
enum Fast { None, Gpt2, Llama3, Llama3Nc, K2Horizon, Qwen2, Qwen35, KimiK2, Afmoe, Newlines, Raon,
            Digits, Digit, DigitRun, Cjk, Youtu, FlintWords }

struct Regex { prog: Prog, fast: Fast }

// Thompson construction of root, at the end of the arenas.
fn compile(root: Expr) -> Prog {
    let set0 = prog_sets.len;
    let code0 = prog_code.len;
    let look0 = prog_looks.len;
    var pending: i64[>..] = [];      // lookahead index, then its body's node
    fn here() -> i32 { (prog_code.len - code0) as! i32 }
    fn emit(op: Op, x: i32 = 0, y: i32 = 0) -> i32 {
        if prog_code.len - code0 >= MAX_CODE { abort("llama_vocab_regex: pattern is too large"); }
        prog_code.push(Inst { op: op, x: x, y: y });
        return here() - 1;
    }
    fn add_set(s: Set) -> i32 {
        prog_sets.push(s);
        return (prog_sets.len - 1 - set0) as! i32;
    }
    fn patch_x(pc: i32, v: i32) { prog_code[code0 + pc].x = v; }
    fn patch_y(pc: i32, v: i32) { prog_code[code0 + pc].y = v; }
    // the recursion only grows with the nesting of the pattern, not with the text
    recursive fn gen(ni: i64) {
        let n = node_arena[ni];
        match n.t {
            Set => { let s = add_set(n.set); emit(Op.Set, s); },
            Cat => { for k in n.nkids { gen(kid_arena[n.kid0 + k]); } },
            Alt => {
                // the jumps to the end are chained through their x
                var chain: i32 = -1;
                for k in n.nkids {
                    if k + 1 < n.nkids {
                        let split = emit(Op.Split);
                        gen(kid_arena[n.kid0 + k]);
                        chain = emit(Op.Jmp, chain);
                        patch_x(split, split + 1);
                        patch_y(split, here());
                    } else {
                        gen(kid_arena[n.kid0 + k]);
                    }
                }
                while chain >= 0 {
                    let prev = prog_code[code0 + chain].x;
                    patch_x(chain, here());
                    chain = prev;
                }
            },
            Repeat => {
                let kid = kid_arena[n.kid0];
                for i in n.min { gen(kid); }
                if n.max < 0 {
                    let split = emit(Op.Split);
                    gen(kid);
                    emit(Op.Jmp, split);
                    patch_x(split, split + 1);
                    patch_y(split, here());
                } else {
                    // x{0,k} is (x(x(...)?)?)?; the splits are chained through their y
                    var chain: i32 = -1;
                    for i in n.min..n.max {
                        let split = emit(Op.Split, 0, chain);
                        chain = split;
                        gen(kid);
                    }
                    while chain >= 0 {
                        let prev = prog_code[code0 + chain].y;
                        patch_x(chain, chain + 1);
                        patch_y(chain, here());
                        chain = prev;
                    }
                }
            },
            Look => {
                let li = prog_looks.len - look0;
                prog_looks.push(LookData { pc: -1, end: -1, set: -1, negated: n.negated });
                pending.push(li);
                pending.push(kid_arena[n.kid0]);
                emit(Op.Look, li as! i32);
            },
            Eol => { emit(Op.Eol); },
            WordB => { emit(Op.WordB); },
        }
    }
    gen(root.i);
    emit(Op.Match);
    // lookahead bodies are placed after the main program
    var k = 0;
    while k < pending.len {
        let li = pending[k];
        let body = pending[k + 1];
        k += 2;
        prog_looks[look0 + li].pc = here();
        if node_arena[body].t == NodeType.Set {
            let s = add_set(node_arena[body].set);
            prog_looks[look0 + li].set = s;
        }
        gen(body);
        emit(Op.Match);
        prog_looks[look0 + li].end = here();
    }
    return Prog { set0: set0, nsets: prog_sets.len - set0, code0: code0, ncode: prog_code.len - code0,
                  look0: look0, nlooks: prog_looks.len - look0 };
}

fn regex(e: Expr, fast: Fast = Fast.None) -> Regex { Regex { prog: compile(e), fast: fast } }

// matches one codepoint of s
fn regex_of_set(s: Set) -> Regex { regex(of_set(s)) }

//
// matcher (Pike VM)
//

struct Thread { pc: i32, start: i64 }
struct Interval { lo: i64, hi: i64 }    // hi not included

fn has(iv: Interval, i: i64) -> bool { iv.lo <= i && i < iv.hi }

// keep only one interval, forget the old one if there is a gap
fn add_interval(iv: Interval&, o: Interval) {
    if iv.lo < iv.hi && o.lo <= iv.hi && iv.lo <= o.hi {
        iv.lo = min(iv.lo, o.lo);
        iv.hi = max(iv.hi, o.hi);
    } else {
        iv = o;
    }
}

// the scan after a match is short most of the time, do not record it
let DEAD_MIN_DIST = 16;

var ok_scratch: u8[>..<] = [];

// The regex engine's split of each chunk of cpts given by offsets: each
// match and each gap between matches becomes one piece.
fn split_slow(p: Prog, cpts: const u32[:], offsets: const i64[:], res: i64[>..]&) {
    var cat_of: u32[>..] = [];
    for c in cpts { cat_of.push(cats_from_cpt(c)); }

    fn inst(pc: i64) -> Inst { prog_code[p.code0 + pc] }
    fn set_of(x: i64) -> Set { prog_sets[p.set0 + x] }
    fn look_of(li: i64) -> LookData { prog_looks[p.look0 + li] }

    var b = 0;
    var e = 0;
    var clist: Thread[>..] = [];
    var nlist: Thread[>..] = [];
    var mark: u32[>..] = [];
    mark.resize(p.ncode, 0);
    var stack: i32[>..<] = [];
    var gen: u32 = 0;
    var memo: i8[>..] = [];             // lookahead results, per lookahead and position
    // per instruction, the positions where a thread is known to not match;
    // without this, a pattern like \s*[\r\n]+|\s{4} scans a long run of
    // spaces again after each match
    var dead: Interval[>..] = [];
    dead.resize(p.ncode, Interval { lo: 0, hi: 0 });
    var tried: Interval[>..] = [];      // the same, for the search in progress
    tried.resize(p.ncode, Interval { lo: 0, hi: 0 });
    var tried_pcs: i32[>..<] = [];

    fn add_tried(pc: i32, i: i64) {
        if tried[pc].lo == tried[pc].hi { tried_pcs.push(pc); }
        add_interval(tried[pc], Interval { lo: i, hi: i + 1 });
    }
    fn clear_tried() {
        for pc in tried_pcs { tried[pc] = Interval { lo: 0, hi: 0 }; }
        tried_pcs.clear();
    }
    fn next_gen() {
        gen += 1;
        if gen == 0 { fill(mark, 0); gen = 1; }
    }
    fn is_word(i: i64) -> bool { i >= b && i < e && (cat_of[i] & CAT_WORD) != 0 }
    fn memo_at(li: i64, i: i64) -> i64 { li * (e - b + 1) + (i - b) }

    recursive fn check_look(li: i64, i: i64) -> bool {
        if memo[memo_at(li, i)] < 0 {
            let look = look_of(li);
            if look.set >= 0 {
                let found = i < e && set_match(set_of(look.set), cpts[i], cat_of[i]);
                memo[memo_at(li, i)] = if found != look.negated { 1 } else { 0 };
            } else {
                sweep_look(li);
            }
        }
        return memo[memo_at(li, i)] != 0;
    }

    // The result of a lookahead at all positions of the chunk, from right to
    // left: ok[k] tells if the Match of the body can be reached from
    // instruction pc+k at the current position. The cost is linear in the
    // chunk's length, where a run at each position would be quadratic.
    recursive fn sweep_look(li: i64) {
        let look = look_of(li);
        let n = (look.end - look.pc) as i64;
        let base = ok_scratch.len;
        for i in 2 * n { ok_scratch.push(0); }
        var ok = base;          // the current position's
        var ok_next = base + n; // the next position's
        var j = e + 1;
        while j > b {
            j -= 1;
            for k in n { ok_scratch[ok + k] = 0; }
            // zero-width loops jump back, repeat until nothing changes
            var changed = true;
            while changed {
                changed = false;
                var k = n;
                while k > 0 {
                    k -= 1;
                    if ok_scratch[ok + k] != 0 { continue; }
                    let ins = inst(look.pc + k);
                    let v = match ins.op {
                        Match => true,
                        Set => j < e && ok_scratch[ok_next + k + 1] != 0 && set_match(set_of(ins.x), cpts[j], cat_of[j]),
                        Jmp => ok_scratch[ok + ins.x - look.pc] != 0,
                        Split => ok_scratch[ok + ins.x - look.pc] != 0 || ok_scratch[ok + ins.y - look.pc] != 0,
                        Eol => j == e && ok_scratch[ok + k + 1] != 0,
                        WordB => is_word(j - 1) != is_word(j) && ok_scratch[ok + k + 1] != 0,
                        Look => ok_scratch[ok + k + 1] != 0 && check_look(ins.x, j),
                    };
                    if v {
                        ok_scratch[ok + k] = 1;
                        changed = true;
                    }
                }
            }
            memo[memo_at(li, j)] = if (ok_scratch[ok] != 0) != look.negated { 1 } else { 0 };
            swap(ok, ok_next);
        }
        ok_scratch.pop_n(2 * n);
    }

    // follow the zero-width instructions from pc0, add the threads in priority order
    fn add_thread(list: Thread[>..]&, pc0: i32, start: i64, i: i64) {
        stack.clear();
        stack.push(pc0);
        while stack.len > 0 {
            let pc = stack.pop();
            if mark[pc] == gen { continue; }
            mark[pc] = gen;
            let ins = inst(pc);
            match ins.op {
                Jmp => { stack.push(ins.x); },
                Split => { stack.push(ins.y); stack.push(ins.x); },
                Eol => { if i == e { stack.push(pc + 1); } },
                WordB => { if is_word(i - 1) != is_word(i) { stack.push(pc + 1); } },
                Look => { if check_look(ins.x, i) { stack.push(pc + 1); } },
                Set, Match => { list.push(Thread { pc: pc, start: start }); },
            }
        }
    }

    // The leftmost-first match starting at or after from; an empty match at
    // no_empty_at is not allowed.
    fn search(from: i64, no_empty_at: i64, ms: i64&, me: i64&) -> bool {
        var matched = false;
        clist.clear();
        next_gen();
        var i = from;
        while true {
            // clist holds the threads at position i
            if !matched { add_thread(clist, 0, i, i); }
            if clist.len == 0 && (matched || i >= e) { break; }
            nlist.clear();
            next_gen();
            for t in clist {
                let ins = inst(t.pc);
                if ins.op == Op.Match {
                    if t.start == no_empty_at && i == no_empty_at { continue; }
                    matched = true;
                    ms = t.start;
                    me = i;
                    // the threads tried after the previous match can still lead here
                    clear_tried();
                    // drop the threads with lower priority
                    break;
                }
                if matched && i > me + DEAD_MIN_DIST {
                    if has(dead[t.pc], i) { continue; }
                    add_tried(t.pc, i);
                }
                if i < e && set_match(set_of(ins.x), cpts[i], cat_of[i]) {
                    add_thread(nlist, t.pc + 1, t.start, i + 1);
                }
            }
            clist.clear();
            clist.append(nlist);
            if i >= e { break; }
            i += 1;
        }
        // no match after me, so the threads tried there cannot match from a later start either
        for pc in tried_pcs { add_interval(dead[pc], tried[pc]); }
        clear_tried();
        return matched;
    }

    var start = 0;
    for offset in offsets {
        let end = start + offset;
        // limit matching to the chunk [b, e)
        b = start;
        e = end;
        memo.clear();
        memo.resize(p.nlooks * (e - b + 1), -1);
        fill(dead, Interval { lo: 0, hi: 0 });

        var prev = start;
        var pos = start;
        var no_empty_at = -1;
        var ms = pos;
        var me = pos;
        while pos <= end && search(pos, no_empty_at, ms, me) {
            if ms > prev { res.push(ms - prev); }
            if me > ms { res.push(me - ms); }
            prev = me;
            pos = me;
            // after an empty match, the next match at the same position must not be empty
            no_empty_at = if me == ms { me } else { -1 };
        }
        if end > prev { res.push(end - prev); }
        start = end;
    }
}

fn split_fast(fast: Fast, cpts: const u32[:], offsets: const i64[:], res: i64[>..]&) {
    match fast {
        Gpt2 => unicode::split_gpt2(cpts, offsets, res),
        Llama3 => unicode::split_llama3(cpts, offsets, res),
        Llama3Nc => unicode::split_llama3_nc(cpts, offsets, res),
        K2Horizon => unicode::split_k2_horizon(cpts, offsets, res),
        Qwen2 => unicode::split_qwen2(cpts, offsets, res),
        Qwen35 => unicode::split_qwen35(cpts, offsets, res),
        KimiK2 => unicode::split_kimi_k2(cpts, offsets, res),
        Afmoe => unicode::split_afmoe(cpts, offsets, res),
        Newlines => unicode::split_newlines(cpts, offsets, res),
        Raon => unicode::split_raon(cpts, offsets, res),
        Digits => unicode::split_digits(cpts, offsets, res),
        Digit => unicode::split_digit(cpts, offsets, res),
        DigitRun => unicode::split_digit_run(cpts, offsets, res),
        Cjk => unicode::split_cjk(cpts, offsets, res),
        Youtu => unicode::split_youtu(cpts, offsets, res),
        FlintWords => unicode::split_flint_words(cpts, offsets, res),
        None => abort("vocab_regex: no fast path"),
    }
}

fn split(r: Regex, cpts: const u32[:], offsets: const i64[:], res: i64[>..]&) {
    if r.fast != Fast.None { split_fast(r.fast, cpts, offsets, res); } else { split_slow(r.prog, cpts, offsets, res); }
}

// Applies the regexes in order, each one splitting the pieces of the one
// before, and appends the words to `words`, back to back, with the end of
// each in `ends`. With byte_encode each byte is written as its GPT-2
// byte-level codepoint.
fn regex_split(text: const u8[:], regexes: const Regex[:], byte_encode: bool, words: u8[>..]&, ends: i64[>..]&) {
    guard text.len > 0 else { return; }
    let cpts = unicode::cpts_from_utf8(text);
    var offsets: i64[>..] = [cpts.len];
    for r in regexes {
        var next: i64[>..] = [];
        split(r, cpts, offsets, next);
        offsets.clear();
        offsets.append(next);
    }
    var start = 0;
    var word: u8[>..] = [];
    for offset in offsets {
        word.clear();
        unicode::cpts_to_utf8(word, cpts[start..start + offset]);
        if byte_encode { for byte in word { unicode::byte_to_utf8(words, byte); } } else { words.append(word); }
        ends.push(words.len);
        start += offset;
    }
}
