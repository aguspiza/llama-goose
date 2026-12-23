// The regular expressions of lazy grammars' triggers, matched as llama.cpp's
// std::regex (ECMAScript, libstdc++ over char) matches them: the leftmost
// match, alternatives and repetitions tried in the pattern's order (a
// backtracking search, `*?` and the like lazy), lookaheads, and `^` and `$`
// at the text's ends only. Bytes: `\s`, `\d`, `\w` and the classes are ASCII.
// A state (instruction, position) explored once and failed is not explored
// again, which keeps a search finite and its first success the one
// ECMAScript's order gives (no backreferences here).
// port-of: src/llama-grammar.cpp (llama_grammar_trigger_pattern::find)
import std;
namespace trigger_regex;

//
// the syntax tree, in arenas: the parser is recursive
//

enum NodeKind { Empty, Byte, Any, Set, Cat, Alt, Group, Look, Repeat, Bol, Eol }
// a: the byte, the set, the first child in kids, the child; b: the children's number, the capture (-1 none),
// the lookahead's negation (1), the repetition's least; c: the repetition's most (-1 none); lazy
struct Node { kind: NodeKind, a: i64 = 0, b: i64 = 0, c: i64 = 0, lazy: bool = false }

var nodes: Node[>..] = [];
var kids: i64[>..] = [];
var stack: i64[>..] = [];           // children being gathered, each list from its base on
var sets: u64[>..] = [];            // 256-bit sets, 4 words each
var src: u8[>..] = [];
var at = 0;
var n_groups = 0;
var bad = false;
var err: u8[>..] = [];              // why it does not parse: libstdc++'s regex_error message

fn fail(msg: const u8[:]) {
    if !bad { err.clear(); err.append(msg); }
    bad = true;
}
let MISMATCHED_PAREN = "Mismatched '(' and ')' in regular expression";
let BAD_BRACE = "Invalid range in '{}' in regular expression";

fn node(n: Node) -> i64 {
    nodes.push(n);
    return nodes.len - 1;
}

// A new empty set, its index.
fn new_set() -> i64 {
    for _ in 4 { sets.push(0); }
    return sets.len / 4 - 1;
}
fn set_add(s: i64, lo: i64, hi: i64) {
    for ch in lo..hi + 1 { sets[s * 4 + ch / 64] |= (1 as u64) << (ch % 64) as! u64; }
}
fn set_has(s: i64, ch: i64) -> bool { (sets[s * 4 + ch / 64] >> (ch % 64) as! u64) & 1 != 0 }

// The escapes that stand for classes: \d \w \s and their complements.
fn class_escape(s: i64, e: u8) -> bool {
    var neg = false;
    let k = match e {
        'd' => 0, 'D' => 1, 'w' => 2, 'W' => 3, 's' => 4, 'S' => 5, _ => -1,
    };
    guard k >= 0 else { return false; }
    neg = k % 2 == 1;
    let tmp = new_set();
    if k / 2 == 0 { set_add(tmp, '0', '9'); }
    else if k / 2 == 1 { set_add(tmp, '0', '9'); set_add(tmp, 'A', 'Z'); set_add(tmp, 'a', 'z'); set_add(tmp, '_', '_'); }
    else { set_add(tmp, ' ', ' '); set_add(tmp, 9, 13); }
    for ch in 256 { if set_has(tmp, ch) != neg { set_add(s, ch, ch); } }
    return true;
}

// The byte an escape stands for (\n, \t, \xHH, \. ...).
fn escape_byte(e: u8) -> i64 {
    return match e {
        'n' => 10, 't' => 9, 'r' => 13, 'f' => 12, 'v' => 11, '0' => 0,
        'x' => {
            var v = 0;
            for _ in 2 {
                guard at < src.len else { fail("Invalid '\\xNN' control character in regular expression"); return 0; }
                let h = src[at];
                at++;
                let d = if h >= '0' && h <= '9' { h - '0' } else if h >= 'a' && h <= 'f' { h - 'a' + 10 } else if h >= 'A' && h <= 'F' { h - 'A' + 10 } else { -1 };
                if d < 0 { fail("Invalid '\\xNN' control character in regular expression"); }
                v = v * 16 + d;
            }
            v
        },
        _ => e,
    };
}

recursive fn parse_alt() -> i64 {
    let base = stack.len;
    stack.push(parse_cat());
    while at < src.len && src[at] == '|' {
        at++;
        stack.push(parse_cat());
    }
    let n = stack.len - base;
    if n == 1 {
        let only = stack[base];
        stack.resize(base);
        return only;
    }
    let first = kids.len;
    kids.append(stack[base..]);
    stack.resize(base);
    return node(Node { kind: NodeKind.Alt, a: first, b: n });
}

recursive fn parse_cat() -> i64 {
    let base = stack.len;
    while at < src.len && src[at] != '|' && src[at] != ')' {
        let a = parse_atom();
        guard !bad else { break; }
        // libstdc++ takes a quantifier of a quantifier (a**)
        var q = a;
        loop {
            let q2 = parse_quant(q);
            if q2 == q || bad { break; }
            q = q2;
        }
        stack.push(q);
    }
    let n = stack.len - base;
    if n == 0 { return node(Node { kind: NodeKind.Empty }); }
    if n == 1 {
        let only = stack[base];
        stack.resize(base);
        return only;
    }
    let first = kids.len;
    kids.append(stack[base..]);
    stack.resize(base);
    return node(Node { kind: NodeKind.Cat, a: first, b: n });
}

fn read_int() -> i64 {
    var v = -1;
    while at < src.len && src[at] >= '0' && src[at] <= '9' {
        v = (if v < 0 { 0 } else { v }) * 10 + (src[at] - '0');
        at++;
    }
    return v;
}

fn parse_quant(a: i64) -> i64 {
    guard at < src.len else { return a; }
    var lo = 0;
    var hi = -1;
    let q = src[at];
    if q == '*' { at++; }
    else if q == '+' { at++; lo = 1; }
    else if q == '?' { at++; hi = 1; }
    else if q == '{' {
        at++;
        lo = read_int();
        if lo < 0 { fail(BAD_BRACE); return a; }
        hi = lo;
        if at < src.len && src[at] == ',' {
            at++;
            hi = read_int();
        }
        if at >= src.len { fail("Mismatched '{' and '}' in regular expression"); return a; }
        if src[at] != '}' || (hi >= 0 && hi < lo) { fail(BAD_BRACE); return a; }
        at++;
    } else {
        return a;
    }
    var lazy = false;
    if at < src.len && src[at] == '?' { at++; lazy = true; }
    return node(Node { kind: NodeKind.Repeat, a: a, b: lo, c: hi, lazy: lazy });
}

recursive fn parse_atom() -> i64 {
    let ch = src[at];
    at++;
    if ch == '(' {
        var cap = -1;
        var look = -1;
        if at + 1 < src.len && src[at] == '?' {
            let k = src[at + 1];
            at += 2;
            if k == '!' { look = 1; } else if k == '=' { look = 0; } else if k != ':' { fail("Invalid '(?...)' zero-width assertion in regular expression"); }
        } else {
            n_groups++;
            cap = n_groups;
        }
        let inner = parse_alt();
        if at >= src.len || src[at] != ')' { fail(MISMATCHED_PAREN); return inner; }
        at++;
        if look >= 0 { return node(Node { kind: NodeKind.Look, a: inner, b: look }); }
        return node(Node { kind: NodeKind.Group, a: inner, b: cap });
    }
    if ch == '[' {
        let s = new_set();
        var neg = false;
        if at < src.len && src[at] == '^' { neg = true; at++; }
        var first = true;
        while at < src.len && (src[at] != ']' || first) {
            first = false;
            var lo: i64 = src[at];
            at++;
            if lo == '\\' {
                guard at < src.len else { fail("Unexpected character within '[...]' in regular expression"); break; }
                let e = src[at];
                at++;
                if class_escape(s, e) { continue; }
                lo = escape_byte(e);
            }
            var hi = lo;
            if at + 1 < src.len && src[at] == '-' && src[at + 1] != ']' {
                at++;
                hi = src[at];
                at++;
                if hi == '\\' {
                    guard at < src.len else { fail("Unexpected character within '[...]' in regular expression"); break; }
                    let e = src[at];
                    at++;
                    hi = escape_byte(e);
                }
            }
            if hi < lo { fail("Invalid range in bracket expression."); break; }
            set_add(s, lo, hi);
        }
        if at >= src.len { fail("Unexpected character within '[...]' in regular expression"); return node(Node { kind: NodeKind.Empty }); }
        at++;
        if neg {
            let t = new_set();
            for b in 256 { if !set_has(s, b) { set_add(t, b, b); } }
            return node(Node { kind: NodeKind.Set, a: t });
        }
        return node(Node { kind: NodeKind.Set, a: s });
    }
    if ch == '.' { return node(Node { kind: NodeKind.Any }); }
    if ch == '^' { return node(Node { kind: NodeKind.Bol }); }
    if ch == '$' { return node(Node { kind: NodeKind.Eol }); }
    if ch == '\\' {
        guard at < src.len else { fail("Invalid escape at end of regular expression"); return node(Node { kind: NodeKind.Empty }); }
        let e = src[at];
        at++;
        let s = new_set();
        if class_escape(s, e) { return node(Node { kind: NodeKind.Set, a: s }); }
        return node(Node { kind: NodeKind.Byte, a: escape_byte(e) });
    }
    // a quantifier with nothing before it
    if ch == '*' || ch == '+' || ch == '?' || ch == '{' { fail(MISMATCHED_PAREN); }
    return node(Node { kind: NodeKind.Byte, a: ch });
}

//
// the program: a backtracking machine
//

enum Op { Byte, Any, Set, Split, Jmp, Save, Bol, Eol, Look, LookEnd, Match }
// Split: a first, then b; Save: slot a; Look: negated (b == 1), its end at a
struct Inst { op: Op, a: i64 = 0, b: i64 = 0 }
var prog: Inst[>..] = [];
var fixups: i64[>..] = [];          // jumps and splits to patch, each recursion's from its base on

fn emit(i: Inst) -> i64 {
    prog.push(i);
    return prog.len - 1;
}

recursive fn gen(n: i64) {
    let nd = nodes[n];
    match nd.kind {
        Empty => {},
        Byte => { emit(Inst { op: Op.Byte, a: nd.a }); },
        Any => { emit(Inst { op: Op.Any }); },
        Set => { emit(Inst { op: Op.Set, a: nd.a }); },
        Bol => { emit(Inst { op: Op.Bol }); },
        Eol => { emit(Inst { op: Op.Eol }); },
        Cat => { for k in nd.b { gen(kids[nd.a + k]); } },
        Alt => {
            // Split(first, next) ... each alternative jumps to the end
            let base = fixups.len;
            for k in nd.b {
                if k + 1 < nd.b {
                    let sp = emit(Inst { op: Op.Split });
                    prog[sp].a = prog.len;
                    gen(kids[nd.a + k]);
                    fixups.push(emit(Inst { op: Op.Jmp }));
                    prog[sp].b = prog.len;
                } else {
                    gen(kids[nd.a + k]);
                }
            }
            for i in base..fixups.len { prog[fixups[i]].a = prog.len; }
            fixups.resize(base);
        },
        Group => {
            if nd.b >= 0 { emit(Inst { op: Op.Save, a: 2 * nd.b }); }
            gen(nd.a);
            if nd.b >= 0 { emit(Inst { op: Op.Save, a: 2 * nd.b + 1 }); }
        },
        Look => {
            let lk = emit(Inst { op: Op.Look, b: nd.b });
            gen(nd.a);
            emit(Inst { op: Op.LookEnd });
            prog[lk].a = prog.len;
        },
        Repeat => {
            for _ in nd.b { gen(nd.a); }
            if nd.c < 0 {
                // a loop: Split(body, out), or (out, body) when lazy
                let sp = emit(Inst { op: Op.Split });
                gen(nd.a);
                emit(Inst { op: Op.Jmp, a: sp });
                let out = prog.len;
                prog[sp].a = if nd.lazy { out } else { sp + 1 };
                prog[sp].b = if nd.lazy { sp + 1 } else { out };
            } else {
                // up to c - b more, each optional
                let base = fixups.len;
                for _ in nd.b..nd.c {
                    fixups.push(emit(Inst { op: Op.Split }));
                    gen(nd.a);
                }
                let out = prog.len;
                for i in base..fixups.len {
                    let sp = fixups[i];
                    prog[sp].a = if nd.lazy { out } else { sp + 1 };
                    prog[sp].b = if nd.lazy { sp + 1 } else { out };
                }
                fixups.resize(base);
            }
        },
    }
}

// Compiles pattern: false when it does not parse.
fn compile(pattern: const u8[:]) -> bool {
    nodes.clear();
    kids.clear();
    stack.clear();
    sets.clear();
    prog.clear();
    fixups.clear();
    src.clear();
    src.append(pattern);
    at = 0;
    n_groups = 0;
    bad = false;
    err.clear();
    let root = parse_alt();
    // a ')' with no '(' before it
    if !bad && at != src.len { fail(MISMATCHED_PAREN); }
    if bad { return false; }
    emit(Inst { op: Op.Save, a: 0 });
    gen(root);
    emit(Inst { op: Op.Save, a: 1 });
    emit(Inst { op: Op.Match });
    return true;
}

// The saved positions of the last match: 2 per group, the whole match's first.
var caps: i64[>..] = [];

// A thread to go back to: an instruction at a position, or (pc < 0) a
// capture slot's value to restore.
struct Back { pc: i64, pos: i64 }
// each run's states visited and threads to go back to, from its bases on (a lookahead runs above them)
var visited: u64[>..] = [];
var backs: Back[>..] = [];

// Runs the program from pc at pos, anchored, until Match (or LookEnd inside
// a lookahead): whether it got there.
recursive fn run(text: const u8[:], pc0: i64, pos0: i64, look: bool) -> bool {
    let n_pos = text.len + 1;
    let vbase = visited.len;
    visited.resize(vbase + (prog.len * n_pos + 63) / 64, 0);
    let bbase = backs.len;
    backs.push(Back { pc: pc0, pos: pos0 });
    var result = false;
    while backs.len > bbase && !result {
        let bk = backs[backs.len - 1];
        backs.pop();
        if bk.pc < 0 {
            // undo a capture
            caps[-bk.pc - 1] = bk.pos;
            continue;
        }
        var pc = bk.pc;
        var pos = bk.pos;
        loop {
            let key = pc * n_pos + pos;
            if (visited[vbase + key / 64] >> (key % 64) as! u64) & 1 != 0 { break; }
            visited[vbase + key / 64] |= (1 as u64) << (key % 64) as! u64;
            let ins = prog[pc];
            var ok = true;
            match ins.op {
                Byte => { ok = pos < text.len && text[pos] == ins.a; if ok { pos++; pc++; } },
                Any => { ok = pos < text.len && text[pos] != '\n' && text[pos] != '\r'; if ok { pos++; pc++; } },
                Set => { ok = pos < text.len && set_has(ins.a, text[pos]); if ok { pos++; pc++; } },
                Split => {
                    backs.push(Back { pc: ins.b, pos: pos });
                    pc = ins.a;
                },
                Jmp => { pc = ins.a; },
                Save => {
                    if !look {
                        backs.push(Back { pc: -ins.a - 1, pos: caps[ins.a] });
                        caps[ins.a] = pos;
                    }
                    pc++;
                },
                Bol => { ok = pos == 0; if ok { pc++; } },
                Eol => { ok = pos == text.len; if ok { pc++; } },
                Look => {
                    let found = run(text, pc + 1, pos, true);
                    ok = found != (ins.b == 1);
                    if ok { pc = ins.a; }
                },
                LookEnd, Match => { result = true; },
            }
            if !ok || result { break; }
        }
    }
    visited.resize(vbase);
    backs.resize(bbase);
    return result;
}

// llama_grammar_trigger_pattern::find: where the grammar starts in input,
// or -1: a pattern from ^ to $ matched against the whole input
// (regex_match), any other searched for anywhere in it (regex_search); then
// the first group that matched something, or the match itself.
fn find(pattern: const u8[:], input: const u8[:]) -> i64 {
    guard compile(pattern) else { return -1; }
    let full = pattern.len > 0 && pattern[0] == '^' && pattern[pattern.len - 1] == '$';
    for start in 0..input.len + 1 {
        if full && start > 0 { break; }
        caps.clear();
        caps.resize(2 * (n_groups + 1), -1);
        guard run(input, 0, start, false) else { continue; }
        if full && caps[1] != input.len { continue; }
        for g in 1..n_groups + 1 {
            if caps[2 * g] >= 0 && caps[2 * g + 1] > caps[2 * g] { return caps[2 * g]; }
        }
        return caps[0];
    }
    return -1;
}

// Why pattern does not parse, as std::regex's constructor throws it, or nothing.
fn error_of(pattern: const u8[:]) -> u8[>..] {
    if compile(pattern) { return []; }
    return str(err);
}
