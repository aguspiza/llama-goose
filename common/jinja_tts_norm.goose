// llama.cpp's TTS normalization patterns: a small matching language of its
// own (docs/tts-norm-patterns.md in llama.cpp, not a regex engine), and the
// functions a task template ("tts") gets: tts_norm_scan(text, rules),
// tts_norm_sub(text, pattern, repl), tts_dict(name, key) over the model's
// dictionaries, and tts_g2p(word): the phonemes of tiny-voca's letter-to-sound
// model when its mmproj is loaded (tts_g2p), else none. They are not
// global builtins: chat templates do not see them (add_tts_builtins).
// A pattern is parsed into the arenas below on each call, its nodes,
// sequences and alternatives kept by index; the matcher is PEG-style, the
// first alternative that matches wins and quantifiers never give back.
// port-of: common/chat-tts-norm.cpp
import std;
import exception;
import .jinja;
import .jinja_runtime;
import .jinja_builtins;
import .jdoc;
import .tts_g2p;

namespace jinja;

//
// character classes, by explicit codepoint ranges ([lo, hi] pairs)
//

let TTS_SPACE: u32[20] = [
    0x0009, 0x000D, 0x0020, 0x0020, 0x0085, 0x0085, 0x00A0, 0x00A0, 0x1680, 0x1680,
    0x2000, 0x200A, 0x2028, 0x2029, 0x202F, 0x202F, 0x205F, 0x205F, 0x3000, 0x3000,
];

let TTS_PUNCT: u32[56] = [
    0x0021, 0x002F, 0x003A, 0x0040, 0x005B, 0x0060, 0x007B, 0x007E,
    0x00A1, 0x00A9, 0x00AB, 0x00B4, 0x00B6, 0x00B9, 0x00BB, 0x00BF, 0x00D7, 0x00D7, 0x00F7, 0x00F7,
    0x2010, 0x2027, 0x2030, 0x205E, 0x20A0, 0x20CF, 0x2100, 0x218F, 0x2190, 0x2BFF,
    0x3001, 0x3003, 0x3008, 0x3020, 0x3030, 0x3030, 0x303D, 0x303D, 0x30FB, 0x30FB,
    0xFE10, 0xFE19, 0xFE30, 0xFE4F, 0xFE50, 0xFE6B,
    0xFF01, 0xFF0F, 0xFF1A, 0xFF20, 0xFF3B, 0xFF40, 0xFF5B, 0xFF65,
    0x1F000, 0x1FAFF,
];

let TTS_CONTROL: u32[10] = [0x0000, 0x001F, 0x007F, 0x009F, 0x200B, 0x200F, 0x2060, 0x206F, 0xFEFF, 0xFEFF];

let TTS_HAN: u32[18] = [
    0x2E80, 0x2FDF, 0x3005, 0x3005, 0x3007, 0x3007, 0x3021, 0x3029, 0x3038, 0x303B,
    0x3400, 0x4DBF, 0x4E00, 0x9FFF, 0xF900, 0xFAFF, 0x20000, 0x323AF,
];

fn tts_in(ranges: const u32[:], c: u32) -> bool {
    var k = 0;
    while k < ranges.len {
        if c >= ranges[k] && c <= ranges[k + 1] { return true; }
        k += 2;
    }
    return false;
}

fn tts_is_alpha(c: u32) -> bool {
    if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') { return true; }
    if c == 0xAA || c == 0xB5 || c == 0xBA { return true; }
    return c >= 0xC0 && !tts_in(TTS_SPACE[..], c) && !tts_in(TTS_PUNCT[..], c) && !tts_in(TTS_CONTROL[..], c);
}

fn tts_is_digit(c: u32) -> bool { c >= '0' && c <= '9' }

// kind is one of "dspawulhc"
fn tts_class_match(kind: u8, c: u32) -> bool {
    return match kind {
        'd' => tts_is_digit(c),
        's' => tts_in(TTS_SPACE[..], c),
        'p' => tts_in(TTS_PUNCT[..], c),
        'a' => tts_is_alpha(c),
        'w' => tts_is_alpha(c) || tts_is_digit(c),
        'u' => c >= 'A' && c <= 'Z',
        'l' => c >= 'a' && c <= 'z',
        'h' => tts_in(TTS_HAN[..], c),
        'c' => tts_in(TTS_CONTROL[..], c),
        _ => false,
    };
}

fn tts_lower(c: u32) -> u32 { if c >= 'A' && c <= 'Z' { c + 32 } else { c } }

fn tts_swapcase(c: u32) -> u32 {
    if c >= 'A' && c <= 'Z' { return c + 32; }
    if c >= 'a' && c <= 'z' { return c - 32; }
    return c;
}

fn tts_is_class_letter(c: u32) -> bool {
    let l = tts_lower(c);
    return l == 'd' || l == 's' || l == 'p' || l == 'a' || l == 'w' || l == 'u' || l == 'l' || l == 'h' || l == 'c';
}

fn tts_is_ascii_alnum(c: u32) -> bool { tts_is_digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') }

// s's codepoints into cpts, each invalid byte one U+FFFD; offs[i] is the
// byte offset of codepoint i, offs[n] the text's size.
fn tts_decode_utf8(s: const u8[:], cpts: u32[>..<]&, offs: i64[>..<]&) {
    cpts.clear();
    offs.clear();
    var i = 0;
    while i < s.len {
        offs.push(i);
        let c = s[i];
        var cp: u32 = 0;
        var len = 0;
        if c < 0x80 { cp = c; len = 1; }
        else if c & 0xE0 == 0xC0 { cp = c & 0x1F; len = 2; }
        else if c & 0xF0 == 0xE0 { cp = c & 0x0F; len = 3; }
        else if c & 0xF8 == 0xF0 { cp = c & 0x07; len = 4; }
        var ok = len > 0 && i + len <= s.len;
        var k = 1;
        while ok && k < len {
            let cc = s[i + k];
            if cc & 0xC0 != 0x80 { ok = false; } else { cp = (cp << 6) | (cc & 0x3F); }
            k++;
        }
        if ok { cpts.push(cp); i += len; } else { cpts.push(0xFFFD); i += 1; }
    }
    offs.push(s.len);
}

//
// the pattern's tree
//

enum TtsOp { Literal, Set, Any, Start, End, Boundary, Group, Lookahead, Lookbehind }

// alts: the node's alternatives, tts_alts[alts..alts + n_alts] (sequence ids);
// a lookbehind has one sequence of one item
struct TtsNode {
    op: TtsOp,
    cp: u32 = 0,            // a literal's codepoint
    set: i64 = -1,          // a set's, in tts_sets
    alts: i64 = 0,
    n_alts: i64 = 0,
    capture: i64 = -1,      // a group's capture, -1 when it captures nothing
    neg: bool = false,      // a lookaround's
}

struct TtsItem { node: i64, min: i64, max: i64 }
struct TtsSeq { at: i64, n: i64 }           // tts_items[at..at + n]
// ranges: tts_ranges[2 * ranges..], classes: tts_classes[classes..] (the
// class letter, 0x80 set for a negated one)
struct TtsSet { neg: bool, ranges: i64, n_ranges: i64, classes: i64, n_classes: i64 }

let TTS_INF = 2147483647;
let TTS_MAX_REPEAT = 1000;
let TTS_MAX_PATTERN_LEN = 4096;

var tts_nodes: TtsNode[>..<] = [];
var tts_items: TtsItem[>..<] = [];
var tts_seqs: TtsSeq[>..<] = [];
var tts_alts: i64[>..<] = [];
var tts_sets: TtsSet[>..<] = [];
var tts_ranges: u32[>..<] = [];
var tts_classes: u8[>..<] = [];
// what a sequence and a list of alternatives being parsed hold, above what the
// enclosing ones hold
var tts_item_stack: TtsItem[>..<] = [];
var tts_alt_stack: i64[>..<] = [];

fn tts_clear() {
    tts_nodes.clear();
    tts_items.clear();
    tts_seqs.clear();
    tts_alts.clear();
    tts_sets.clear();
    tts_ranges.clear();
    tts_classes.clear();
    tts_item_stack.clear();
    tts_alt_stack.clear();
}

fn tts_is_zero_width(op: TtsOp) -> bool {
    return match op { Start, End, Boundary, Lookahead, Lookbehind => true, _ => false };
}

//
// the parser
//

var tts_src: u32[>..<] = [];     // the pattern's codepoints
var tts_src_offs: i64[>..<] = [];
var tts_p = 0;
var tts_n_caps = 0;

fn tts_parse_fail(msg: const u8[:]) {
    fail(str("invalid TTS norm pattern: ", msg, " at position ", tts_p));
}

fn tts_eof() -> bool { tts_p >= tts_src.len }
fn tts_peek_is(c: u32) -> bool { !tts_eof() && tts_src[tts_p] == c }

fn tts_expect(c: u32, what: const u8[:]) {
    if !tts_peek_is(c) { tts_parse_fail(str("expected ", what)); }
    tts_p++;
}

fn tts_new_node(n: TtsNode) -> i64 {
    tts_nodes.push(n);
    return tts_nodes.len - 1;
}

// Alternatives separated by '|': where their sequence ids start in
// tts_alts, and how many.
recursive fn tts_parse_alts() -> i64, i64 {
    let start = tts_alt_stack.len;
    let first = tts_parse_seq();
    tts_alt_stack.push(first);
    while tts_peek_is('|') {
        tts_p++;
        let s = tts_parse_seq();
        tts_alt_stack.push(s);
    }
    let at = tts_alts.len;
    for k in start..tts_alt_stack.len { tts_alts.push(tts_alt_stack[k]); }
    let n = tts_alt_stack.len - start;
    while tts_alt_stack.len > start { tts_alt_stack.pop(); }
    return at, n;
}

recursive fn tts_parse_seq() -> i64 {
    let start = tts_item_stack.len;
    while !tts_eof() && tts_src[tts_p] != '|' && tts_src[tts_p] != ')' {
        let node = tts_parse_atom();
        let item = tts_parse_quantifier(node);
        tts_item_stack.push(item);
    }
    let at = tts_items.len;
    for k in start..tts_item_stack.len { tts_items.push(tts_item_stack[k]); }
    let n = tts_item_stack.len - start;
    while tts_item_stack.len > start { tts_item_stack.pop(); }
    tts_seqs.push(TtsSeq { at: at, n: n });
    return tts_seqs.len - 1;
}

fn tts_parse_int() -> i64 {
    if tts_eof() || !tts_is_digit(tts_src[tts_p]) { tts_parse_fail("expected number in quantifier"); }
    var v = 0;
    while !tts_eof() && tts_is_digit(tts_src[tts_p]) {
        v = v * 10 + (tts_src[tts_p] - '0');
        if v > TTS_MAX_REPEAT { tts_parse_fail(str("repetition count exceeds ", TTS_MAX_REPEAT)); }
        tts_p++;
    }
    return v;
}

fn tts_is_quantifier(c: u32) -> bool { c == '?' || c == '*' || c == '+' || c == '{' }

// The node with its quantifier, if one follows.
fn tts_parse_quantifier(node: i64) -> TtsItem {
    var item = TtsItem { node: node, min: 1, max: 1 };
    if tts_eof() || !tts_is_quantifier(tts_src[tts_p]) { return item; }
    let c = tts_src[tts_p];
    if tts_is_zero_width(tts_nodes[node].op) { tts_parse_fail("zero-width assertion cannot be repeated"); }
    tts_p++;
    match c {
        '?' => { item.min = 0; item.max = 1; },
        '*' => { item.min = 0; item.max = TTS_INF; },
        '+' => { item.min = 1; item.max = TTS_INF; },
        _ => {
            item.min = tts_parse_int();
            item.max = item.min;
            if tts_peek_is(',') {
                tts_p++;
                item.max = if tts_peek_is('}') { TTS_INF } else { tts_parse_int() };
            }
            tts_expect('}', "'}' to close quantifier");
            if item.max < item.min { tts_parse_fail("quantifier max is smaller than min"); }
        },
    }
    if !tts_eof() && tts_is_quantifier(tts_src[tts_p]) { tts_parse_fail("multiple quantifiers"); }
    return item;
}

// After '(': a group, a lookahead or a lookbehind.
recursive fn tts_parse_group() -> i64 {
    var op = TtsOp.Group;
    var neg = false;
    var capture = -1;
    if tts_peek_is('?') {
        tts_p++;
        if tts_eof() { tts_parse_fail("unterminated group"); }
        let c = tts_src[tts_p];
        if c == ':' {
            tts_p++;
        } else if c == '=' || c == '!' {
            tts_p++;
            op = TtsOp.Lookahead;
            neg = c == '!';
        } else if c == '<' && tts_p + 1 < tts_src.len && (tts_src[tts_p + 1] == '=' || tts_src[tts_p + 1] == '!') {
            neg = tts_src[tts_p + 1] == '!';
            tts_p += 2;
            if tts_eof() || tts_src[tts_p] == ')' { tts_parse_fail("lookbehind must contain exactly one codepoint matcher"); }
            let atom = tts_parse_atom();
            let aop = tts_nodes[atom].op;
            if aop != TtsOp.Literal && aop != TtsOp.Set && aop != TtsOp.Any { tts_parse_fail("lookbehind must contain exactly one codepoint matcher"); }
            if !tts_peek_is(')') { tts_parse_fail("lookbehind must contain exactly one codepoint matcher"); }
            tts_p++;
            tts_items.push(TtsItem { node: atom, min: 1, max: 1 });
            tts_seqs.push(TtsSeq { at: tts_items.len - 1, n: 1 });
            tts_alts.push(tts_seqs.len - 1);
            return tts_new_node(TtsNode { op: TtsOp.Lookbehind, alts: tts_alts.len - 1, n_alts: 1, neg: neg, .. });
        } else if c == 'i' {
            tts_parse_fail("(?i) is only allowed at the start of the pattern");
        } else {
            tts_parse_fail("unknown group type");
        }
    } else {
        capture = tts_n_caps;
        tts_n_caps++;
    }
    let at, n = tts_parse_alts();
    tts_expect(')', "')' to close group");
    return tts_new_node(TtsNode { op: op, alts: at, n_alts: n, capture: capture, neg: neg, .. });
}

// After '%', in a set or not: a class (its letter, 0x80 set when negated),
// %b outside a set (-2), or a literal's codepoint (above 0x100: not a
// class; the codepoint is lit).
enum TtsEscape { Class, Boundary, Literal }

fn tts_parse_escape(in_set: bool) -> TtsEscape, u8, u32 {
    if tts_eof() { tts_parse_fail("dangling '%'"); }
    let e = tts_src[tts_p];
    tts_p++;
    if tts_is_class_letter(e) {
        let neg: u8 = if e >= 'A' && e <= 'Z' { 0x80 } else { 0 };
        return TtsEscape.Class, (tts_lower(e) as! u8) | neg, 0;
    }
    if e == 'b' && !in_set { return TtsEscape.Boundary, 0, 0; }
    if tts_is_ascii_alnum(e) {
        tts_p--;
        var m: u8[>..] = [];
        m.append("unknown escape '%");
        m.push(e as! u8);
        m.append("'");
        tts_parse_fail(m);
    }
    return TtsEscape.Literal, 0, e;
}

// After '['.
fn tts_parse_set() -> i64 {
    var st = TtsSet { neg: false, ranges: tts_ranges.len / 2, n_ranges: 0, classes: tts_classes.len, n_classes: 0 };
    if tts_peek_is('^') { st.neg = true; tts_p++; }
    var empty = true;
    loop {
        if tts_eof() { tts_parse_fail("unterminated set"); }
        if tts_src[tts_p] == ']' { tts_p++; break; }
        empty = false;
        var lo: u32 = 0;
        if tts_src[tts_p] == '%' {
            tts_p++;
            let kind, cls, lit = tts_parse_escape(true);
            if kind == TtsEscape.Class {
                tts_classes.push(cls);
                st.n_classes++;
                continue;
            }
            lo = lit;
        } else {
            lo = tts_src[tts_p];
            tts_p++;
        }
        var hi = lo;
        if tts_peek_is('-') && tts_p + 1 < tts_src.len && tts_src[tts_p + 1] != ']' {
            tts_p++;
            if tts_src[tts_p] == '%' {
                tts_p++;
                let kind, cls, lit = tts_parse_escape(true);
                if kind == TtsEscape.Class { tts_parse_fail("character class cannot be used in a range"); }
                hi = lit;
            } else {
                hi = tts_src[tts_p];
                tts_p++;
            }
            if hi < lo { tts_parse_fail("invalid range in set"); }
        }
        tts_ranges.push(lo);
        tts_ranges.push(hi);
        st.n_ranges++;
    }
    if empty { tts_parse_fail("empty set"); }
    tts_sets.push(st);
    return tts_sets.len - 1;
}

recursive fn tts_parse_atom() -> i64 {
    let c = tts_src[tts_p];
    tts_p++;
    match c {
        '(' => { return tts_parse_group(); },
        '[' => {
            let s = tts_parse_set();
            return tts_new_node(TtsNode { op: TtsOp.Set, set: s, .. });
        },
        '.' => { return tts_new_node(TtsNode { op: TtsOp.Any, .. }); },
        '^' => { return tts_new_node(TtsNode { op: TtsOp.Start, .. }); },
        '$' => { return tts_new_node(TtsNode { op: TtsOp.End, .. }); },
        '%' => {
            let kind, cls, lit = tts_parse_escape(false);
            return match kind {
                Class => {
                    tts_sets.push(TtsSet { neg: false, ranges: tts_ranges.len / 2, n_ranges: 0, classes: tts_classes.len, n_classes: 1 });
                    tts_classes.push(cls);
                    tts_new_node(TtsNode { op: TtsOp.Set, set: tts_sets.len - 1, .. })
                },
                Boundary => tts_new_node(TtsNode { op: TtsOp.Boundary, .. }),
                Literal => tts_new_node(TtsNode { op: TtsOp.Literal, cp: lit, .. }),
            };
        },
        '?', '*', '+', '{' => {
            tts_p--;
            tts_parse_fail("nothing to repeat");
        },
        ']', '}' => {
            tts_p--;
            var m: u8[>..] = [];
            m.append("unescaped '");
            m.push(c as! u8);
            m.append("', use '%");
            m.push(c as! u8);
            m.append("'");
            tts_parse_fail(m);
        },
        _ => {},
    }
    return tts_new_node(TtsNode { op: TtsOp.Literal, cp: c, .. });
}

// A compiled pattern: its top alternatives, its captures and (?i).
struct TtsPattern { alts: i64, n_alts: i64, n_caps: i64, icase: bool }

// common_tts_norm_pattern's constructor: fails on an invalid pattern.
fn tts_compile(src: const u8[:]) -> TtsPattern {
    if src.len > TTS_MAX_PATTERN_LEN {
        fail(str("invalid TTS norm pattern: pattern is longer than ", TTS_MAX_PATTERN_LEN, " bytes"));
    }
    tts_decode_utf8(src, tts_src, tts_src_offs);
    tts_p = 0;
    tts_n_caps = 0;
    var icase = false;
    if tts_src.len >= 4 && tts_src[0] == '(' && tts_src[1] == '?' && tts_src[2] == 'i' && tts_src[3] == ')' {
        icase = true;
        tts_p = 4;
    }
    let at, n = tts_parse_alts();
    if !tts_eof() { tts_parse_fail("unbalanced ')'"); }
    return TtsPattern { alts: at, n_alts: n, n_caps: tts_n_caps, icase: icase };
}

//
// the matcher
//

var tts_text: u32[>..<] = [];    // the text's codepoints
var tts_text_offs: i64[>..<] = [];
var tts_icase = false;
var tts_caps: i64[>..<] = [];    // each capture's [start, end) codepoints, -1 for none
var tts_saved: i64[>..<] = [];   // the captures saved by the matches being tried

fn tts_save() -> i64 {
    let s = tts_saved.len;
    tts_saved.append(tts_caps);
    return s;
}

fn tts_drop(s: i64) { while tts_saved.len > s { tts_saved.pop(); } }

fn tts_restore(s: i64) {
    for k in tts_caps.len { tts_caps[k] = tts_saved[s + k]; }
    tts_drop(s);
}

fn tts_is_w(i: i64) -> bool { i < tts_text.len && tts_class_match('w', tts_text[i]) }

fn tts_set_test(st: TtsSet, x: u32) -> bool {
    for k in st.n_ranges {
        if x >= tts_ranges[2 * (st.ranges + k)] && x <= tts_ranges[2 * (st.ranges + k) + 1] { return true; }
    }
    for k in st.n_classes {
        let cls = tts_classes[st.classes + k];
        if tts_class_match(cls & 0x7F, x) != (cls & 0x80 != 0) { return true; }
    }
    return false;
}

fn tts_set_match(set: i64, c: u32) -> bool {
    let st = tts_sets[set];
    var m = tts_set_test(st, c);
    if !m && tts_icase {
        let o = tts_swapcase(c);
        if o != c { m = tts_set_test(st, o); }
    }
    return m != st.neg;
}

// Whether one of the alternatives matches at i, and where it ends.
recursive fn tts_match_alts(alts: i64, n: i64, i: i64) -> bool, i64 {
    for k in n {
        let s = tts_save();
        let ok, e = tts_match_seq(tts_alts[alts + k], i);
        if ok {
            tts_drop(s);
            return true, e;
        }
        tts_restore(s);
    }
    return false, i;
}

recursive fn tts_match_seq(seq: i64, i: i64) -> bool, i64 {
    let sq = tts_seqs[seq];
    var pos = i;
    for j in sq.n {
        let it = tts_items[sq.at + j];
        let is_group = tts_nodes[it.node].op == TtsOp.Group;
        var count = 0;
        while count < it.max {
            let s = if is_group { tts_save() } else { -1 };
            let ok, e = tts_match_once(it.node, pos);
            if !ok {
                if is_group { tts_restore(s); }
                break;
            }
            if is_group { tts_drop(s); }
            if e == pos {
                // an empty iteration would repeat forever, it satisfies any remaining minimum
                count = max(count + 1, it.min);
                break;
            }
            pos = e;
            count++;
        }
        if count < it.min { return false, i; }
    }
    return true, pos;
}

recursive fn tts_match_once(node: i64, i: i64) -> bool, i64 {
    let nd = tts_nodes[node];
    let n = tts_text.len;
    match nd.op {
        Literal => {
            let ok = i < n && (tts_text[i] == nd.cp || (tts_icase && tts_lower(tts_text[i]) == tts_lower(nd.cp)));
            return ok, i + 1;
        },
        Set => { return i < n && tts_set_match(nd.set, tts_text[i]), i + 1; },
        Any => { return i < n, i + 1; },
        Start => { return i == 0, i; },
        End => { return i == n, i; },
        Boundary => { return (i > 0 && tts_is_w(i - 1)) != tts_is_w(i), i; },
        Group => {
            let ok, e = tts_match_alts(nd.alts, nd.n_alts, i);
            if !ok { return false, i; }
            if nd.capture >= 0 {
                tts_caps[2 * nd.capture] = i;
                tts_caps[2 * nd.capture + 1] = e;
            }
            return true, e;
        },
        Lookahead => {
            // captures made inside a lookahead are discarded
            let s = tts_save();
            let ok, e = tts_match_alts(nd.alts, nd.n_alts, i);
            tts_restore(s);
            return ok != nd.neg, i;
        },
        Lookbehind => {
            var ok = false;
            if i > 0 {
                let inner = tts_items[tts_seqs[tts_alts[nd.alts]].at].node;
                let m, e = tts_match_once(inner, i - 1);
                ok = m && e == i;
            }
            return ok != nd.neg, i;
        },
    }
}

// match_at: whether pattern p matches the text at codepoint pos, and where
// it ends; the captures are in tts_caps.
fn tts_match_at(p: TtsPattern, pos: i64) -> bool, i64 {
    tts_icase = p.icase;
    tts_caps.clear();
    for k in 2 * p.n_caps { tts_caps.push(-1); }
    tts_saved.clear();
    return tts_match_alts(p.alts, p.n_alts, pos);
}

//
// scan and sub
//

// A segment of the text (byte offsets): the rule that matched it, -1 for
// text no rule matched; its groups' [start, end) bytes in
// tts_seg_groups[2 * groups..], -1 for one that did not take part.
struct TtsSeg { rule: i64, start: i64, end: i64, groups: i64, n_groups: i64 }

var tts_segs: TtsSeg[>..<] = [];
var tts_seg_groups: i64[>..<] = [];

// common_tts_norm_scan: text split into the segments of rules (tried in
// order at each position, the first non-empty match wins) and the
// unmatched runs between them, into tts_segs.
fn tts_scan(text: const u8[:], rules: const TtsPattern[:]) {
    tts_decode_utf8(text, tts_text, tts_text_offs);
    tts_segs.clear();
    tts_seg_groups.clear();
    let n = tts_text.len;
    var i = 0;
    var pending = 0;    // where the current unmatched run starts
    while i < n {
        var matched = false;
        for r in rules.len {
            let ok, end = tts_match_at(rules[r], i);
            if ok && end > i {
                if pending < i {
                    tts_segs.push(TtsSeg { rule: -1, start: tts_text_offs[pending], end: tts_text_offs[i], groups: 0, n_groups: 0 });
                }
                let g = tts_seg_groups.len / 2;
                for k in rules[r].n_caps {
                    let a = tts_caps[2 * k];
                    tts_seg_groups.push(if a < 0 { -1 } else { tts_text_offs[a] });
                    tts_seg_groups.push(if a < 0 { -1 } else { tts_text_offs[tts_caps[2 * k + 1]] });
                }
                tts_segs.push(TtsSeg { rule: r, start: tts_text_offs[i], end: tts_text_offs[end], groups: g, n_groups: rules[r].n_caps });
                i = end;
                pending = i;
                matched = true;
                break;
            }
        }
        if !matched { i++; }
    }
    if pending < n {
        tts_segs.push(TtsSeg { rule: -1, start: tts_text_offs[pending], end: tts_text_offs[n], groups: 0, n_groups: 0 });
    }
}

// common_tts_norm_sub: every match of p in text replaced by repl, whose
// %0 is the whole match, %1..%9 its groups and %% a percent sign.
fn tts_sub(text: const u8[:], p: TtsPattern, repl: const u8[:]) -> u8[>..] {
    // the replacement is checked before anything is matched (tts_norm_parse_repl)
    var i = 0;
    while i < repl.len {
        if repl[i] == '%' {
            if i + 1 >= repl.len { fail("invalid TTS norm replacement: dangling '%'"); }
            let c = repl[i + 1];
            if c >= '0' && c <= '9' {
                if (c - '0') > p.n_caps {
                    var m: u8[>..] = [];
                    m.append("invalid TTS norm replacement: group %");
                    m.push(c);
                    m.append(" does not exist");
                    fail(m);
                }
            } else if c != '%' {
                var m: u8[>..] = [];
                m.append("invalid TTS norm replacement: unknown escape '%");
                m.push(c);
                m.append("'");
                fail(m);
            }
            i += 2;
        } else {
            i++;
        }
    }
    var out: u8[>..] = [];
    let one: TtsPattern[1] = [p];
    tts_scan(text, one[..]);
    for seg in tts_segs {
        if seg.rule < 0 {
            out.append(text[seg.start..seg.end]);
            continue;
        }
        var k = 0;
        while k < repl.len {
            if repl[k] != '%' {
                out.push(repl[k]);
                k++;
                continue;
            }
            let c = repl[k + 1];
            k += 2;
            if c == '%' {
                out.push('%');
            } else if c == '0' {
                out.append(text[seg.start..seg.end]);
            } else {
                let g = (c - '1') as i64;
                let a = tts_seg_groups[2 * (seg.groups + g)];
                if a >= 0 { out.append(text[a..tts_seg_groups[2 * (seg.groups + g) + 1]]); }
            }
        }
    }
    return out;
}

//
// the model's dictionaries
//

// A dictionary: its name, and its entries tts_entries[first..first + n],
// keys sorted by their bytes; each entry's key and value (a JSON document)
// are spans of tts_dict_text.
struct TtsSpan { at: i64, n: i64 }
struct TtsDict { name: TtsSpan, first: i64, n: i64 }
struct TtsEntry { key: TtsSpan, value: TtsSpan }

var tts_dicts: TtsDict[>..<] = [];
var tts_entries: TtsEntry[>..<] = [];
var tts_dict_text: u8[>..<] = [];
var tts_cur_dict = -1;          // the one tts_dict_add adds to

fn tts_keep(s: const u8[:]) -> TtsSpan {
    let at = tts_dict_text.len;
    tts_dict_text.append(s);
    return TtsSpan { at: at, n: s.len };
}

fn tts_span(s: TtsSpan) -> const u8[:] { tts_dict_text[s.at..s.at + s.n] }

fn tts_dict_index(name: const u8[:]) -> i64 {
    for d, k in tts_dicts { if tts_span(d.name) == name { return k; } }
    return -1;
}

// The dictionaries tts_dict() reads: none.
fn tts_dicts_clear() {
    tts_dicts.clear();
    tts_entries.clear();
    tts_dict_text.clear();
    tts_cur_dict = -1;
}

// Starts the dictionary name, the entries tts_dict_add gives next going to
// it; one of a name already there keeps its entries and gets the new ones
// after them, as a std::map's entry does.
fn tts_dict_begin(name: const u8[:]) {
    let d = tts_dict_index(name);
    if d < 0 {
        let s = tts_keep(name);
        tts_dicts.push(TtsDict { name: s, first: tts_entries.len, n: 0 });
        tts_cur_dict = tts_dicts.len - 1;
        return;
    }
    // its entries moved to the end, where the new ones go
    let old = tts_dicts[d];
    let first = tts_entries.len;
    for k in old.n { tts_entries.push(tts_entries[old.first + k]); }
    tts_dicts[d].first = first;
    tts_cur_dict = d;
}

fn tts_dict_add(key: const u8[:], value: const u8[:]) {
    let k = tts_keep(key);
    let v = tts_keep(value);
    tts_entries.push(TtsEntry { key: k, value: v });
    tts_dicts[tts_cur_dict].n++;
}

// std::string's operator<: by the bytes, unsigned, a prefix first.
fn tts_bytes_less(a: const u8[:], b: const u8[:]) -> bool {
    let n = min(a.len, b.len);
    for i in n { if a[i] != b[i] { return a[i] < b[i]; } }
    return a.len < b.len;
}

// common_tts_dict_find: std::lower_bound's search for key (which keys in
// any order do not break), and its value if it is the key there.
fn tts_dict_find(d: TtsDict, key: const u8[:]) -> bool, i64 {
    var first = 0;
    var len = d.n;
    while len > 0 {
        let half = len >> 1;
        if tts_bytes_less(tts_span(tts_entries[d.first + first + half].key), key) {
            first = first + half + 1;
            len = len - half - 1;
        } else {
            len = half;
        }
    }
    if first == d.n || tts_span(tts_entries[d.first + first].key) != key { return false, -1; }
    return true, d.first + first;
}

//
// the template's functions
//

// The task template's functions, in its context (not global builtins: chat
// templates do not have them).
fn add_tts_builtins(c: Ctx) {
    set_var(c, "tts_norm_scan", mk_func("tts_norm_scan", B_TTS_NORM_SCAN, -1));
    set_var(c, "tts_norm_sub", mk_func("tts_norm_sub", B_TTS_NORM_SUB, -1));
    set_var(c, "tts_dict", mk_func("tts_dict", B_TTS_DICT, -1));
    set_var(c, "tts_g2p", mk_func("tts_g2p", B_TTS_G2P, -1));
}

// rules: a pattern (the rule "match"), a dict {name: pattern} or a list of
// [name, pattern] pairs: their names and patterns, as spans of names.
fn tts_rules(v: i64, names: u8[>..]&, spans: i64[>..]&) {
    fn add(name: const u8[:], pattern: const u8[:]) {
        spans.push(names.len);
        names.append(name);
        spans.push(names.len);
        names.append(pattern);
        spans.push(names.len);
    }
    match kind(v) {
        String => add("match", sbytes(v)),
        Object => {
            for k in obj_len(v) {
                let p = obj_value(v, k);
                if kind(p) != ValKind.String { fail("tts_norm_scan: rule pattern must be a string"); }
                let name = str(sbytes(as_string(obj_key(v, k))));
                add(name, sbytes(p));
            }
        },
        Array, Tuple => {
            for k in arr_len(v) {
                let item = arr_at(v, k);
                let pair = kind(item) == ValKind.Array || kind(item) == ValKind.Tuple;
                if !pair || arr_len(item) != 2 || kind(arr_at(item, 0)) != ValKind.String || kind(arr_at(item, 1)) != ValKind.String {
                    fail("tts_norm_scan: each rule must be a [name, pattern] pair of strings");
                }
                let name = str(sbytes(arr_at(item, 0)));
                add(name, sbytes(arr_at(item, 1)));
            }
        },
        _ => fail(str("tts_norm_scan: rules must be a string, a dict or a list of [name, pattern] pairs, got ", tname(v))),
    }
}

fn tts_norm_scan_builtin(a: Args) -> i64 {
    ensure_count(a, 2, 2);
    let tv = get_pos(a, 0);
    ensure_val(a, tv, 'S');
    let text = str(sbytes(tv));
    let mark = common_mark(tv);
    var names: u8[>..] = [];
    var spans: i64[>..] = [];
    tts_rules(get_pos(a, 1), names, spans);
    tts_clear();
    var pats: TtsPattern[>..] = [];
    var k = 0;
    while k + 2 < spans.len {
        let p = tts_compile(names[spans[k + 1]..spans[k + 2]]);
        pats.push(p);
        k += 3;
    }
    tts_scan(text, pats[..]);
    let out = mk_array();
    for seg in tts_segs {
        let groups = mk_array();
        for g in seg.n_groups {
            let s = tts_seg_groups[2 * (seg.groups + g)];
            // groups that did not take part are empty strings, so they render as nothing and are falsy
            let gv = if s < 0 { mk_str("", mark) } else { mk_str(text[s..tts_seg_groups[2 * (seg.groups + g) + 1]], mark) };
            arr_push(groups, gv);
        }
        let o = mk_object();
        let rule = if seg.rule < 0 { mk_none() } else { mk_str(names[spans[3 * seg.rule]..spans[3 * seg.rule + 1]], 0) };
        obj_set_name(o, "rule", rule);
        obj_set_name(o, "text", mk_str(text[seg.start..seg.end], mark));
        obj_set_name(o, "groups", groups);
        arr_push(out, o);
    }
    return out;
}

fn tts_norm_sub_builtin(a: Args) -> i64 {
    ensure_count(a, 3, 3);
    ensure_vals(a, "SSS", 3);
    let tv = arg(a, 0);
    let text = str(sbytes(tv));
    let pattern = str(sbytes(arg(a, 1)));
    let repl = str(sbytes(arg(a, 2)));
    tts_clear();
    let p = tts_compile(pattern);
    let res = tts_sub(text, p, repl);
    return mk_str(res, common_mark(tv));
}

fn tts_dict_builtin(a: Args) -> i64 {
    ensure_count(a, 2, 2);
    ensure_vals(a, "SS", 2);
    let name = str(sbytes(arg(a, 0)));
    let d = tts_dict_index(name);
    if d < 0 { fail(str("tts_dict: unknown dictionary '", name, "'")); }
    let found, e = tts_dict_find(tts_dicts[d], sbytes(arg(a, 1)));
    if !found { return mk_none(); }
    let doc = str(tts_span(tts_entries[e].value));
    // common_json::parse, then value_from_json: nlohmann's message for a
    // document that is not JSON, the nesting limit's for one too deep
    var v = -1;
    var msg: u8[>..] = [];
    fn convert() { v = from_json(doc, 0); }
    exception::try<Fail>(convert) { f =>
        msg.append(err);
        let nl = jdoc::parse_error_of(doc);
        if nl.len > 0 {
            msg.clear();
            msg.append(nl);
        }
    };
    if v < 0 { fail(msg); }
    return v;
}

fn call_tts(id: i64, a: Args) -> i64 {
    if id == B_TTS_NORM_SCAN { return tts_norm_scan_builtin(a); }
    if id == B_TTS_NORM_SUB { return tts_norm_sub_builtin(a); }
    if id == B_TTS_DICT { return tts_dict_builtin(a); }
    // tts_g2p: the mmproj's letter-to-sound model, through tools/tts' buffer of 512 bytes
    // (mtmd_gen_audio_g2p gives nothing past it); none for no phoneme
    ensure_count(a, 1, 1);
    ensure_vals(a, "S", 1);
    var out: u8[>..] = [];
    tts_g2p::g2p(sbytes(arg(a, 0)), out);
    if out.len == 0 || out.len + 1 > 512 { return mk_none(); }
    return mk_str(out, 0);
}
