// Unicode for the tokenizers: UTF-8, codepoint categories, NFD/NFC, and the
// hand-written pre-tokenizer splitters (vocab_regex's fast paths).
// port-of: src/unicode.cpp src/unicode.h
import std;
import .unicode_data;
namespace unicode;

let MAX_CODEPOINTS = 0x110000;

// Codepoint flags: one category bit, then the helper bits.
let UNDEFINED = 0x0001;
let NUMBER = 0x0002;       // \p{N}
let LETTER = 0x0004;       // \p{L}
let SEPARATOR = 0x0008;    // \p{Z}
let ACCENT_MARK = 0x0010;  // \p{M}
let PUNCTUATION = 0x0020;  // \p{P}
let SYMBOL = 0x0040;       // \p{S}
let CONTROL = 0x0080;      // \p{C}
let MASK_CATEGORIES = 0x00FF;
let WHITESPACE = 0x0100;
let LOWERCASE = 0x0200;
let UPPERCASE = 0x0400;
let NFD = 0x0800;

let OUT_OF_RANGE = 0xFFFFFFFF;

fn build_flags() -> u16[>..] {
    var f: u16[>..] = [];
    f.resize(MAX_CODEPOINTS, UNDEFINED);
    for i in 1..RANGE_START.len {
        let flags = at(RANGE_FLAGS, i - 1) as u16;
        for cpt in (at(RANGE_START, i - 1) as i64)..(at(RANGE_START, i) as i64) { f[cpt] = flags; }
    }
    for i in WHITESPACE_CPTS.len { f[at(WHITESPACE_CPTS, i) as i64] |= WHITESPACE; }
    for i in NFD_TO.len { f[at(NFD_TO, i) as i64] |= NFD; }
    return f;
}

let CPT_FLAGS = build_flags();

fn flags(cpt: u32) -> u16 {
    if cpt < MAX_CODEPOINTS { CPT_FLAGS[cpt] } else { UNDEFINED }
}

fn is(f: u16, bits: u16) -> bool { f & bits != 0 }

fn len_utf8(c: u8) -> i64 {
    let lookup: i64[16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
    return lookup[c >> 4];
}

// The codepoint at s[offset..], and where the next one starts; false where
// llama.cpp throws (bad lead or continuation byte, overlong, out of range).
fn cpt_from_utf8(s: const u8[:], offset: i64) -> u32, i64, bool {
    let c0 = s[offset] as u32;
    if c0 & 0x80 == 0 { return c0, offset + 1, true; }
    if c0 & 0x40 == 0 { return 0, offset, false; }
    fn cont(i: i64) -> bool { i < s.len && s[i] & 0xC0 == 0x80 }
    if c0 & 0x20 == 0 {
        guard cont(offset + 1) else { return 0, offset, false; }
        let r = (c0 & 0x1F) << 6 | s[offset + 1] & 0x3F;
        guard r >= 0x80 else { return 0, offset, false; }
        return r, offset + 2, true;
    }
    if c0 & 0x10 == 0 {
        guard cont(offset + 1) && cont(offset + 2) else { return 0, offset, false; }
        let r = (c0 & 0x0F) << 12 | ((s[offset + 1] & 0x3F) as u32) << 6 | s[offset + 2] & 0x3F;
        guard r >= 0x800 else { return 0, offset, false; }
        return r, offset + 3, true;
    }
    if c0 & 0x08 == 0 {
        guard cont(offset + 1) && cont(offset + 2) && cont(offset + 3) else { return 0, offset, false; }
        let r = (c0 & 0x07) << 18 | ((s[offset + 1] & 0x3F) as u32) << 12 |
                ((s[offset + 2] & 0x3F) as u32) << 6 | s[offset + 3] & 0x3F;
        guard r >= 0x10000 && r <= 0x10FFFF else { return 0, offset, false; }
        return r, offset + 4, true;
    }
    return 0, offset, false;
}

// Invalid bytes become U+FFFD, one per byte.
fn cpts_from_utf8(s: const u8[:]) -> u32[>..] {
    var out: u32[>..] = [];
    var offset = 0;
    while offset < s.len {
        let cpt, next, ok = cpt_from_utf8(s, offset);
        if ok { out.push(cpt); offset = next; } else { out.push(0xFFFD); offset += 1; }
    }
    return out;
}

fn cpt_to_utf8(out: u8[>..]&, cpt: u32) {
    if cpt <= 0x7F {
        out.push(cpt as! u8);
    } else if cpt <= 0x7FF {
        out.push((0xC0 | (cpt >> 6) & 0x1F) as! u8);
        out.push((0x80 | cpt & 0x3F) as! u8);
    } else if cpt <= 0xFFFF {
        out.push((0xE0 | (cpt >> 12) & 0x0F) as! u8);
        out.push((0x80 | (cpt >> 6) & 0x3F) as! u8);
        out.push((0x80 | cpt & 0x3F) as! u8);
    } else if cpt <= 0x10FFFF {
        out.push((0xF0 | (cpt >> 18) & 0x07) as! u8);
        out.push((0x80 | (cpt >> 12) & 0x3F) as! u8);
        out.push((0x80 | (cpt >> 6) & 0x3F) as! u8);
        out.push((0x80 | cpt & 0x3F) as! u8);
    } else {
        abort(str("invalid codepoint ", cpt));
    }
}

fn cpts_to_utf8(out: u8[>..]&, cpts: const u32[:]) { for c in cpts { cpt_to_utf8(out, c); } }

fn flags_from_utf8(s: const u8[:]) -> u16 {
    if s.len == 0 { return UNDEFINED; }
    let cpt, next, ok = cpt_from_utf8(s, 0);
    if !ok { abort("invalid UTF-8"); }
    return flags(cpt);
}

// GPT-2's byte-level encoding: each byte is shown as a printable codepoint.
fn build_byte_cpts() -> u32[256] {
    var map: u32[256] = [0; 256];
    var taken: bool[256] = [false; 256];
    for ch in 0x21..0x7F { map[ch] = ch as u32; taken[ch] = true; }
    for ch in 0xA1..0xAD { map[ch] = ch as u32; taken[ch] = true; }
    for ch in 0xAE..0x100 { map[ch] = ch as u32; taken[ch] = true; }
    var n: u32 = 0;
    for ch in 256 {
        if !taken[ch] { map[ch] = 256 + n; n += 1; }
    }
    return map;
}

let BYTE_CPT = build_byte_cpts();

fn build_cpt_bytes() -> i16[>..] {
    var map: i16[>..] = [];
    map.resize(0x144, -1);
    for ch in 256 { map[BYTE_CPT[ch]] = ch as i16; }
    return map;
}

let CPT_BYTE = build_cpt_bytes();

fn byte_to_utf8(out: u8[>..]&, b: u8) { cpt_to_utf8(out, BYTE_CPT[b]); }

// The byte a GPT-2 byte-level codepoint stands for; false for any other.
fn cpt_to_byte(cpt: u32) -> u8, bool {
    if cpt >= CPT_BYTE.len || CPT_BYTE[cpt] < 0 { return 0, false; }
    return CPT_BYTE[cpt] as! u8, true;
}

// The byte one GPT-2 byte-level character (as UTF-8) stands for.
fn utf8_to_byte(s: const u8[:]) -> u8, bool {
    guard s.len > 0 else { return 0, false; }
    let cpt, next, ok = cpt_from_utf8(s, 0);
    guard ok && next == s.len else { return 0, false; }
    return cpt_to_byte(cpt);
}

fn tolower(cpt: u32) -> u32 {
    let i, found = search(LOWER_FROM, cpt);
    return if found { at(LOWER_TO, i) as u32 } else { cpt };
}

fn is_han(cpt: u32) -> bool {
    return (cpt >= 0x4E00 && cpt <= 0x9FFF)      // CJK Unified Ideographs
        || (cpt >= 0x3400 && cpt <= 0x4DBF)      // extension A
        || (cpt >= 0x20000 && cpt <= 0x2A6DF)    // extension B
        || (cpt >= 0x2A700 && cpt <= 0x2B73F)    // extension C
        || (cpt >= 0x2B740 && cpt <= 0x2B81F)    // extension D
        || (cpt >= 0x2B820 && cpt <= 0x2CEAF)    // extension E
        || (cpt >= 0x2CEB0 && cpt <= 0x2EBEF)    // extension F
        || (cpt >= 0xF900 && cpt <= 0xFAFF)      // compatibility ideographs
        || (cpt >= 0x2F800 && cpt <= 0x2FA1F);   // compatibility supplement
}

fn normalize_nfd(cpts: const u32[:]) -> u32[>..] {
    var out: u32[>..] = [];
    for cpt in cpts {
        let i = upper_bound(NFD_FIRST, cpt) - 1;
        out.push(if at(NFD_FIRST, i) <= cpt && cpt <= at(NFD_LAST, i) { at(NFD_TO, i) as u32 } else { cpt });
    }
    return out;
}

fn canonical_class(cpt: u32) -> u8 {
    let i, found = search(CCC_CPT, cpt);
    return if found { at(CCC_CLASS, i) as u8 } else { 0 };
}

fn canonical_decompose(cpt: u32, out: u32[>..]&, pending: u32[>..<]&) {
    pending.push(cpt);
    while pending.len > 0 {
        let c = pending.pop();
        // Hangul syllables decompose by formula (UAX #15).
        if c >= 0xAC00 && c < 0xAC00 + 11172 {
            let index = c - 0xAC00;
            out.push(0x1100 + index / 588);
            out.push(0x1161 + (index % 588) / 28);
            if index % 28 != 0 { out.push(0x11A7 + index % 28); }
            continue;
        }
        let i, found = search(DEC_CPT, c);
        if !found { out.push(c); continue; }
        if at(DEC_SECOND, i) != 0 { pending.push(at(DEC_SECOND, i) as u32); }
        pending.push(at(DEC_FIRST, i) as u32);
    }
}

fn canonical_compose(first: u32, second: u32) -> u32 {
    if first >= 0x1100 && first < 0x1100 + 19 && second >= 0x1161 && second < 0x1161 + 21 {
        return 0xAC00 + ((first - 0x1100) * 21 + second - 0x1161) * 28;
    }
    if first >= 0xAC00 && first < 0xAC00 + 11172 && (first - 0xAC00) % 28 == 0 &&
       second > 0x11A7 && second < 0x11A7 + 28 {
        return first + second - 0x11A7;
    }
    let i, found = search(COMP_PAIR, (first as u64) << 32 | second);
    return if found { at(COMP_TO, i) as u32 } else { 0 };
}

fn normalize_nfc(cpts: const u32[:]) -> u32[>..] {
    var decomposed: u32[>..] = [];
    {
        var pending: u32[>..<] = [];
        for cpt in cpts { canonical_decompose(cpt, decomposed, pending); }
    }

    // Sort each run of combining marks by class; equal classes keep their order.
    var i = 0;
    while i < decomposed.len {
        if canonical_class(decomposed[i]) == 0 { i += 1; }
        let begin = i;
        while i < decomposed.len && canonical_class(decomposed[i]) != 0 { i += 1; }
        stable_sort(decomposed[begin..i]) { a, b => canonical_class(a) < canonical_class(b) };
    }

    var out: u32[>..] = [];
    var starter = 0;
    var previous_class: u8 = 0;
    for cpt in decomposed {
        let current_class = canonical_class(cpt);
        let composite = if out.len > 0 && (previous_class == 0 || previous_class < current_class) {
            canonical_compose(out[starter], cpt)
        } else { 0 };
        if composite != 0 {
            out[starter] = composite;
        } else {
            if current_class == 0 { starter = out.len; }
            out.push(cpt);
            previous_class = current_class;
        }
    }
    return out;
}


//
// The hand-written pre-tokenizer splitters, vocab_regex's fast paths: each
// takes the text's codepoints and the lengths of the pieces split so far,
// and appends the lengths of the finer pieces, as its regex would.
//

// One piece being split: its codepoints run from ini to end.
struct Piece { cpts: const u32[:], ini: i64, end: i64, prev_end: i64, out: i64[>..]& }

fn cpt_at(p: Piece&, pos: i64) -> u32 {
    if p.ini <= pos && pos < p.end { p.cpts[pos] } else { OUT_OF_RANGE }
}

fn flags_at(p: Piece&, pos: i64) -> u16 {
    if p.ini <= pos && pos < p.end { flags(p.cpts[pos]) } else { 0 }
}

// Ends the current token at end; returns its length.
fn add_token(p: Piece&, end: i64) -> i64 {
    assert(p.prev_end <= end && end <= p.end);
    let len = end - p.prev_end;
    if len > 0 { p.out.push(len); }
    p.prev_end = end;
    return len;
}

// F(piece) for each piece of the split so far.
fn each_piece<F>(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) {
    var start = 0;
    for offset in offsets {
        var p = Piece { cpts: cpts, ini: start, end: start + offset, prev_end: start, out: out };
        assert(p.end <= cpts.len);
        start = p.end;
        F(p);
    }
}

// Unicode simple case folding of a contraction's letters: long s is s.
fn fold_contraction(cpt: u32) -> u32 { if cpt == 0x017F { 's' } else { tolower(cpt) } }

// (?i:'s|'t|'re|'ve|'m|'ll|'d) at pos; the length matched (0 for none).
fn contraction_len(p: Piece&, pos: i64) -> i64 {
    guard cpt_at(p, pos) == '\'' && pos + 1 < p.end else { return 0; }
    let next = fold_contraction(cpt_at(p, pos + 1));
    if next == 's' || next == 't' || next == 'm' || next == 'd' { return 2; }
    if pos + 2 < p.end {
        let next2 = fold_contraction(cpt_at(p, pos + 2));
        if (next == 'r' && next2 == 'e') || (next == 'v' && next2 == 'e') || (next == 'l' && next2 == 'l') {
            return 3;
        }
    }
    return 0;
}

// The whitespace tail shared by the llama3 family:
// \s*[\r\n]+ | \s+(?!\S) | \s+ | one codepoint.
fn whitespace_tail(p: Piece&, pos: i64) -> i64 {
    var n = 0;
    var last_end_r_or_n = 0;
    while is(flags_at(p, pos + n), WHITESPACE) {
        let c = cpt_at(p, pos + n);
        if c == '\r' || c == '\n' { last_end_r_or_n = pos + n + 1; }
        n += 1;
    }
    if last_end_r_or_n > 0 {                          // \s*[\r\n]+
        add_token(p, last_end_r_or_n);
        return last_end_r_or_n;
    }
    if n > 1 && cpt_at(p, pos + n) != OUT_OF_RANGE {  // \s+(?!\S)
        add_token(p, pos + n - 1);
        return pos + n - 1;
    }
    if n > 0 {                                        // \s+
        add_token(p, pos + n);
        return pos + n;
    }
    add_token(p, pos + 1);                            // no match
    return pos + 1;
}

// <space>?[^\s\p{L}\p{N}]+[\r\n]*, with `excluded` the categories it stops at.
// Its first test that a codepoint is there looks at pos (the llama3 family)
// or, with check_next, at the codepoint after the space (Kimi-K2).
// Returns the new position, or -1 when it does not match at pos.
fn punct_run(p: Piece&, pos: i64, excluded: u16, first_flags: u16, check_next: bool = false) -> i64 {
    let c = cpt_at(p, pos);
    var f2 = if c == ' ' { flags_at(p, pos + 1) } else { first_flags };
    let present = if check_next { f2 } else { first_flags };
    guard !is(f2, excluded) && present != 0 else { return -1; }
    var q = pos + (if c == ' ' { 1 } else { 0 });
    while !is(f2, excluded) && f2 != 0 { q += 1; f2 = flags_at(p, q); }
    var c2 = cpt_at(p, q);
    while c2 == '\r' || c2 == '\n' { q += 1; c2 = cpt_at(p, q); }
    add_token(p, q);
    return q;
}

// \p{N}{1,3}: digits in groups of up to three.
fn digits_by_three(p: Piece&, pos: i64) -> i64 {
    var q = pos;
    var ini = q;
    while is(flags_at(p, q), NUMBER) {
        q += 1;
        if q - ini >= 3 { add_token(p, q); ini = q; }
    }
    add_token(p, q);
    return q;
}

// \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})): a run of digits in a leading group
// of len % 3 digits, then groups of three.
fn digits_from_right(p: Piece&, pos0: i64) -> i64 {
    var pos = pos0;
    let digit_start = pos;
    var digit_count = 0;
    while is(flags_at(p, pos), NUMBER) && pos < p.end { digit_count += 1; pos += 1; }
    let remainder = digit_count % 3;
    var current = digit_start;
    if remainder > 0 { add_token(p, current + remainder); current += remainder; }
    while current < digit_start + digit_count { add_token(p, current + 3); current += 3; }
    return pos;
}

// GPT-2: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
fn split_gpt2(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) {
    each_piece(cpts, offsets, out) { p =>
        var pos = p.ini;
        while pos < p.end {
            let c = cpt_at(p, pos);
            let f = flags_at(p, pos);
            if c == '\'' && pos + 1 < p.end {
                let next = cpt_at(p, pos + 1);
                if next == 's' || next == 't' || next == 'm' || next == 'd' {
                    pos += add_token(p, pos + 2);
                    continue;
                }
                if pos + 2 < p.end {
                    let next2 = cpt_at(p, pos + 2);
                    if (next == 'r' && next2 == 'e') || (next == 'v' && next2 == 'e') || (next == 'l' && next2 == 'l') {
                        pos += add_token(p, pos + 3);
                        continue;
                    }
                }
            }
            var f2 = if c == ' ' { flags_at(p, pos + 1) } else { f };
            let space: i64 = if c == ' ' { 1 } else { 0 };
            if is(f2, LETTER) {                                       // <space>?\p{L}+
                pos += space;
                while is(f2, LETTER) { pos += 1; f2 = flags_at(p, pos); }
                add_token(p, pos);
                continue;
            }
            if is(f2, NUMBER) {                                       // <space>?\p{N}+
                pos += space;
                while is(f2, NUMBER) { pos += 1; f2 = flags_at(p, pos); }
                add_token(p, pos);
                continue;
            }
            if !is(f2, WHITESPACE | LETTER | NUMBER) && f2 != 0 {     // <space>?[^\s\p{L}\p{N}]+
                pos += space;
                while !is(f2, WHITESPACE | LETTER | NUMBER) && f2 != 0 { pos += 1; f2 = flags_at(p, pos); }
                add_token(p, pos);
                continue;
            }
            var n = 0;
            while is(flags_at(p, pos + n), WHITESPACE) { n += 1; }
            if n > 1 && cpt_at(p, pos + n) != OUT_OF_RANGE {          // \s+(?!\S)
                pos += n - 1;
                add_token(p, pos);
                continue;
            }
            if n > 0 {                                                // \s+
                pos += n;
                add_token(p, pos);
                continue;
            }
            pos += 1;                                                 // no match
            add_token(p, pos);
        }
    };
}

// The llama3 family:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?L+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// where L is \p{L} (llama3, qwen2), [\p{L}\p{M}] (qwen35), or \p{L}, \p{M},
// ZWNJ and ZWJ (k2-horizon). qwen2 and qwen35 take one digit at a time, and
// llama3_nc has no contractions.
enum Letters { L, Lm, K2Horizon }

fn split_llama3_family(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&,
                       letters: Letters, digits_one_by_one: bool, contractions: bool = true) {
    each_piece(cpts, offsets, out) { p =>
        fn is_letter(pos: i64) -> bool {
            let f = flags_at(p, pos);
            if letters == Letters.L { return is(f, LETTER); }
            if letters == Letters.K2Horizon {
                let c = cpt_at(p, pos);
                if c == 0x200C || c == 0x200D { return true; }
            }
            return is(f, LETTER | ACCENT_MARK);
        }
        let punct_excluded: u16 = if letters == Letters.Lm { WHITESPACE | LETTER | ACCENT_MARK | NUMBER }
                             else { WHITESPACE | LETTER | NUMBER };
        var pos = p.ini;
        while pos < p.end {
            let c = cpt_at(p, pos);
            let f = flags_at(p, pos);
            let n = if contractions { contraction_len(p, pos) } else { 0 };
            if n > 0 { pos += add_token(p, pos + n); continue; }

            if !(c == '\r' || c == '\n' || is(f, NUMBER)) {           // [^\r\n\p{L}\p{N}]?L+
                if is_letter(pos) || is_letter(pos + 1) {
                    pos += 1;
                    while is_letter(pos) { pos += 1; }
                    add_token(p, pos);
                    continue;
                }
            }
            if is(f, NUMBER) {
                if digits_one_by_one {                                 // \p{N}
                    pos += 1;
                    add_token(p, pos);
                } else {                                               // \p{N}{1,3}
                    pos = digits_by_three(p, pos);
                }
                continue;
            }
            let q = punct_run(p, pos, punct_excluded, f);
            if q >= 0 { pos = q; continue; }
            pos = whitespace_tail(p, pos);
        }
    };
}

fn split_llama3(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) { split_llama3_family(cpts, offsets, out, Letters.L, false); }
fn split_llama3_nc(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) { split_llama3_family(cpts, offsets, out, Letters.L, false, false); }
fn split_k2_horizon(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) { split_llama3_family(cpts, offsets, out, Letters.K2Horizon, false); }
fn split_qwen2(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) { split_llama3_family(cpts, offsets, out, Letters.L, true); }
fn split_qwen35(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) { split_llama3_family(cpts, offsets, out, Letters.Lm, true); }

let NO_MATCH: i64 = -1;

// Kimi-K2, from tokenization_kimi.py:
// [\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
fn split_kimi_k2(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) {
    each_piece(cpts, offsets, out) { p =>
        fn is_han_at(pos: i64) -> bool { p.ini <= pos && pos < p.end && is_han(p.cpts[pos]) }
        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]], Lt is not told apart from Lm and Lo
        fn is_upper(pos: i64) -> bool {
            let f = flags_at(p, pos);
            return ((is(f, LETTER) && !is(f, LOWERCASE)) || is(f, ACCENT_MARK)) && !is_han_at(pos);
        }
        // [\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]
        fn is_lower(pos: i64) -> bool {
            let f = flags_at(p, pos);
            return ((is(f, LETTER) && !is(f, UPPERCASE)) || is(f, ACCENT_MARK)) && !is_han_at(pos);
        }
        // [^\r\n\p{L}\p{N}]
        fn is_prefix(pos: i64) -> bool {
            let c = cpt_at(p, pos);
            let f = flags_at(p, pos);
            return c != OUT_OF_RANGE && c != '\r' && c != '\n' && !is(f, LETTER) && !is(f, NUMBER);
        }
        // upper*lower+ from ini; the upper run gives back chars until a lower char can follow
        fn match_upper_lower(ini: i64) -> i64 {
            var end = ini;
            while is_upper(end) { end += 1; }
            var k = end + 1;
            while k > ini {
                k -= 1;
                if is_lower(k) {
                    end = k;
                    while is_lower(end) { end += 1; }
                    return end;
                }
            }
            return NO_MATCH;
        }
        // upper+lower* from ini
        fn match_upper_plus(ini: i64) -> i64 {
            var end = ini;
            while is_upper(end) { end += 1; }
            if end == ini { return NO_MATCH; }
            while is_lower(end) { end += 1; }
            return end;
        }
        var pos = p.ini;
        while pos < p.end {
            let f = flags_at(p, pos);

            if is_han_at(pos) {                                       // [\p{Han}]+
                while is_han_at(pos) { pos += 1; }
                add_token(p, pos);
                continue;
            }

            // the optional prefix is tried with and without inside each
            // alternative, in the regex's order
            let prefix = is_prefix(pos);
            var end = NO_MATCH;
            if prefix { end = match_upper_lower(pos + 1); }
            if end == NO_MATCH { end = match_upper_lower(pos); }
            if end == NO_MATCH && prefix { end = match_upper_plus(pos + 1); }
            if end == NO_MATCH { end = match_upper_plus(pos); }
            if end != NO_MATCH {
                pos = end;
                pos += contraction_len(p, pos);                       // (?i:'s|'t|'re|'ve|'m|'ll|'d)?
                add_token(p, pos);
                continue;
            }

            if is(f, NUMBER) { pos = digits_by_three(p, pos); continue; }   // \p{N}{1,3}
            let q = punct_run(p, pos, WHITESPACE | LETTER | NUMBER, f, true);
            if q >= 0 { pos = q; continue; }
            pos = whitespace_tail(p, pos);
        }
    };
}

// AFMoE (and tiny_aya) digits: a run of digits splits into a leading group
// of len % 3 digits, then groups of three. Everything else stays together.
fn split_afmoe(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) {
    each_piece(cpts, offsets, out) { p =>
        var pos = p.ini;
        while pos < p.end {
            if is(flags_at(p, pos), NUMBER) { pos = digits_from_right(p, pos); continue; }
            pos += 1;
        }
        if p.prev_end < p.end { add_token(p, p.end); }
    };
}

// \p{N}{1,3}: digit runs in groups of 3 from the left, other text stays one piece.
fn split_digits(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) {
    each_piece(cpts, offsets, out) { p =>
        var pos = p.ini;
        while pos < p.end {
            if !is(flags(p.cpts[pos]), NUMBER) { pos += 1; continue; }
            add_token(p, pos);
            var end = pos;
            while end < p.end && is(flags(p.cpts[end]), NUMBER) { end += 1; }
            while pos < end {
                pos = min(pos + 3, end);
                add_token(p, pos);
            }
        }
        add_token(p, p.end);
    };
}

// \p{N}: each digit is its own piece.
fn split_digit(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) {
    each_piece(cpts, offsets, out) { p =>
        for pos in p.ini..p.end {
            if is(flags(p.cpts[pos]), NUMBER) {
                add_token(p, pos);
                add_token(p, pos + 1);
            }
        }
        add_token(p, p.end);
    };
}

// \p{N}+: whole digit runs.
fn split_digit_run(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) {
    each_piece(cpts, offsets, out) { p =>
        var pos = p.ini;
        while pos < p.end {
            if !is(flags(p.cpts[pos]), NUMBER) { pos += 1; continue; }
            add_token(p, pos);
            while pos < p.end && is(flags(p.cpts[pos]), NUMBER) { pos += 1; }
            add_token(p, pos);
        }
        add_token(p, p.end);
    };
}

// The runs of one class of codepoints (class 0: none), each one a piece.
fn split_runs<F>(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) {
    each_piece(cpts, offsets, out) { p =>
        var pos = p.ini;
        while pos < p.end {
            let cls = F(p.cpts[pos]);
            if cls == 0 { pos += 1; continue; }
            add_token(p, pos);
            while pos < p.end && F(p.cpts[pos]) == cls { pos += 1; }
            add_token(p, pos);
        }
        add_token(p, p.end);
    };
}

// CJK runs: Hiragana, Katakana and CJK unified ideographs.
fn split_cjk(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) {
    split_runs(cpts, offsets, out) { c =>
        if (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x3040 && c <= 0x309F) || (c >= 0x30A0 && c <= 0x30FF) { 1 } else { 0 }
    };
}

// youtu's first pattern: runs of Hangul, fullwidth punctuation, Bopomofo or
// CJK, one alternative per run.
fn split_youtu(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) {
    split_runs(cpts, offsets, out) { c =>
        // the fallback remaps non-ASCII whitespace before matching, so it never hits these classes
        if is(flags(c), WHITESPACE) { 0 }
        else if (c >= 0xAC00 && c <= 0xD7A3) || (c >= 0x3131 && c <= 0x318E) { 1 }
        else if c == 0xFF01 || c == 0x2026 || c == 0x201C || c == 0x201D ||
                c == 0x2018 || c == 0x2019 || c == 0x2014 || c == 0xFF1A ||
                c == 0xFF1B || c == 0xFF0C ||
                (c >= 0x3001 && c <= 0x303F) || (c >= 0xFE30 && c <= 0xFE4F) { 2 }
        else if c >= 0x3105 && c <= 0x312F { 3 }
        else if (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x3040 && c <= 0x309F) || (c >= 0x30A0 && c <= 0x30FF) { 4 }
        else { 0 }
    };
}

// flint's third pattern: case-split words, punctuation runs, whitespace runs.
fn split_flint_words(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) {
    each_piece(cpts, offsets, out) { p =>
        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]: letters except lowercase, plus marks
        fn is_upper_class(pos: i64) -> bool {
            let f = flags_at(p, pos);
            return is(f, ACCENT_MARK) || (is(f, LETTER) && !is(f, LOWERCASE));
        }
        // [\p{Ll}\p{Lm}\p{Lo}\p{M}]: letters except uppercase, plus marks (Lt shares the Lm/Lo byte)
        fn is_lower_class(pos: i64) -> bool {
            let f = flags_at(p, pos);
            return is(f, ACCENT_MARK) || (is(f, LETTER) && !is(f, UPPERCASE));
        }
        fn is_ps(pos: i64) -> bool { is(flags_at(p, pos), PUNCTUATION | SYMBOL) }
        // the optional contraction suffix
        fn contraction(end: i64) -> i64 { end + contraction_len(p, end) }
        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        fn word_alt1(pos: i64) -> i64 {
            var upper_end = pos;
            while is_upper_class(upper_end) { upper_end += 1; }
            var end = pos;
            if is_lower_class(upper_end) {
                end = upper_end;
                while is_lower_class(end) { end += 1; }
            } else {
                // gives back chars until [lower]+ can match, down to the last lower-class char
                var i = upper_end;
                while i > pos {
                    if is_lower_class(i - 1) { end = i; break; }
                    i -= 1;
                }
            }
            return if end == pos { pos } else { contraction(end) };
        }
        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        fn word_alt2(pos: i64) -> i64 {
            var end = pos;
            while is_upper_class(end) { end += 1; }
            if end == pos { return pos; }
            while is_lower_class(end) { end += 1; }
            return contraction(end);
        }
        // [^\r\n\p{L}\p{N}]
        fn lead(pos: i64) -> bool {
            let c = cpt_at(p, pos);
            let f = flags_at(p, pos);
            return !(c == '\r' || c == '\n' || is(f, LETTER) || is(f, NUMBER));
        }
        var pos = p.ini;
        while pos < p.end {
            let c = cpt_at(p, pos);
            // words: the optional leading [^\r\n\p{L}\p{N}] is tried first within each alternative
            var word_end = pos;
            if lead(pos) {
                let e = word_alt1(pos + 1);
                if e > pos + 1 { word_end = e; }
            }
            if word_end == pos { word_end = word_alt1(pos); }
            if word_end == pos && lead(pos) {
                let e = word_alt2(pos + 1);
                if e > pos + 1 { word_end = e; }
            }
            if word_end == pos { word_end = word_alt2(pos); }
            if word_end > pos {
                add_token(p, pos);
                add_token(p, word_end);
                pos = word_end;
                continue;
            }
            //  ?[\p{P}\p{S}]+[\r\n]*
            var ps_ini = pos;
            if c == ' ' && is_ps(pos + 1) { ps_ini = pos + 1; } else if !is_ps(pos) { ps_ini = p.end; }
            if ps_ini < p.end {
                var end = ps_ini;
                while is_ps(end) { end += 1; }
                while cpt_at(p, end) == '\r' || cpt_at(p, end) == '\n' { end += 1; }
                add_token(p, pos);
                add_token(p, end);
                pos = end;
                continue;
            }
            // whitespace runs: \s*[\r\n]+ then \s+(?!\S) then \s+
            var n = 0;
            var last_end_r_or_n = 0;
            while is(flags_at(p, pos + n), WHITESPACE) {
                let c2 = cpt_at(p, pos + n);
                if c2 == '\r' || c2 == '\n' { last_end_r_or_n = pos + n + 1; }
                n += 1;
            }
            if last_end_r_or_n > 0 {
                add_token(p, pos);
                add_token(p, last_end_r_or_n);
                pos = last_end_r_or_n;
                continue;
            }
            if n > 1 && cpt_at(p, pos + n) != OUT_OF_RANGE {
                add_token(p, pos);
                add_token(p, pos + n - 1);
                pos += n - 1;
                continue;
            }
            if n > 0 {
                add_token(p, pos);
                add_token(p, pos + n);
                pos += n;
                continue;
            }
            pos += 1;   // no alternative matches: the char stays in a gap piece
        }
        add_token(p, p.end);
    };
}

// [^\n]+|[\n]+
fn split_newlines(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) {
    var start = 0;
    for offset in offsets {
        let end = start + offset;
        var pos = start;
        while pos < end {
            let is_newline = cpts[pos] == '\n';
            let run_start = pos;
            while pos < end && (cpts[pos] == '\n') == is_newline { pos += 1; }
            out.push(pos - run_start);
        }
        start = end;
    }
}

// Raon-1 mini:  ?[CJK]+| ?(?:(?:(?![CJK])\p{L})\p{M}*)+(?: (?:(?:(?![CJK])\p{L})\p{M}*)+)*
// |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
// where CJK is [一-龥぀-ゟ゠-ヿ]: letter runs keep
// their marks and can span one space, digits are grouped by 3 from the right.
fn split_raon(cpts: const u32[:], offsets: const i64[:], out: i64[>..]&) {
    each_piece(cpts, offsets, out) { p =>
        fn is_cjk(pos: i64) -> bool {
            let c = cpt_at(p, pos);
            return (0x4E00 <= c && c <= 0x9FA5) || (0x3040 <= c && c <= 0x30FF);
        }
        fn is_letter(pos: i64) -> bool { is(flags_at(p, pos), LETTER) && !is_cjk(pos) }   // (?![CJK])\p{L}
        fn is_punct(pos: i64) -> bool {                                                     // [^\s\p{L}\p{N}]
            guard p.ini <= pos && pos < p.end else { return false; }
            return !is(flags_at(p, pos), WHITESPACE | LETTER | NUMBER);
        }
        var pos = p.ini;
        while pos < p.end {
            let c = cpt_at(p, pos);
            let f = flags_at(p, pos);
            // the CJK, letter and punctuation alternatives take one optional leading space
            var pos2 = pos + (if c == ' ' { 1 } else { 0 });
            if is_cjk(pos2) {                                         //  ?[CJK]+
                pos2 += 1;
                while is_cjk(pos2) { pos2 += 1; }
                pos += add_token(p, pos2);
                continue;
            }
            if is_letter(pos2) {                                      // letter runs
                while true {
                    pos2 += 1;
                    while is(flags_at(p, pos2), ACCENT_MARK) { pos2 += 1; }
                    if is_letter(pos2) { continue; }
                    // a single space joins two letter runs
                    if cpt_at(p, pos2) == ' ' && is_letter(pos2 + 1) { pos2 += 1; continue; }
                    break;
                }
                pos += add_token(p, pos2);
                continue;
            }
            if is(f, NUMBER) { pos = digits_from_right(p, pos); continue; }
            if is_punct(pos2) {                                       //  ?[^\s\p{L}\p{N}]+[\r\n/]*
                pos2 += 1;
                while is_punct(pos2) { pos2 += 1; }
                var c2 = cpt_at(p, pos2);
                while c2 == '\r' || c2 == '\n' || c2 == '/' { pos2 += 1; c2 = cpt_at(p, pos2); }
                pos += add_token(p, pos2);
                continue;
            }
            pos = whitespace_tail(p, pos);
        }
    };
}
