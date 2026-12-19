// llama.cpp's test-unicode (tests/test-unicode.cpp): NFC, UTF-8 decoding,
// the pre-tokenizer regex engine on a few patterns, each hand-written
// splitter against the engine on random texts, and every pre-tokenizer's
// splits against Hugging Face's on the texts of tests/data/pre-tokenizer
// (llama.cpp's tests/pre-tokenizer, copied by scripts/sync-upstream.sh).
//   unicode                    the tests
//   unicode --dump texts.txt   every type's split of every text, as
//                              scripts/dump_pre_splits.cpp writes llama.cpp's
import std;
import os;
import ggml from "../ggml";
import ggml_cpu from "../ggml/cpu";
import ggml_shim from "../llama/ggml_shim";
import ggml.gguf;
import llama from "../llama";
import platform from "../llama/platform";
import llama.unicode;
import llama.vocab_regex;
import llama.vocab;

var success = true;
var n_compared = 0;     // texts compared with the reference
var n_fast = 0;         // texts split by a fast path and by the engine

fn fail(what: const u8[:]) {
    write_stderr(str(what, "\n"));
    success = false;
}

// "\\", "\uXXXX" and "\UXXXXXXXX" escapes, as written by llama.cpp's scripts/gen-pre-tokenizer-tests.py
fn unescape(s: const u8[:]) -> u8[>..] {
    var out: u8[>..] = [];
    var i = 0;
    while i < s.len {
        if s[i] == '\\' && i + 1 < s.len {
            let c = s[i + 1];
            if c == '\\' { out.push('\\'); i += 2; continue; }
            let n: i64 = if c == 'u' { 4 } else if c == 'U' { 8 } else { 0 };
            if n > 0 && i + 1 + n < s.len {
                let v, ok = parse_int(s[i + 2..i + 2 + n], 16);
                assert(ok);
                unicode::cpt_to_utf8(out, v as! u32);
                i += 2 + n;
                continue;
            }
        }
        out.push(s[i]);
        i += 1;
    }
    return out;
}

// "0 2-5 9": each number of the ranges
fn parse_ranges(s: const u8[:], out: i64[>..]&) {
    each_word(s) {
        let dash = find(it, "-");
        let lo, ok1 = parse_int(if dash >= 0 { it[..dash] } else { it });
        let hi, ok2 = parse_int(if dash >= 0 { it[dash + 1..] } else { it });
        assert(ok1 && ok2);
        for v in lo..hi + 1 { out.push(v); }
    };
}

fn lines_of(text: const u8[:]) -> const u8[:][>..] {
    var lines = split(text, '\n');
    if lines.len > 0 && lines[lines.len - 1].len == 0 { lines.pop(); }
    return lines;
}

// The pieces of text, as strings.
fn split_text(text: const u8[:], regexes: const vocab_regex::Regex[:], byte_encode: bool, pieces: u8[>..]&, ends: i64[>..]&) {
    pieces.clear();
    ends.clear();
    vocab_regex::regex_split(text, regexes, byte_encode, pieces, ends);
}

fn check(name: const u8[:], text: const u8[:], regexes: const vocab_regex::Regex[:], byte_encode: bool, want: const u8[:][:]) {
    var pieces: u8[>..] = [];
    var ends: i64[>..] = [];
    split_text(text, regexes, byte_encode, pieces, ends);
    var ok = ends.len == want.len;
    var start = 0;
    for e, i in ends {
        if ok && pieces[start..e] != want[i] { ok = false; }
        start = e;
    }
    if !ok {
        var got: u8[>..] = [];
        start = 0;
        for e in ends {
            got.append(" [");
            for b in pieces[start..e] { format(got, hex2(b)); }
            got.append("]");
            start = e;
        }
        fail(str(name, ": unexpected split:", got));
    }
}

fn hex2(b: u8) -> u8[..2] {
    let digits = "0123456789abcdef";
    var s: u8[..2] = [];
    s.push(digits[b >> 4]);
    s.push(digits[b & 15]);
    return s;
}

fn check_nfc(a: const u32[:], want: const u32[:]) -> bool {
    return unicode::normalize_nfc(a) == want && unicode::normalize_nfc(want) == want;
}

fn check_utf8(bytes: const u8[:], want: const u32[:]) {
    var text: u8[>..] = ['a'];
    text.append(bytes);
    text.push('b');
    var expected: u32[>..] = ['a'];
    expected.append(want);
    expected.push('b');
    if unicode::cpts_from_utf8(text) != expected {
        var hex: u8[>..] = [];
        for b in bytes { format(hex, " ", hex2(b)); }
        fail(str("unexpected UTF-8 decoding for bytes:", hex));
    }
}

// a read-only view, to sit beside string literals in an array
fn ro(s: const u8[:]) -> const u8[:] { s }

fn repeat(s: const u8[:], n: i64) -> u8[>..] {
    var out: u8[>..] = [];
    for i in n { out.append(s); }
    return out;
}

fn regexes_of(t: vocab::Pre, regexes: vocab_regex::Regex[>..]&) {
    regexes.clear();
    vocab::get_bpe_pre(t, regexes);
}

// The pre-tokenizer splits against the Hugging Face reference in dir; the
// texts listed in known-mismatches.txt are not checked.
fn test_pre_tokenizers(dir: const u8[:]) {
    var buf: u8[>..] = [];
    if !read_file(str(dir, "/texts.txt"), buf) { abort(str("cannot read ", dir, "/texts.txt")); }
    var texts: u8[>..] = [];
    var text_ends: i64[>..] = [];
    for line in lines_of(buf) {
        texts.append(unescape(line));
        text_ends.push(texts.len);
    }

    // per pre-type, the texts not checked
    var known_type: i64[>..] = [];
    var known_text: i64[>..] = [];
    var kbuf: u8[>..] = [];
    if !read_file(str(dir, "/known-mismatches.txt"), kbuf) { abort("cannot read known-mismatches.txt"); }
    for line in lines_of(kbuf) {
        if line.len == 0 || line[0] == '#' { continue; }
        let colon = find(line, ":");
        let space = find(line, " ");
        let t, ok = parse_int(line[..space]);
        assert(ok);
        var ids: i64[>..] = [];
        parse_ranges(line[colon + 1..], ids);
        for id in ids { known_type.push(t); known_text.push(id); }
    }
    fn is_known(t: i64, i: i64) -> bool {
        for kt, k in known_type { if kt == t && known_text[k] == i { return true; } }
        return false;
    }

    var names: u8[>..] = [];
    if !list_dir(dir, names) { abort(str("cannot list ", dir)); }
    var regexes: vocab_regex::Regex[>..] = [];
    var pieces: u8[>..] = [];
    var ends: i64[>..] = [];
    var actual: u8[>..] = [];
    for name in split(names, '\n') {
        if name.len == 0 || name == "texts.txt" || name == "known-mismatches.txt" || !ends_with(name, ".txt") { continue; }
        var fbuf: u8[>..] = [];
        if !read_file(str(dir, "/", name), fbuf) { abort(str("cannot read ", name)); }
        let lines = lines_of(fbuf);
        // line 0: "# <repo>", line 1: "# pre-types: <ids>", then one line per text
        let types_line = lines[1][find(lines[1], ":") + 1..];
        each_word(types_line) {
            let pre_id, ok = parse_int(it);
            assert(ok);
            regexes_of(vocab::PRE_ALL[pre_id], regexes);
            var n_failed = 0;
            var start = 0;
            for i in text_ends.len {
                let text = texts[start..text_ends[i]];
                start = text_ends[i];
                if i + 2 >= lines.len { break; }
                if is_known(pre_id, i) { continue; }
                split_text(text, regexes, false, pieces, ends);
                actual.clear();
                var p = 0;
                for e in ends {
                    if actual.len > 0 { actual.push(' '); }
                    format(actual, unicode::cpts_from_utf8(pieces[p..e]).len);
                    p = e;
                }
                n_compared += 1;
                if actual == lines[i + 2] { continue; }
                n_failed += 1;
                if n_failed <= 5 {
                    write_stderr(str("pre-type ", pre_id, ", text ", i, " '", text, "': expected [", lines[i + 2], "], got [", actual, "]\n"));
                }
            }
            if n_failed > 0 {
                fail(str("pre-type ", pre_id, " (", name, "): ", n_failed, " texts do not match the reference"));
            }
        };
    }
}

// A line per type and text: "<type> <text>:" and each piece's length in codepoints.
fn dump(path: const u8[:]) {
    var buf: u8[>..] = [];
    if !read_file(path, buf) { abort(str("cannot read ", path)); }
    var texts: u8[>..] = [];
    var text_ends: i64[>..] = [];
    for line in lines_of(buf) {
        texts.append(unescape(line));
        text_ends.push(texts.len);
    }
    var regexes: vocab_regex::Regex[>..] = [];
    var pieces: u8[>..] = [];
    var ends: i64[>..] = [];
    var out: u8[>..] = [];
    for t, type_id in vocab::PRE_ALL {
        regexes_of(t, regexes);
        var start = 0;
        for e, i in text_ends {
            split_text(texts[start..e], regexes, false, pieces, ends);
            start = e;
            format(out, type_id, " ", i, ":");
            var p = 0;
            for pe in ends {
                format(out, " ", unicode::cpts_from_utf8(pieces[p..pe]).len);
                p = pe;
            }
            out.push('\n');
        }
        write_stdout(out);
        out.clear();
    }
}

fn main() {
    let args = args();
    if args.len > 2 && args[1] == "--dump" { dump(args[2]); return; }

    // NFC
    var nfc_ok = check_nfc([], []);
    nfc_ok = nfc_ok && check_nfc([0x65, 0x301], [0xE9]);
    nfc_ok = nfc_ok && check_nfc([0xE9], [0xE9]);
    nfc_ok = nfc_ok && check_nfc([0x212B], [0xC5]);
    nfc_ok = nfc_ok && check_nfc([0x61, 0x315, 0x300], [0xE0, 0x315]);
    nfc_ok = nfc_ok && check_nfc([0x61, 0x305, 0x301], [0x61, 0x305, 0x301]);
    nfc_ok = nfc_ok && check_nfc([0x301, 0x327], [0x327, 0x301]);
    nfc_ok = nfc_ok && check_nfc([0x1100, 0x1161, 0x11A8], [0xAC01]);
    nfc_ok = nfc_ok && check_nfc([0xAC01], [0xAC01]);
    nfc_ok = nfc_ok && check_nfc([0xFB01, 0xFF21], [0xFB01, 0xFF21]);
    nfc_ok = nfc_ok && check_nfc([0x958], [0x915, 0x93C]);
    nfc_ok = nfc_ok && check_nfc([0x1D15E], [0x1D157, 0x1D165]);
    if !nfc_ok { fail("unexpected NFC normalization"); }

    // UTF-8; invalid input gives one U+FFFD per byte
    check_utf8("\x7f", [0x7f]);
    check_utf8("\xc2\x80", [0x80]);
    check_utf8("\xdf\xbf", [0x7ff]);
    check_utf8("\xe0\xa0\x80", [0x800]);
    check_utf8("\xef\xbf\xbf", [0xffff]);
    check_utf8("\xf0\x90\x80\x80", [0x10000]);
    check_utf8("\xf4\x8f\xbf\xbf", [0x10ffff]);
    check_utf8("\xc0\xa0", [0xfffd, 0xfffd]);
    check_utf8("\xc1\xbf", [0xfffd, 0xfffd]);
    check_utf8("\xe0\x80\xa0", [0xfffd, 0xfffd, 0xfffd]);
    check_utf8("\xe0\x9f\xbf", [0xfffd, 0xfffd, 0xfffd]);
    check_utf8("\xf0\x80\x80\xa0", [0xfffd, 0xfffd, 0xfffd, 0xfffd]);
    check_utf8("\xf0\x8f\xbf\xbf", [0xfffd, 0xfffd, 0xfffd, 0xfffd]);
    check_utf8("\xf4\x90\x80\x80", [0xfffd, 0xfffd, 0xfffd, 0xfffd]);
    check_utf8("\xf5\x80\x80\x80", [0xfffd, 0xfffd, 0xfffd, 0xfffd]);
    check_utf8("\xf7\xbf\xbf\xbf", [0xfffd, 0xfffd, 0xfffd, 0xfffd]);
    check_utf8("\xe2\x80", [0xfffd, 0xfffd]);

    // [~][A-Za-z]+| ?[\p{S}]+|\s+
    let alpha = vocab_regex::set_or(vocab_regex::range_str("A", "Z"), vocab_regex::range_str("a", "z"));
    let symbols = vocab_regex::alt(vocab_regex::alt(
        vocab_regex::cat(vocab_regex::of_cpt('~'), vocab_regex::plus(vocab_regex::of_set(alpha))),
        vocab_regex::cat(vocab_regex::opt(vocab_regex::of_cpt(' ')), vocab_regex::plus(vocab_regex::of_set(vocab_regex::S())))),
        vocab_regex::plus(vocab_regex::of_set(vocab_regex::space())));
    check("symbols", " ~foo", [vocab_regex::regex(symbols)], false, [" ~", "foo"]);

    // \p{Lu} and \p{Ll} must split on case, expected output from HF tokenizers
    {
        let upper = vocab_regex::of_set(vocab_regex::any_of([vocab_regex::Lu(), vocab_regex::Lt(), vocab_regex::Lm(), vocab_regex::Lo(), vocab_regex::M()]));
        let lower = vocab_regex::of_set(vocab_regex::any_of([vocab_regex::Ll(), vocab_regex::Lm(), vocab_regex::Lo(), vocab_regex::M()]));
        let prefix = vocab_regex::opt(vocab_regex::of_set(vocab_regex::none_of([vocab_regex::cpt_set('\r'), vocab_regex::cpt_set('\n'), vocab_regex::L(), vocab_regex::N()])));
        let e = vocab_regex::alt(vocab_regex::alt(
            vocab_regex::cat(vocab_regex::cat(prefix, vocab_regex::star(upper)), vocab_regex::plus(lower)),
            vocab_regex::cat(vocab_regex::cat(prefix, vocab_regex::plus(upper)), vocab_regex::star(lower))),
            vocab_regex::plus(vocab_regex::of_set(vocab_regex::space())));
        check("case", "getUserByID HTTPServer \xc3\x80bcD\xc3\x89f stra\xc3\x9fe\xc3\x96l", [vocab_regex::regex(e)], false,
              ["get", "User", "By", "ID", " HTTPServer", " \xc3\x80bc", "D\xc3\x89f", " stra\xc3\x9fe", "\xc3\x96l"]);
    }

    // GPT-2 byte-level encoding
    check("byte encode", "\xc4\x80\xc4\xb1\xe0\xa4\x95\xf0\x9f\x98\x80",
          [vocab_regex::regex(vocab_regex::plus(vocab_regex::of_set(vocab_regex::L()))),
           vocab_regex::regex(vocab_regex::plus(vocab_regex::of_set(vocab_regex::N()))),
           vocab_regex::regex(vocab_regex::plus(vocab_regex::of_set(vocab_regex::space())))], true,
          ["\xc3\x84\xc4\xa2\xc3\x84\xc2\xb1\xc3\xa0\xc2\xa4\xc4\xb7", "\xc3\xb0\xc5\x81\xc4\xba\xc4\xa2"]);

    // (?i:...) uses Unicode simple case folding: long s (U+017F) matches s, Kelvin sign (U+212A) matches k,
    // not the Turkic i (U+0130, U+0131); expected output from HF tokenizers
    {
        let e = vocab_regex::alt(vocab_regex::alt(vocab_regex::alt(vocab_regex::alt(
            vocab_regex::icase(vocab_regex::lit("'s")),
            vocab_regex::icase(vocab_regex::plus(vocab_regex::of_cpt('k')))),
            vocab_regex::icase(vocab_regex::plus(vocab_regex::of_cpt('i')))),
            vocab_regex::plus(vocab_regex::of_set(vocab_regex::L()))),
            vocab_regex::plus(vocab_regex::of_set(vocab_regex::space())));
        check("icase", "it'S it'\xc5\xbf kK\xe2\x84\xaa i\xc4\xb0\xc4\xb1", [vocab_regex::regex(e)], false,
              ["i", "t", "'S", " ", "i", "t", "'\xc5\xbf", " ", "kK\xe2\x84\xaa", " ", "i", "\xc4\xb0\xc4\xb1"]);
    }

    // lookahead and empty matches: digits grouped by 3 from the right
    {
        let digit = vocab_regex::of_set(vocab_regex::digit());
        let e = vocab_regex::ahead(vocab_regex::cat(vocab_regex::plus(vocab_regex::rep(digit, 3, 3)), vocab_regex::not_ahead(digit)));
        check("lookahead", "1234567 12", [vocab_regex::regex(e)], false, ["1", "234", "567 12"]);
    }

    // text made of many scripts, to compare the hand-written splitters with the regex engine
    let pool = [
        "a", "b", "z", "A", "B", "Z", "0", "1", "9", " ", " ", " ", "\t", "\n", "\r\n", "\n\n", "  ", ".", ",", "!", "?", "'", "\"", "-", "_", "/", "(", ")", "$", "+", "<", "|", "~",
        "'s", "'T", "'re", "'LL", "'ve", "'D", "'m", "\xc3\x80", "\xc3\xa9", "\xc3\x9f", "\xc5\xbf", "\xe2\x84\xaa", "'\xc5\xbf", "\xc4\xb1", "\xca\xb0", "\xf0\x9d\x90\x80",
        "\xce\x91", "\xce\xb1", "\xd0\x96", "\xd0\xb6", "\xe4\xb8\xad", "\xe6\x96\x87", "\xe3\x81\xb2", "\xe3\x82\xab", "\xed\x95\x9c", "\xe3\x84\xb1",
        "\xef\xbc\x81", "\xe3\x80\x82", "\xe2\x80\xa6", "\xd8\xb9", "\xe0\xa4\xb9", "\xe0\xa4\xbf", "\xe0\xb8\x97", "\xe0\xb8\xb1", "\xcc\x81",
        "\xe2\x80\x8c", "\xe2\x80\x8d", "\xc2\xa0", "\xe3\x80\x80", "\xc2\x85", "\xf0\x9f\x98\x80", "\xef\xbc\x91", "\xd9\xa3", "\xc2\xb2",
    ];
    var text_cpts: u32[>..] = [];
    var text_ends: i64[>..] = [];
    {
        var seed: u32 = 42;
        fn rnd() -> u32 { seed = seed * 1664525 + 1013904223; return seed >> 8; }
        for i in 300 {
            var t: u8[>..] = [];
            let len = 1 + rnd() % 60;
            for j in len {
                let k = rnd() % (pool.len as! u32);
                t.append(pool[k]);
            }
            text_cpts.append(unicode::cpts_from_utf8(t));
            text_ends.push(text_cpts.len);
        }
    }

    var regexes: vocab_regex::Regex[>..] = [];
    for t, type_id in vocab::PRE_ALL {
        regexes_of(t, regexes);
        // the afmoe splitter keeps the text before the digits in the same piece, it is not the same as its regex
        if t == vocab::Pre.Afmoe || t == vocab::Pre.TinyAya { continue; }
        for r, ri in regexes {
            if r.fast == vocab_regex::Fast.None { continue; }
            var start = 0;
            for e in text_ends {
                let cpts = text_cpts[start..e];
                start = e;
                let offsets = [cpts.len];
                var fast: i64[>..] = [];
                var slow: i64[>..] = [];
                vocab_regex::split(r, cpts, offsets, fast);
                vocab_regex::split_slow(r.prog, cpts, offsets, slow);
                n_fast += 1;
                if fast != slow {
                    fail(str("pre-tokenizer type ", type_id, ", regex ", ri, ": fast path is not the same as the regex"));
                    break;
                }
            }
        }
    }

    // long runs must not overflow the stack
    {
        regexes_of(vocab::Pre.Gpt4o, regexes);
        let long_run = repeat("x", 200000);
        check("long run", long_run, regexes, false, [ro(long_run)]);
    }

    // the engine skips the part of the run that it already scanned for a newline
    {
        regexes_of(vocab::Pre.Jais2, regexes);
        let s512 = repeat(" ", 512);
        let s256 = repeat(" ", 256);
        let s128 = repeat(" ", 128);
        let s64 = repeat(" ", 64);
        let s16 = repeat(" ", 16);
        let s8 = repeat(" ", 8);
        check("jais2 spaces", repeat(" ", 2000), regexes, false,
              [ro(s512), ro(s512), ro(s512), ro(s256), ro(s128), ro(s64), ro(s16)]);
        var t: u8[>..] = repeat(" ", 2000);
        t.push('\n');
        t.append(repeat(" ", 600));
        var first: u8[>..] = repeat(" ", 2000);
        first.push('\n');
        check("jais2 spaces and newline", t, regexes, false, [ro(first), ro(s512), ro(s64), ro(s16), ro(s8)]);
    }

    // flint, with long runs
    {
        regexes_of(vocab::Pre.Flint, regexes);
        let newlines = repeat("\n", 1000000);
        var t: u8[>..] = ['a', 'b', 'c'];
        t.append(newlines);
        t.append("def");
        check("flint", t, regexes, false, ["abc", ro(newlines), "def"]);
        check("flint", "a  b", regexes, false, ["a", " ", " b"]);
        check("flint", "ABCdef's tail", regexes, false, ["ABCdef's", " tail"]);
        check("flint", "1234567", regexes, false, ["123", "456", "7"]);
        check("flint", "\xe4\xbd\xa0\xe5\xa5\xbdworld", regexes, false, ["\xe4\xbd\xa0\xe5\xa5\xbd", "world"]);
        check("flint", "it'\xc5\xbf", regexes, false, ["it'\xc5\xbf"]);
        check("flint", "123don't", regexes, false, ["123", "don't"]);
        check("flint", "123don'", regexes, false, ["123", "don", "'"]);
        check("flint", "hi .\n", regexes, false, ["hi", " .\n"]);
        check("flint", "a\x01 b", regexes, false, ["a", "\x01", " b"]);
        check("flint", "a  ", regexes, false, ["a", "  "]);
        check("flint", "a1b22c333", regexes, false, ["a", "1", "b", "22", "c", "333"]);
        check("flint", "getUserByID", regexes, false, ["get", "User", "By", "ID"]);
        check("flint", "AbC", regexes, false, ["Ab", "C"]);
        check("flint", "aBc", regexes, false, ["a", "Bc"]);
        check("flint", "ABC", regexes, false, ["ABC"]);
        check("flint", "\xcc\x81B", regexes, false, ["\xcc\x81", "B"]);
        check("flint", "getUserByID HTTPServer \xc3\x80bcD\xc3\x89f", regexes, false,
              ["get", "User", "By", "ID", " HTTPServer", " \xc3\x80bc", "D\xc3\x89f"]);
    }

    // \p{N}: each digit is its own piece
    let digit_exprs = [vocab_regex::regex(vocab_regex::of_set(vocab_regex::N()), vocab_regex::Fast.Digit)];
    check("digit", "a1b22", digit_exprs, false, ["a", "1", "b", "2", "2"]);
    check("digit", "a\xd9\xa1\xd9\xa2\xd9\xa3b", digit_exprs, false, ["a", "\xd9\xa1", "\xd9\xa2", "\xd9\xa3", "b"]);

    // \p{N}+: whole digit runs
    let digit_run_exprs = [vocab_regex::regex(vocab_regex::plus(vocab_regex::of_set(vocab_regex::N())), vocab_regex::Fast.DigitRun)];
    check("digit_run", "a1b22", digit_run_exprs, false, ["a", "1", "b", "22"]);
    check("digit_run", "a\xd9\xa1\xd9\xa2\xd9\xa3b", digit_run_exprs, false, ["a", "\xd9\xa1\xd9\xa2\xd9\xa3", "b"]);

    // youtu's first pattern: one run per class of characters
    regexes_of(vocab::Pre.Youtu, regexes);
    check("youtu", "\xea\xb0\x80\xeb\x82\x98\xef\xbc\x81", regexes, false, ["\xea\xb0\x80\xeb\x82\x98", "\xef\xbc\x81"]);
    check("youtu", "a\xea\xb0\x80\xeb\x82\x98", regexes, false, ["a", "\xea\xb0\x80\xeb\x82\x98"]);
    check("youtu", "\xea\xb0\x80\xef\xbc\x81\xeb\x82\x98", regexes, false, ["\xea\xb0\x80", "\xef\xbc\x81", "\xeb\x82\x98"]);
    check("youtu", "\xe3\x80\x81\xe3\x80\x80\xe3\x80\x81", regexes, false, ["\xe3\x80\x81", "\xe3\x80\x80", "\xe3\x80\x81"]);

    // minicpm5 end to end
    regexes_of(vocab::Pre.Minicpm5, regexes);
    check("minicpm5", "1234567", regexes, false, ["123", "456", "7"]);
    check("minicpm5", "a1b22", regexes, false, ["a", "1", "b", "22"]);
    check("minicpm5", "don't123", regexes, false, ["don", "'t", "123"]);

    test_pre_tokenizers("tests/data/pre-tokenizer");

    print(n_fast, " fast-path splits and ", n_compared, " reference splits compared");
    print(if success { "unicode ok" } else { "unicode FAILED" });
    if !success { exit(1); }
}
