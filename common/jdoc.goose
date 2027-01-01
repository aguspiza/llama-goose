// JSON documents for the server and its clients: text parsed (with the
// standard library's json) into a table of values that keeps the members
// in order, read by index, and JSON written as nlohmann's dump() writes
// it, with invalid UTF-8 replaced (error_handler_t::replace). The values
// of all the documents parsed since the last reset() stay valid.
// port-of: vendor/nlohmann/json.hpp (dump, the serializer's UTF-8 handling, the parser's errors)
import std;
import json;
import .number;

namespace jdoc;

enum Kind { Null, Bool, Int, Float, String, Array, Object }

// A value: its kind, its number, its string (text[s..s + sn]), its key in
// its object (text[k..k + kn]), and its elements or members (kids[at..at + n]).
struct V { kind: Kind, i: i64 = 0, f: f64 = 0.0, s: i64 = 0, sn: i64 = 0, k: i64 = 0, kn: i64 = 0, at: i64 = 0, n: i64 = 0 }

var vals: V[>..] = [];
var kids: i64[>..] = [];
var text: u8[>..] = [];
var stack: i64[>..<] = [];
var err: u8[>..] = [];

fn reset() {
    vals.clear();
    kids.clear();
    text.clear();
}

fn keep(b: const u8[:]) -> i64 {
    let at = text.len;
    text.append(b);
    return at;
}

recursive fn convert(n: json::Node&) -> i64 {
    var v = V { kind: Kind.Null, k: keep(n.key), kn: n.key.len, .. };
    var container = false;
    match n.val {
        Null => {},
        Bool b => { v.kind = Kind.Bool; v.i = if b.v { 1 } else { 0 }; },
        Int x => { v.kind = Kind.Int; v.i = x.v; v.f = x.v; },
        Num x => { v.kind = Kind.Float; v.f = x.v; v.i = to_i64(x.v); },
        Str x => { v.kind = Kind.String; v.s = keep(x.s); v.sn = x.s.len; },
        Arr => { v.kind = Kind.Array; container = true; },
        Obj => { v.kind = Kind.Object; container = true; },
    }
    if container {
        let mark = stack.len;
        var c = n.first;
        while c {
            let k = convert(c);
            stack.push(k);
            c .= c.next;
        }
        v.at = kids.len;
        for k in mark..stack.len { kids.push(stack[k]); }
        v.n = stack.len - mark;
        stack.resize(mark);
    }
    vals.push(v);
    return vals.len - 1;
}

// The text as a document: its root, or -1 and the message in err.
fn parse(src: const u8[:]) -> i64 {
    stack.clear();
    var copy: u8[>..] = [];
    var doc: json::Node[>..] = [];
    var decoded: u8[>..] = [];
    copy.append(src);
    let root, e = json::parse(copy, doc, decoded);
    guard root else {
        err.clear();
        err.append(e);
        return -1;
    }
    return convert(root);
}

// static_cast<int64_t>(v) as x86 does it.
fn to_i64(v: f64) -> i64 {
    if !(v < 9223372036854775808.0 && v >= -9223372036854775808.0) { return -9223372036854775807 - 1; }
    return v as! i64;
}

//
// reading; -1 stands for a value that is not there
//

fn kind(v: i64) -> Kind { if v < 0 { Kind.Null } else { vals[v].kind } }     // one not there: null
fn is_null(v: i64) -> bool { v < 0 || vals[v].kind == Kind.Null }
fn is_str(v: i64) -> bool { kind(v) == Kind.String }
fn is_bool(v: i64) -> bool { kind(v) == Kind.Bool }
fn is_num(v: i64) -> bool { kind(v) == Kind.Int || kind(v) == Kind.Float }
fn is_int(v: i64) -> bool { kind(v) == Kind.Int }
fn is_arr(v: i64) -> bool { kind(v) == Kind.Array }
fn is_obj(v: i64) -> bool { kind(v) == Kind.Object }
// nlohmann's type_name(), as its errors write it
fn type_name(v: i64) -> const u8[:] {
    return match kind(v) { Null => "null", Bool => "boolean", Int, Float => "number", String => "string", Array => "array", Object => "object" };
}

// Elements or members.
fn len(v: i64) -> i64 { if is_arr(v) || is_obj(v) { vals[v].n } else { 0 } }
fn at(v: i64, k: i64) -> i64 { kids[vals[v].at + k] }
fn key(v: i64, k: i64) -> const u8[:] {
    let c = vals[kids[vals[v].at + k]];
    return text[c.k..c.k + c.kn];
}

// The member named name (the last, as nlohmann keeps it), or -1.
fn get(v: i64, name: const u8[:]) -> i64 {
    guard is_obj(v) else { return -1; }
    var found = -1;
    for k in vals[v].n {
        let c = vals[kids[vals[v].at + k]];
        if text[c.k..c.k + c.kn] == name { found = kids[vals[v].at + k]; }
    }
    return found;
}

// Whether the member is there and not null.
fn has(v: i64, name: const u8[:]) -> bool { !is_null(get(v, name)) }
fn contains(v: i64, name: const u8[:]) -> bool { get(v, name) >= 0 }

fn str_of(v: i64) -> const u8[:] {
    guard is_str(v) else { return ""; }
    return text[vals[v].s..vals[v].s + vals[v].sn];
}
fn num_of(v: i64) -> f64 { if is_num(v) { vals[v].f } else { 0.0 } }
fn int_of(v: i64) -> i64 { if is_num(v) { vals[v].i } else { 0 } }
fn bool_of(v: i64) -> bool { is_bool(v) && vals[v].i != 0 }

// json_value(obj, name, def) for each type: the default when the member is
// missing or null.
fn get_str(v: i64, name: const u8[:], def: const u8[:]) -> const u8[:] {
    let c = get(v, name);
    return if is_str(c) { str_of(c) } else { def };
}
fn get_int(v: i64, name: const u8[:], def: i64) -> i64 {
    let c = get(v, name);
    return if is_num(c) { int_of(c) } else { def };
}
fn get_num(v: i64, name: const u8[:], def: f64) -> f64 {
    let c = get(v, name);
    return if is_num(c) { num_of(c) } else { def };
}
fn get_bool(v: i64, name: const u8[:], def: bool) -> bool {
    let c = get(v, name);
    return if is_bool(c) { bool_of(c) } else { def };
}

// The value v made another, its key kept: a request edited before it is read
// (the server's parse_tts_body and convert_speech_to_tts).
fn set_int(v: i64, x: i64) { vals[v] = V { kind: Kind.Int, i: x, f: x, k: vals[v].k, kn: vals[v].kn, .. }; }
fn set_num(v: i64, x: f64) { vals[v] = V { kind: Kind.Float, i: to_i64(x), f: x, k: vals[v].k, kn: vals[v].kn, .. }; }
fn set_bool(v: i64, b: bool) { vals[v] = V { kind: Kind.Bool, i: if b { 1 } else { 0 }, k: vals[v].k, kn: vals[v].kn, .. }; }
fn set_str(v: i64, s: const u8[:]) {
    let at = keep(s);
    vals[v] = V { kind: Kind.String, s: at, sn: s.len, k: vals[v].k, kn: vals[v].kn, .. };
}

//
// writing
//

// s as nlohmann writes a string: quoted, the control characters escaped,
// each invalid UTF-8 sequence replaced by U+FFFD.
fn put_str(out: u8[>..]&, s: const u8[:]) {
    out.push('"');
    var i = 0;
    while i < s.len {
        let c = s[i];
        if c < 0x80 {
            if c == '"' { out.append("\\\""); }
            else if c == '\\' { out.append("\\\\"); }
            else if c == 8 { out.append("\\b"); }
            else if c == 12 { out.append("\\f"); }
            else if c == '\n' { out.append("\\n"); }
            else if c == '\r' { out.append("\\r"); }
            else if c == '\t' { out.append("\\t"); }
            else if c < 0x20 {
                out.append("\\u00");
                out.push("0123456789abcdef"[c >> 4]);
                out.push("0123456789abcdef"[c & 15]);
            } else { out.push(c); }
            i++;
            continue;
        }
        let n = utf8_len(s, i);
        if n > 0 {
            out.append(s[i..i + n]);
            i += n;
        } else {
            out.append("\xEF\xBF\xBD");
            // the byte that ended a sequence too soon starts the next one
            i += max(1, -n);
        }
    }
    out.push('"');
}

// The length of the valid UTF-8 sequence at s[i] (not ASCII): n > 0, or
// -(the bytes the bad one takes up before the byte that breaks it); 0 for
// a byte that cannot start one. As nlohmann's decoder accepts them.
fn utf8_len(s: const u8[:], i: i64) -> i64 {
    let c = s[i];
    var n = 0;
    var lo: u8 = 0x80;
    var hi: u8 = 0xBF;
    if c >= 0xC2 && c <= 0xDF { n = 2; }
    else if c == 0xE0 { n = 3; lo = 0xA0; }
    else if c == 0xED { n = 3; hi = 0x9F; }
    else if c >= 0xE1 && c <= 0xEF { n = 3; }
    else if c == 0xF0 { n = 4; lo = 0x90; }
    else if c == 0xF4 { n = 4; hi = 0x8F; }
    else if c >= 0xF1 && c <= 0xF3 { n = 4; }
    else { return 0; }
    for k in 1..n {
        guard i + k < s.len else { return -k; }
        let b = s[i + k];
        let ok = if k == 1 { b >= lo && b <= hi } else { b >= 0x80 && b <= 0xBF };
        guard ok else { return -k; }
    }
    return n;
}

// The message nlohmann's strict dump throws for s (type_error 316), or ""
// when s is valid UTF-8.
fn utf8_error(s: const u8[:]) -> u8[>..] {
    fn hex(b: u8) -> u8[>..] { str("0x", "0123456789ABCDEF"[b >> 4 .. (b >> 4) + 1], "0123456789ABCDEF"[b & 15 .. (b & 15) + 1]) }
    var i = 0;
    while i < s.len {
        guard s[i] >= 0x80 else { i++; continue; }
        let n = utf8_len(s, i);
        if n > 0 { i += n; continue; }
        let bad = i + max(0, -n);
        if bad >= s.len { return str("[json.exception.type_error.316] incomplete UTF-8 string; last byte: ", hex(s[s.len - 1])); }
        return str("[json.exception.type_error.316] invalid UTF-8 byte at index ", bad, ": ", hex(s[bad]));
    }
    return str("");
}

fn put_int(out: u8[>..]&, v: i64) { format(out, v); }
fn put_bool(out: u8[>..]&, b: bool) { out.append(if b { "true" } else { "false" }); }

// A double as nlohmann writes it: the fewest digits that read back,
// "1.0" for whole numbers, an exponent below 1e-4 and from 1e16; null for
// NaN and the infinities.
fn put_num(out: u8[>..]&, v: f64) {
    if v != v || v - v != 0.0 { out.append("null"); return; }
    number::float_repr(out, v);
}

// A float as nlohmann writes one: widened to a double.
fn put_f32(out: u8[>..]&, v: f32) { put_num(out, v); }

// Value v as dump() writes it, compact.
recursive fn dump(out: u8[>..]&, v: i64) {
    if v < 0 { out.append("null"); return; }
    let x = vals[v];
    if x.kind == Kind.Null { out.append("null"); }
    else if x.kind == Kind.Bool { put_bool(out, x.i != 0); }
    else if x.kind == Kind.Int { put_int(out, x.i); }
    else if x.kind == Kind.Float { put_num(out, x.f); }
    else if x.kind == Kind.String { put_str(out, text[x.s..x.s + x.sn]); }
    else if x.kind == Kind.Array {
        out.push('[');
        for k in x.n {
            if k > 0 { out.push(','); }
            dump(out, kids[x.at + k]);
        }
        out.push(']');
    } else {
        out.push('{');
        for k in x.n {
            if k > 0 { out.push(','); }
            let c = kids[x.at + k];
            put_str(out, text[vals[c].k..vals[c].k + vals[c].kn]);
            out.push(':');
            dump(out, c);
        }
        out.push('}');
    }
}


//
// nlohmann's parse errors (lexer::scan, parser::sax_parse_internal): the
// message ordered_json::parse throws for a text, found before the text is
// parsed here, so that a request's error is llama.cpp's
//

enum Tok { Uninit, True, False, Null, Str, Unsigned, Integer, Float, BeginArr, BeginObj, EndArr, EndObj,
           NameSep, ValueSep, ParseError, EndOfInput, LiteralOrValue }

// lexer::token_type_name
fn tok_name(t: Tok) -> const u8[:] {
    return match t {
        Uninit => "<uninitialized>", True => "true literal", False => "false literal", Null => "null literal",
        Str => "string literal", Unsigned, Integer, Float => "number literal", BeginArr => "'['", BeginObj => "'{'",
        EndArr => "']'", EndObj => "'}'", NameSep => "':'", ValueSep => "','", ParseError => "<parse error>",
        EndOfInput => "end of input", LiteralOrValue => "'[', '{', or a literal",
    };
}

// The control characters' names, U+0000 to U+001F, and the short escapes some have.
let CTRL_NAMES = ["NUL", "SOH", "STX", "ETX", "EOT", "ENQ", "ACK", "BEL", "BS", "HT", "LF", "VT", "FF", "CR", "SO", "SI",
                  "DLE", "DC1", "DC2", "DC3", "DC4", "NAK", "SYN", "ETB", "CAN", "EM", "SUB", "ESC", "FS", "GS", "RS", "US"];

fn hex4(out: u8[>..]&, v: i64) {
    let digits = "0123456789ABCDEF";
    for k in 4 { out.push(digits[(v >> (12 - 4 * k)) & 15]); }
}

// The message nlohmann's parse(src) throws, or nothing when src parses.
fn parse_error_of(src: const u8[:]) -> u8[>..] {
    var at = 0;                     // the next byte to read
    var current = 0;                // the byte read last, -1 at the end
    var next_unget = false;
    var chars_total = 0;            // position_t
    var chars_line = 0;
    var lines = 0;
    var tok: u8[>..] = [];          // token_string: the bytes read since the last string's or number's start
    var err: u8[>..] = [];          // error_message
    fn get() -> i64 {
        chars_total++;
        chars_line++;
        if next_unget { next_unget = false; }
        else {
            current = if at < src.len { src[at] } else { -1 };
            at++;
        }
        if current != -1 { tok.push(current as! u8); }
        if current == '\n' {
            lines++;
            chars_line = 0;
        }
        return current;
    }
    fn unget() {
        next_unget = true;
        chars_total--;
        if chars_line == 0 { if lines > 0 { lines--; } } else { chars_line--; }
        if current != -1 { tok.pop(); }
    }
    fn reset() {
        tok.clear();
        tok.push(current as! u8);
    }
    fn fail_with(msg: const u8[:]) -> Tok {
        err.clear();
        err.append(msg);
        return Tok.ParseError;
    }
    fn codepoint() -> i64 {
        var cp = 0;
        for k in 4 {
            let ch = get();
            let d = if ch >= '0' && ch <= '9' { ch - '0' } else if ch >= 'A' && ch <= 'F' { ch - 'A' + 10 }
                    else if ch >= 'a' && ch <= 'f' { ch - 'a' + 10 } else { -1 };
            if d < 0 { return -1; }
            cp += d << (12 - 4 * k);
        }
        return cp;
    }
    // next_byte_in_range: the bytes after a lead byte, each in its range
    fn in_ranges(r: const i64[:]) -> bool {
        var k = 0;
        while k < r.len {
            let ch = get();
            if ch < r[k] || ch > r[k + 1] { return false; }
            k += 2;
        }
        return true;
    }
    fn scan_string() -> Tok {
        reset();
        loop {
            let ch = get();
            if ch == -1 { return fail_with("invalid string: missing closing quote"); }
            if ch == '"' { return Tok.Str; }
            if ch == '\\' {
                let e = get();
                if e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't' { continue; }
                if e != 'u' { return fail_with("invalid string: forbidden character after backslash"); }
                let cp1 = codepoint();
                if cp1 == -1 { return fail_with("invalid string: '\\u' must be followed by 4 hex digits"); }
                if cp1 >= 0xD800 && cp1 <= 0xDBFF {
                    if !(get() == '\\' && get() == 'u') { return fail_with("invalid string: surrogate U+D800..U+DBFF must be followed by U+DC00..U+DFFF"); }
                    let cp2 = codepoint();
                    if cp2 == -1 { return fail_with("invalid string: '\\u' must be followed by 4 hex digits"); }
                    if cp2 < 0xDC00 || cp2 > 0xDFFF { return fail_with("invalid string: surrogate U+D800..U+DBFF must be followed by U+DC00..U+DFFF"); }
                } else if cp1 >= 0xDC00 && cp1 <= 0xDFFF {
                    return fail_with("invalid string: surrogate U+DC00..U+DFFF must follow U+D800..U+DBFF");
                }
                continue;
            }
            if ch < 0x20 {
                var m: u8[>..] = [];
                m.append("invalid string: control character U+");
                hex4(m, ch);
                m.append(str(" (", CTRL_NAMES[ch], ") must be escaped to \\u"));
                hex4(m, ch);
                let short: const u8[:] = match ch { 8 => "b", 9 => "t", 10 => "n", 12 => "f", 13 => "r", _ => "" };
                if short.len > 0 { m.append(str(" or \\", short)); }
                return fail_with(m);
            }
            if ch < 0x80 { continue; }
            let ok = if ch >= 0xC2 && ch <= 0xDF { in_ranges([0x80, 0xBF]) }
                     else if ch == 0xE0 { in_ranges([0xA0, 0xBF, 0x80, 0xBF]) }
                     else if (ch >= 0xE1 && ch <= 0xEC) || ch == 0xEE || ch == 0xEF { in_ranges([0x80, 0xBF, 0x80, 0xBF]) }
                     else if ch == 0xED { in_ranges([0x80, 0x9F, 0x80, 0xBF]) }
                     else if ch == 0xF0 { in_ranges([0x90, 0xBF, 0x80, 0xBF, 0x80, 0xBF]) }
                     else if ch >= 0xF1 && ch <= 0xF3 { in_ranges([0x80, 0xBF, 0x80, 0xBF, 0x80, 0xBF]) }
                     else if ch == 0xF4 { in_ranges([0x80, 0x8F, 0x80, 0xBF, 0x80, 0xBF]) }
                     else { false };
            if !ok { return fail_with("invalid string: ill-formed UTF-8 byte"); }
        }
        return Tok.Str;
    }
    fn is_digit(ch: i64) -> bool { ch >= '0' && ch <= '9' }
    fn scan_number() -> Tok {
        reset();
        var t = Tok.Unsigned;
        var ch = current;
        if ch == '-' {
            t = Tok.Integer;
            ch = get();
            if !is_digit(ch) { return fail_with("invalid number; expected digit after '-'"); }
        }
        // the integer part: 0, or a digit and more
        if ch != '0' { while is_digit(get()) {} } else { get(); }
        if current == '.' {
            t = Tok.Float;
            if !is_digit(get()) { return fail_with("invalid number; expected digit after '.'"); }
            while is_digit(get()) {}
        }
        if current == 'e' || current == 'E' {
            t = Tok.Float;
            var e = get();
            if e == '+' || e == '-' {
                if !is_digit(get()) { return fail_with("invalid number; expected digit after exponent sign"); }
            } else if !is_digit(e) {
                return fail_with("invalid number; expected '+', '-', or digit after exponent");
            }
            while is_digit(get()) {}
        }
        unget();
        return t;
    }
    fn scan_literal(text: const u8[:], t: Tok) -> Tok {
        for i in 1..text.len {
            if get() != text[i] { return fail_with("invalid literal"); }
        }
        return t;
    }
    fn scan() -> Tok {
        if chars_total == 0 {
            // skip_bom
            var bom_ok = true;
            if get() == 0xEF { bom_ok = get() == 0xBB && get() == 0xBF; } else { unget(); }
            if !bom_ok { return fail_with("invalid BOM; must be 0xEF 0xBB 0xBF if given"); }
        }
        loop {
            get();
            if !(current == ' ' || current == '\t' || current == '\n' || current == '\r') { break; }
        }
        return match current {
            '[' => Tok.BeginArr, ']' => Tok.EndArr, '{' => Tok.BeginObj, '}' => Tok.EndObj,
            ':' => Tok.NameSep, ',' => Tok.ValueSep,
            't' => scan_literal("true", Tok.True),
            'f' => scan_literal("false", Tok.False),
            'n' => scan_literal("null", Tok.Null),
            '"' => scan_string(),
            '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9' => scan_number(),
            0, -1 => Tok.EndOfInput,
            _ => fail_with("invalid literal"),
        };
    }

    var last = Tok.Uninit;
    fn next() -> Tok {
        last = scan();
        return last;
    }
    // get_token_string: the control characters as <U+XXXX>
    fn token_string() -> u8[>..] {
        var o: u8[>..] = [];
        for b in tok {
            if b <= 0x1F { o.append("<U+"); hex4(o, b); o.push('>'); } else { o.push(b); }
        }
        return o;
    }
    // parse_error::create(101) with exception_message(expected, context)
    fn syntax(expected: Tok, context: const u8[:]) -> u8[>..] {
        var m: u8[>..] = [];
        m.append(str("[json.exception.parse_error.101] parse error at line ", lines + 1, ", column ", chars_line, ": syntax error "));
        if context.len > 0 { m.append(str("while parsing ", context, " ")); }
        m.append("- ");
        if last == Tok.ParseError { m.append(str(err, "; last read: '", token_string(), "'")); }
        else { m.append(str("unexpected ", tok_name(last))); }
        if expected != Tok.Uninit { m.append(str("; expected ", tok_name(expected))); }
        return m;
    }

    // sax_parse_internal, with the parser's first token read
    next();
    var states: bool[>..] = [];     // array (true) or object
    var skip = false;
    loop {
        if !skip {
            match last {
                BeginObj => {
                    if next() != Tok.EndObj {
                        if last != Tok.Str { return syntax(Tok.Str, "object key"); }
                        if next() != Tok.NameSep { return syntax(Tok.NameSep, "object separator"); }
                        states.push(false);
                        next();
                        continue;
                    }
                },
                BeginArr => {
                    if next() != Tok.EndArr {
                        states.push(true);
                        continue;
                    }
                },
                Float, Unsigned, Integer => {
                    // a number out of a double's range (an integer too large is read as a float)
                    var used = 0;
                    let d = number::c_strtod(tok, used);
                    if d - d != 0.0 {
                        return str("[json.exception.out_of_range.406] number overflow parsing '", token_string(), "'");
                    }
                },
                True, False, Null, Str => {},
                ParseError => { return syntax(Tok.Uninit, "value"); },
                EndOfInput => {
                    if chars_total == 1 {
                        return str("[json.exception.parse_error.101] parse error at line ", lines + 1, ", column ", chars_line,
                                   ": attempting to parse an empty input; check that your input string or stream contains the expected JSON");
                    }
                    return syntax(Tok.LiteralOrValue, "value");
                },
                _ => { return syntax(Tok.LiteralOrValue, "value"); },
            }
        } else {
            skip = false;
        }
        if states.len == 0 { break; }
        if states[states.len - 1] {
            if next() == Tok.ValueSep {
                next();
                continue;
            }
            if last == Tok.EndArr {
                states.pop();
                skip = true;
                continue;
            }
            return syntax(Tok.EndArr, "array");
        }
        if next() == Tok.ValueSep {
            if next() != Tok.Str { return syntax(Tok.Str, "object key"); }
            if next() != Tok.NameSep { return syntax(Tok.NameSep, "object separator"); }
            next();
            continue;
        }
        if last == Tok.EndObj {
            states.pop();
            skip = true;
            continue;
        }
        return syntax(Tok.EndObj, "object");
    }
    if next() != Tok.EndOfInput { return syntax(Tok.EndOfInput, "value"); }
    return [];
}
