// llama.cpp's Jinja engine, the one its chat templates run on: its values.
// A value is an index into `vals`, shared the way llama.cpp shares a
// shared_ptr<value_t>: an array or an object changed through one index is
// changed for all. The contents live in arenas beside it: a string is a run
// of parts in `parts`, each a range of `text` that remembers whether it came
// from the user's input; an array is a range of `items`, an object a range
// of key and value pairs in it. Nothing is freed until reset().
// port-of: common/jinja/value.h, common/jinja/string.cpp, common/jinja/value.cpp (values, JSON)
// port-of: common/jinja/utils.h (fmt_error_with_source, peak_source)
import std;
import exception;
import .number;
import .jinja_lexer;
import .jinja_parser;
import .jinja_runtime;
import .jinja_builtins;

namespace jinja;


// JINJA_LIMIT: how deep templates, values and calls may nest.
let LIMIT = 128;

enum ValKind {
    Undef,
    None,
    Bool,
    Int,
    Float,
    String,
    Array,
    Tuple,   // an array that cannot change
    Object,
    Func,
    Kwarg,   // a keyword argument, name=value, on its way into a call
}

// What a template did with a value, which caps_get reads: the operations
// llama.cpp's stats record, the ones anything looks at.
let OP_TEST_IS_STRING: u8 = 1;
let OP_SELECTATTR: u8 = 2;
let OP_ARRAY_ACCESS: u8 = 4;

// A function value's `a`: a builtin's id, or one of these.
let FN_MACRO = -1;    // a {% macro %}: c is its node
let FN_CALLER = -2;   // the body of a {% call %}: c is its node, d the scope it captured

struct Val {
    kind: ValKind,
    used: bool = false,     // stats: the template read it
    ops: u8 = 0,            // stats: OP_* the template applied to it
    builtins: bool = true,  // an object with methods: not the context, a loop or a namespace
    i: i64 = 0,             // a bool or int; a string's length in bytes
    f: f64 = 0.0,           // a number as a float
    a: i64 = -1,            // string: first part; array, object: first item; func: builtin id or FN_*; undefined: hint (a string); kwarg: key (a string)
    n: i64 = 0,             // parts, items or key and value pairs
    cap: i64 = 0,           // array, object: room in items
    b: i64 = -1,            // func: the bound first argument; kwarg: the value
    c: i64 = -1,            // func: the macro's or call's node
    d: i64 = -1,            // func: the scope a call body captured
    name: i64 = -1,         // func: its name (a string)
    flat: i64 = -1,         // string: where all its bytes are, in a row, in text
}

// mark: 0 for template text, else MARK_INPUT and the bits a caller adds
// (jinja::string_part::mark)
struct Part { off: i64, len: i64, mark: u32 }

let MARK_INPUT: u32 = 1;

// A non-zero mark with MARK_INPUT in it (mark_normalize).
fn mark_normalize(mark: u32) -> u32 { if mark != 0 { mark | MARK_INPUT } else { 0 } }

var vals: Val[>..<] = [];
var text: u8[>..<] = [];
var parts: Part[>..<] = [];
var items: i64[>..<] = [];

// The arguments of the calls in progress, each call's a range of it.
var argstack: i64[>..<] = [];
// String parts being gathered into a block's output.
var gather: Part[>..<] = [];

// Frees every value, string, array and object.
fn reset() {
    vals.clear();
    text.clear();
    parts.clear();
    items.clear();
    argstack.clear();
    gather.clear();
}

//
// errors
//

// What a failure throws; the message is in err. llama.cpp's not-implemented
// errors are told apart, as its tests skip them.
struct Fail { not_implemented: bool }

var err: u8[>..<] = [];

// The statement being executed, which an error message names.
var cur_node = -1;

// Throws msg as a std::runtime_error would leave llama.cpp's statement::execute:
// with the statement being executed and where it is in the source.
fn fail(msg: const u8[:]) {
    err.clear();
    if cur_node < 0 {
        err.append(msg);
    } else {
        let src = run_source();
        let pos = nodes[cur_node].pos;
        if src.len == 0 {
            format(err, "\nError executing ", node_type(nodes[cur_node].kind), " at position ", pos, ": ", msg);
        } else {
            format(err, "\n------------\nWhile executing ", node_type(nodes[cur_node].kind), " at ");
            line_col(err, src, pos);
            err.append(" in source:\n");
            peak_source(err, src, pos);
            format(err, "\nError: ", msg);
        }
    }
    exception::throw(Fail { not_implemented: false });
}

// llama.cpp's not_implemented_exception: passed on as it is.
fn not_implemented(msg: const u8[:]) {
    err.clear();
    format(err, "NotImplemented: ", msg);
    exception::throw(Fail { not_implemented: true });
}

// An error that is not a statement's: the lexer's and the parser's.
fn fail_plain(msg: const u8[:]) {
    err.clear();
    err.append(msg);
    exception::throw(Fail { not_implemented: false });
}

// "line L, column C" of pos in source.
fn line_col(out, source: const u8[:], pos: i64) {
    var line = 1;
    var col = 1;
    var i = 0;
    while i < pos && i < source.len {
        if source[i] == '\n' { line++; col = 1; } else { col++; }
        i++;
    }
    format(out, "line ", line, ", column ", col);
}

// The source around pos with a caret under it (utils.h peak_source).
fn peak_source(out, source: const u8[:], pos: i64) {
    if source.len == 0 { out.append("(no source available)"); return; }
    let start = if pos >= 40 { pos - 40 } else { 0 };
    let end = min(pos + 40, source.len);
    out.append("...");
    for c in source[min(start, end)..end] {
        if c == '\n' { out.append("↵"); } else { out.push(c); }
    }
    out.append("...\n");
    for i in pos - start + 3 { out.push(' '); }
    out.push('^');
}

//
// making values
//

fn new_val(v: Val) -> i64 {
    vals.push(v);
    return vals.len - 1;
}

fn mk_undef() -> i64 { new_val(Val { kind: ValKind.Undef, .. }) }

// An undefined value that says where it came from, in error messages.
fn mk_undef_hint(hint: const u8[:]) -> i64 {
    let h = mk_str(hint, 0);
    return new_val(Val { kind: ValKind.Undef, a: h, .. });
}

fn mk_none() -> i64 { new_val(Val { kind: ValKind.None, .. }) }

fn mk_bool(b: bool) -> i64 {
    let i = if b { 1 } else { 0 };
    return new_val(Val { kind: ValKind.Bool, i: i, f: i, .. });
}

// value_int_t: its float is the same number, or an infinity when a double
// cannot hold it.
fn mk_int(v: i64) -> i64 {
    var f = v as f64;
    if f >= 9223372036854775808.0 || (f as! i64) != v { f = if v < 0 { -1.0 / 0.0 } else { 1.0 / 0.0 }; }
    return new_val(Val { kind: ValKind.Int, i: v, f: f, .. });
}

fn mk_float(v: f64) -> i64 {
    return new_val(Val { kind: ValKind.Float, i: trunc_int(v), f: v, .. });
}

// static_cast<int64_t>(v) as x86 does it: 0 for NaN and infinities (which
// value_float_t checks for), INT64_MIN for what does not fit.
fn trunc_int(v: f64) -> i64 {
    if v != v || v - v != 0.0 { return 0; }
    if !(v < 9223372036854775808.0 && v >= -9223372036854775808.0) { return -9223372036854775807 - 1; }
    return v as! i64;
}

// A string of one part: bytes, copied into text.
fn mk_str(bytes: const u8[:], mark: u32) -> i64 {
    let off = text.len;
    text.append(bytes);
    parts.push(Part { off: off, len: bytes.len, mark: mark_normalize(mark) });
    return new_val(Val { kind: ValKind.String, i: bytes.len, a: parts.len - 1, n: 1, flat: off, .. });
}

// A string of no parts: what an empty block makes.
fn mk_empty() -> i64 {
    return new_val(Val { kind: ValKind.String, a: parts.len, n: 0, flat: 0, .. });
}

// A string of the parts parts[first..]: the ones just pushed.
fn mk_parts(first: i64) -> i64 {
    var len = 0;
    for k in first..parts.len { len += parts[k].len; }
    let n = parts.len - first;
    let flat = if n == 1 { parts[first].off } else if n == 0 { 0 } else { -1 };
    return new_val(Val { kind: ValKind.String, i: len, a: first, n: n, flat: flat, .. });
}

// Pushes the parts of string s onto parts.
fn push_parts(s: i64) {
    let v = vals[s];
    for k in v.n { parts.push(parts[v.a + k]); }
}

// A string of a's parts and then b's (string::append).
fn mk_concat(a: i64, b: i64) -> i64 {
    let first = parts.len;
    push_parts(a);
    push_parts(b);
    return mk_parts(first);
}

// Adds to r's parts the bits common to all of s's (string::mark_input_based_on).
fn mark_input_based_on(r: i64, s: i64) {
    let mark = common_mark(s);
    let v = vals[r];
    for k in v.n { parts[v.a + k].mark |= mark; }
}

// The bits set in all of s's parts, 0 when it has none (string::common_mark).
fn common_mark(s: i64) -> u32 {
    let v = vals[s];
    if v.n == 0 { return 0; }
    var mark: u32 = 0xFFFFFFFF;
    for k in v.n { mark &= parts[v.a + k].mark; }
    return mark;
}

// Sets mark on every string inside v, overwriting the old one (value_mark_input).
recursive fn mark_input(v: i64, mark: u32, depth: i64) {
    // from_json keeps arrays and objects within LIMIT, so value_mark_input's error cannot happen
    match kind(v) {
        String => {
            let x = vals[v];
            for j in x.n { parts[x.a + j].mark = mark_normalize(mark); }
        },
        Array, Tuple => {
            assert(depth < LIMIT);
            for j in arr_len(v) { mark_input(arr_at(v, j), mark, depth + 1); }
        },
        Object => {
            assert(depth < LIMIT);
            for j in obj_len(v) { mark_input(obj_value(v, j), mark, depth + 1); }
        },
        _ => {},
    }
}

// A string's bytes, all of them in a row.
fn sbytes(s: i64) -> const u8[:] {
    let v = vals[s];
    if v.flat >= 0 { return text[v.flat..v.flat + v.i]; }
    let off = text.len;
    for k in v.n {
        let p = parts[v.a + k];
        for i in p.len { text.push(text[p.off + i]); }
    }
    vals[s].flat = off;
    return text[off..off + v.i];
}

fn part_bytes(p: Part) -> const u8[:] { text[p.off..p.off + p.len] }

fn mk_array() -> i64 { new_val(Val { kind: ValKind.Array, .. }) }

fn mk_tuple() -> i64 { new_val(Val { kind: ValKind.Tuple, .. }) }

fn mk_object() -> i64 { new_val(Val { kind: ValKind.Object, .. }) }

// Room for one more item in array or object v (a pair takes two).
fn grow(v: i64, width: i64) {
    let x = vals[v];
    if x.n < x.cap { return; }
    let cap = if x.cap == 0 { 4 } else { x.cap * 2 };
    let start = items.len;
    for k in x.n * width { items.push(items[x.a + k]); }
    for k in (cap - x.n) * width { items.push(-1); }
    vals[v].a = start;
    vals[v].cap = cap;
}

// Appends item to array a, a tuple too while it is being made.
fn arr_push(a: i64, item: i64) {
    grow(a, 1);
    let x = vals[a];
    items[x.a + x.n] = item;
    vals[a].n = x.n + 1;
}

fn arr_len(a: i64) -> i64 { vals[a].n }

fn arr_at(a: i64, k: i64) -> i64 { items[vals[a].a + k] }

fn is_array(v: i64) -> bool { vals[v].kind == ValKind.Array || vals[v].kind == ValKind.Tuple }

fn kind(v: i64) -> ValKind { vals[v].kind }

// A new array (or tuple, after kind) of the values items[from..from + n].
fn mk_array_of(kind: ValKind, from: i64, n: i64) -> i64 {
    let a = new_val(Val { kind: kind, .. });
    for k in n { arr_push(a, items[from + k]); }
    return a;
}

fn obj_len(o: i64) -> i64 { vals[o].n }

fn obj_key(o: i64, k: i64) -> i64 { items[vals[o].a + 2 * k] }

fn obj_value(o: i64, k: i64) -> i64 { items[vals[o].a + 2 * k + 1] }

// A copy of object o, its pairs in the same order (the object's own copy
// constructor: it keeps whether o has methods).
fn obj_copy(o: i64) -> i64 {
    let c = new_val(Val { kind: ValKind.Object, used: vals[o].used, ops: vals[o].ops, builtins: vals[o].builtins, .. });
    for k in obj_len(o) { obj_append(c, obj_key(o, k), obj_value(o, k)); }
    return c;
}

fn obj_append(o: i64, key: i64, v: i64) {
    grow(o, 2);
    let x = vals[o];
    items[x.a + 2 * x.n] = key;
    items[x.a + 2 * x.n + 1] = v;
    vals[o].n = x.n + 1;
}

// The pair of o whose key is equivalent to key, or -1. A key that cannot be
// hashed is an error, as in llama.cpp's has_key.
fn obj_find(o: i64, key: i64) -> i64 {
    if !immutable(key) || !hashable(key) { fail(str("Object key of unhashable type: ", tname(key))); }
    for k in obj_len(o) {
        if equiv(obj_key(o, k), key) { return k; }
    }
    return -1;
}

// The pair of o whose key is the string name, or -1.
fn obj_find_name(o: i64, name: const u8[:]) -> i64 {
    for k in obj_len(o) {
        let key = obj_key(o, k);
        if vals[key].kind == ValKind.String && vals[key].i == name.len && sbytes(key) == name { return k; }
    }
    return -1;
}

// o[key] = v, in the place key had if it had one (value_object_t::insert).
fn obj_set(o: i64, key: i64, v: i64) {
    let k = obj_find(o, key);
    if k >= 0 { items[vals[o].a + 2 * k + 1] = v; return; }
    obj_append(o, key, v);
}

fn obj_set_name(o: i64, name: const u8[:], v: i64) {
    let k = obj_find_name(o, name);
    if k >= 0 { items[vals[o].a + 2 * k + 1] = v; return; }
    obj_append(o, mk_str(name, 0), v);
}

// o[key], or -1.
fn obj_get(o: i64, key: i64) -> i64 {
    let k = obj_find(o, key);
    return if k >= 0 { obj_value(o, k) } else { -1 };
}

fn obj_get_name(o: i64, name: const u8[:]) -> i64 {
    let k = obj_find_name(o, name);
    return if k >= 0 { obj_value(o, k) } else { -1 };
}

//
// what a value is
//

fn numeric(v: i64) -> bool {
    let k = vals[v].kind;
    return k == ValKind.Int || k == ValKind.Float || k == ValKind.Bool;
}

fn immutable(v: i64) -> bool {
    let k = vals[v].kind;
    return k != ValKind.Array && k != ValKind.Object;
}

recursive fn hashable(v: i64) -> bool {
    let x = vals[v];
    if x.kind == ValKind.Array || x.kind == ValKind.Tuple {
        for k in x.n {
            let e = items[x.a + k];
            if !immutable(e) || !hashable(e) { return false; }
        }
        return true;
    }
    if x.kind == ValKind.Object {
        for k in x.n {
            let e = items[x.a + 2 * k + 1];
            if !immutable(e) || !hashable(e) { return false; }
        }
        return true;
    }
    return x.kind != ValKind.Undef && x.kind != ValKind.Func;
}

// `==` (value_t::operator==, its equivalent()): numbers by their int and
// float views, so 1 == 1.0 == true; strings by their text; arrays and
// objects item by item, if both can be hashed.
recursive fn equiv(a: i64, b: i64) -> bool {
    let x = vals[a];
    let y = vals[b];
    if x.kind == ValKind.Int || x.kind == ValKind.Float || x.kind == ValKind.Bool {
        return numeric(b) && x.i == y.i && x.f == y.f;
    }
    if x.kind == ValKind.String { return y.kind == ValKind.String && x.i == y.i && sbytes(a) == sbytes(b); }
    if x.kind == ValKind.Array || x.kind == ValKind.Tuple {
        if y.kind != x.kind || !hashable(a) || !hashable(b) || x.n != y.n { return false; }
        for k in x.n {
            if !equiv(items[x.a + k], items[y.a + k]) { return false; }
        }
        return true;
    }
    if x.kind == ValKind.Object {
        if y.kind != ValKind.Object || !hashable(a) || !hashable(b) || x.n != y.n { return false; }
        for k in x.n {
            if !equiv(items[x.a + 2 * k], items[y.a + 2 * k]) { return false; }
            if !equiv(items[x.a + 2 * k + 1], items[y.a + 2 * k + 1]) { return false; }
        }
        return true;
    }
    if x.kind == ValKind.Kwarg { return y.kind == ValKind.Kwarg && equiv(x.a, y.a) && x.b == y.b; }
    return x.kind == y.kind;
}

// as_bool(): what `if` makes of a value. A function or keyword argument has none.
fn truthy(v: i64) -> bool {
    let x = vals[v];
    if x.kind == ValKind.Bool || x.kind == ValKind.Int { return x.i != 0; }
    if x.kind == ValKind.Float { return x.f != 0.0; }
    if x.kind == ValKind.String { return x.i > 0; }
    if x.kind == ValKind.Array || x.kind == ValKind.Tuple || x.kind == ValKind.Object { return x.n > 0; }
    if x.kind == ValKind.None || x.kind == ValKind.Undef { return false; }
    if x.kind == ValKind.Func { return true; }    // like Python, a function is truthy
    fail(str(tname(v), " is not a bool value"));
    return false;
}

// as_int(), for the values that have one.
fn as_int(v: i64) -> i64 {
    let k = vals[v].kind;
    if k == ValKind.Int || k == ValKind.Float || k == ValKind.Bool { return vals[v].i; }
    fail(str(tname(v), " is not an int value"));
    return 0;
}

fn as_float(v: i64) -> f64 {
    let k = vals[v].kind;
    if k == ValKind.Int || k == ValKind.Float { return vals[v].f; }
    fail(str(tname(v), " is not a float value"));
    return 0.0;
}

// value_t::type(): a value's type, as error messages name it.
fn tname(v: i64) -> u8[>..] {
    let x = vals[v];
    if x.kind == ValKind.Undef {
        if x.a < 0 { return str("Undefined"); }
        return str("Undefined (hint: '", sbytes(x.a), "')");
    }
    return str(match x.kind {
        None => "None",
        Bool => "Boolean",
        Int => "Integer",
        Float => "Float",
        String => "String",
        Array => "Array",
        Tuple => "Tuple",
        Object => "Object",
        Func => "Function",
        _ => "KwArg",
    });
}

//
// values as text
//

// s as a JSON string, with value_to_json's escapes.
fn json_string(out: u8[>..]&, s: const u8[:]) {
    out.push('"');
    for c in s {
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
    }
    out.push('"');
}

// An object key's text in JSON: a float as float_json writes it, anything
// else as its as_string().
fn key_text(out: u8[>..]&, key: i64) {
    if vals[key].kind == ValKind.Float { number::float_json(out, vals[key].f); } else { out.append(sbytes(as_string(key))); }
}

fn key_less(a: i64, b: i64) -> bool {
    var x: u8[>..] = [];
    var y: u8[>..] = [];
    key_text(x, a);
    key_text(y, b);
    for i in min(x.len, y.len) { if x[i] != y[i] { return x[i] < y[i]; } }
    return x.len < y.len;
}

// The members of the objects being written, in the order they are written
// in: a run per object, from the top of the stack.
var json_order: i64[>..<] = [];

// value_to_json: v as JSON, its objects' keys in their order, or sorted by
// their text with sort_keys (in byte order, Python's code point order).
// indent < 0 writes one line; otherwise each item on a line of its own.
recursive fn to_json(out: u8[>..]&, v: i64, lvl: i64, indent: i64, item_sep: const u8[:], key_sep: const u8[:], sort_keys: bool = false) {
    let x = vals[v];
    if x.kind == ValKind.None || x.kind == ValKind.Undef { out.append("null"); return; }
    if x.kind == ValKind.Bool { out.append(if x.i != 0 { "true" } else { "false" }); return; }
    if x.kind == ValKind.Int { format(out, x.i); return; }
    if x.kind == ValKind.Float { number::float_json(out, x.f); return; }
    if x.kind == ValKind.String { json_string(out, sbytes(v)); return; }
    let is_arr = x.kind == ValKind.Array || x.kind == ValKind.Tuple;
    if !is_arr && x.kind != ValKind.Object { out.append("null"); return; }
    if lvl >= LIMIT { fail(str("value is nested more than ", LIMIT, " levels deep")); }
    out.push(if is_arr { '[' } else { '{' });
    let mark = json_order.len;
    for k in x.n { json_order.push(k); }
    if !is_arr && sort_keys {
        stable_sort(json_order[mark..json_order.len]) { i, j => key_less(items[x.a + 2 * i], items[x.a + 2 * j]) };
    }
    if x.n > 0 {
        if indent >= 0 { out.push('\n'); }
        for q in x.n {
            let k = json_order[mark + q];
            if indent > 0 { for i in (lvl + 1) * indent { out.push(' '); } }
            if is_arr {
                to_json(out, items[x.a + k], lvl + 1, indent, item_sep, key_sep, sort_keys);
            } else {
                let key = items[x.a + 2 * k];
                if vals[key].kind == ValKind.Float {
                    var t: u8[>..] = [];
                    number::float_json(t, vals[key].f);
                    json_string(out, t);
                } else {
                    json_key(out, key);
                }
                out.append(key_sep);
                to_json(out, items[x.a + 2 * k + 1], lvl + 1, indent, item_sep, key_sep, sort_keys);
            }
            if q < x.n - 1 { out.append(item_sep); }
            if indent >= 0 { out.push('\n'); }
        }
        if indent > 0 { for i in lvl * indent { out.push(' '); } }
    }
    json_order.resize(mark);
    out.push(if is_arr { ']' } else { '}' });
}

// An object key as JSON: its as_string().
fn json_key(out: u8[>..]&, key: i64) {
    let s = as_string(key);
    json_string(out, sbytes(s));
}

// value_to_string_repr: a string in quotes (as JSON if it holds a '),
// anything else as its repr.
recursive fn write_repr(out: u8[>..]&, v: i64) {
    let x = vals[v];
    if x.kind == ValKind.String {
        let s = sbytes(v);
        if find(s, "'") >= 0 { json_string(out, s); } else { out.push('\''); out.append(s); out.push('\''); }
        return;
    }
    write_text(out, v);
}

// as_string() for what is not a string, as_repr() for what has no string.
recursive fn write_text(out: u8[>..]&, v: i64) {
    let x = vals[v];
    if x.kind == ValKind.String { out.append(sbytes(v)); return; }
    if x.kind == ValKind.Int { format(out, x.i); return; }
    if x.kind == ValKind.Float { number::float_repr(out, x.f); return; }
    if x.kind == ValKind.Bool { out.append(if x.i != 0 { "True" } else { "False" }); return; }
    if x.kind == ValKind.None { out.append("None"); return; }
    if x.kind == ValKind.Array || x.kind == ValKind.Tuple {
        let t = x.kind == ValKind.Tuple;
        out.push(if t { '(' } else { '[' });
        for k in x.n {
            if k > 0 { out.append(", "); }
            write_repr(out, items[x.a + k]);
        }
        if t && x.n == 1 { out.push(','); }
        out.push(if t { ')' } else { ']' });
        return;
    }
    if x.kind == ValKind.Object {
        out.push('{');
        for k in x.n {
            if k > 0 { out.append(", "); }
            write_repr(out, items[x.a + 2 * k]);
            out.append(": ");
            write_repr(out, items[x.a + 2 * k + 1]);
        }
        out.push('}');
        return;
    }
    if x.kind == ValKind.Func {
        out.append("Function<");
        if x.name >= 0 { out.append(sbytes(x.name)); }
        out.append(">(");
        if x.b >= 0 { write_text(out, x.b); }
        out.push(')');
        return;
    }
    let t = tname(v);
    out.append(t);
}

// as_string(): the value itself for a string, a new string of its text for
// the rest; undefined, functions and keyword arguments have none.
fn as_string(v: i64) -> i64 {
    let k = vals[v].kind;
    if k == ValKind.String { return v; }
    if k == ValKind.Undef || k == ValKind.Func || k == ValKind.Kwarg { fail(str(tname(v), " is not a string value")); }
    var out: u8[>..] = [];
    write_text(out, v);
    return mk_str(out, 0);
}

//
// JSON in
//

// The JSON value in s as a value, its strings marked as input when mark is
// set (from_json); fails on malformed JSON.
fn from_json(s: const u8[:], mark: u32) -> i64 {
    var pos = skip_ws(s, 0);
    let v = parse_json(s, pos, mark, 0);
    pos = skip_ws(s, pos);
    if pos != s.len { fail_plain(str("[json.exception.parse_error] syntax error at byte ", pos + 1)); }
    return v;
}

fn skip_ws(s: const u8[:], at: i64) -> i64 {
    var p = at;
    while p < s.len && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t') { p++; }
    return p;
}

recursive fn parse_json(s: const u8[:], pos: i64&, mark: u32, depth: i64) -> i64 {
    guard pos < s.len else { fail_plain("[json.exception.parse_error] unexpected end of input"); return -1; };
    let c = s[pos];
    if c == '{' || c == '[' {
        if depth >= LIMIT { fail_plain(str("JSON is nested more than ", LIMIT, " levels deep")); }
        let is_obj = c == '{';
        let v = if is_obj { mk_object() } else { mk_array() };
        pos = skip_ws(s, pos + 1);
        let close: u8 = if is_obj { '}' } else { ']' };
        if pos < s.len && s[pos] == close { pos++; return v; }
        loop {
            if is_obj {
                guard pos < s.len && s[pos] == '"' else { fail_plain(str("[json.exception.parse_error] expected a key at byte ", pos + 1)); return -1; };
                let key = parse_json_string(s, pos, 0);
                pos = skip_ws(s, pos);
                guard pos < s.len && s[pos] == ':' else { fail_plain(str("[json.exception.parse_error] expected ':' at byte ", pos + 1)); return -1; };
                pos = skip_ws(s, pos + 1);
                let item = parse_json(s, pos, mark, depth + 1);
                obj_set(v, key, item);
            } else {
                let item = parse_json(s, pos, mark, depth + 1);
                arr_push(v, item);
            }
            pos = skip_ws(s, pos);
            guard pos < s.len else { fail_plain("[json.exception.parse_error] unexpected end of input"); return -1; };
            if s[pos] == ',' { pos = skip_ws(s, pos + 1); continue; }
            guard s[pos] == close else { fail_plain(str("[json.exception.parse_error] syntax error at byte ", pos + 1)); return -1; };
            pos++;
            return v;
        }
    }
    if c == '"' { return parse_json_string(s, pos, mark); }
    if starts_with(s[pos..], "true") { pos += 4; return mk_bool(true); }
    if starts_with(s[pos..], "false") { pos += 5; return mk_bool(false); }
    if starts_with(s[pos..], "null") { pos += 4; return mk_none(); }
    return parse_json_number(s, pos);
}

// The string whose opening quote is at s[pos], its escapes decoded.
fn parse_json_string(s: const u8[:], pos: i64&, mark: u32) -> i64 {
    let off = text.len;
    var p = pos + 1;
    loop {
        guard p < s.len else { fail_plain("[json.exception.parse_error] unterminated string"); };
        let c = s[p];
        p++;
        if c == '"' { break; }
        if c != '\\' { text.push(c); continue; }
        guard p < s.len else { fail_plain("[json.exception.parse_error] unterminated string"); };
        let e = s[p];
        p++;
        if e == '"' || e == '\\' || e == '/' { text.push(e); }
        else if e == 'n' { text.push('\n'); }
        else if e == 't' { text.push('\t'); }
        else if e == 'r' { text.push('\r'); }
        else if e == 'b' { text.push(8); }
        else if e == 'f' { text.push(12); }
        else if e == 'u' {
            var cp = hex4(s, p);
            p += 4;
            if cp >= 0xD800 && cp < 0xDC00 && p + 6 <= s.len && s[p] == '\\' && s[p + 1] == 'u' {
                let lo = hex4(s, p + 2);
                if lo >= 0xDC00 && lo < 0xE000 {
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    p += 6;
                }
            }
            text_utf8(cp);
        }
        else { fail_plain("[json.exception.parse_error] invalid escape"); }
    }
    pos = p;
    let len = text.len - off;
    parts.push(Part { off: off, len: len, mark: mark_normalize(mark) });
    return new_val(Val { kind: ValKind.String, i: len, a: parts.len - 1, n: 1, flat: off, .. });
}

// The UTF-8 of code point cp, onto text.
fn text_utf8(cp: i64) {
    if cp < 0x80 {
        text.push(cp as! u8);
    } else if cp < 0x800 {
        text.push((0xC0 | (cp >> 6)) as! u8);
        text.push((0x80 | (cp & 0x3F)) as! u8);
    } else if cp < 0x10000 {
        text.push((0xE0 | (cp >> 12)) as! u8);
        text.push((0x80 | ((cp >> 6) & 0x3F)) as! u8);
        text.push((0x80 | (cp & 0x3F)) as! u8);
    } else {
        text.push((0xF0 | (cp >> 18)) as! u8);
        text.push((0x80 | ((cp >> 12) & 0x3F)) as! u8);
        text.push((0x80 | ((cp >> 6) & 0x3F)) as! u8);
        text.push((0x80 | (cp & 0x3F)) as! u8);
    }
}

fn hex4(s: const u8[:], at: i64) -> i64 {
    guard at + 4 <= s.len else { fail_plain("[json.exception.parse_error] invalid \\u escape"); return 0; };
    var cp = 0;
    for i in 4 {
        let c = s[at + i];
        var d = -1;
        if c >= '0' && c <= '9' { d = c - '0'; }
        else if c >= 'a' && c <= 'f' { d = c - 'a' + 10; }
        else if c >= 'A' && c <= 'F' { d = c - 'A' + 10; }
        if d < 0 { fail_plain("[json.exception.parse_error] invalid \\u escape"); }
        cp = cp * 16 + d;
    }
    return cp;
}

// A number: an int when it has no fraction or exponent and fits 64 bits
// (one above i64's range wraps, as nlohmann's unsigned get<int64_t> does),
// a float otherwise.
fn parse_json_number(s: const u8[:], pos: i64&) -> i64 {
    var p = pos;
    if p < s.len && s[p] == '-' { p++; }
    let digits = p;
    while p < s.len && s[p] >= '0' && s[p] <= '9' { p++; }
    if p == digits { fail_plain(str("[json.exception.parse_error] syntax error at byte ", pos + 1)); }
    var is_int = true;
    if p < s.len && s[p] == '.' {
        is_int = false;
        p++;
        while p < s.len && s[p] >= '0' && s[p] <= '9' { p++; }
    }
    if p < s.len && (s[p] == 'e' || s[p] == 'E') {
        is_int = false;
        p++;
        if p < s.len && (s[p] == '+' || s[p] == '-') { p++; }
        while p < s.len && s[p] >= '0' && s[p] <= '9' { p++; }
    }
    let num = s[pos..p];
    pos = p;
    if is_int {
        let v, ok = parse_int(num);
        if ok { return mk_int(v); }
        if num[0] != '-' {
            var u: u64 = 0;
            var fits = true;
            for c in num {
                let d = (c - '0') as u64;
                if u > (18446744073709551615 - d) / 10 { fits = false; break; }
                u = u * 10 + d;
            }
            if fits { return mk_int(u as! i64); }
        }
    }
    var used = 0;
    return mk_float(number::c_strtod(num, used));
}

//
// stats
//

// Marks v as read by the template, and with deep, everything in it.
recursive fn mark_used(v: i64, deep: bool, depth: i64) {
    vals[v].used = true;
    if !deep { return; }
    let x = vals[v];
    if (x.kind == ValKind.Array || x.kind == ValKind.Tuple || x.kind == ValKind.Object) && depth >= LIMIT {
        fail(str("value is nested more than ", LIMIT, " levels deep"));
    }
    if x.kind == ValKind.Array || x.kind == ValKind.Tuple {
        for k in x.n { mark_used(items[x.a + k], deep, depth + 1); }
    } else if x.kind == ValKind.Object {
        for k in 2 * x.n { mark_used(items[x.a + k], deep, depth + 1); }
    }
}
