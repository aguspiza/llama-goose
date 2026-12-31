// llama.cpp's Jinja engine: the builtin functions, filters and tests, and
// the methods of each type (a filter x | f(y) is the method f of x, called
// with x first).
// port-of: common/jinja/value.cpp (builtins)
import std;
import .jinja;
import .number;
import .jinja_lexer;
import .jinja_parser;
import .jinja_runtime;
import .utf8;
import .jinja_tts_norm;

namespace jinja;

// global functions
let B_RAISE_EXCEPTION = 0;
let B_DICT = 1;
let B_NAMESPACE = 2;
let B_STRFTIME_NOW = 3;
let B_RANGE = 4;
let B_TOJSON = 5;
// tests: test_is_<name>
let B_TEST_BOOLEAN = 10;
let B_TEST_CALLABLE = 11;
let B_TEST_ODD = 12;
let B_TEST_EVEN = 13;
let B_TEST_FALSE = 14;
let B_TEST_TRUE = 15;
let B_TEST_DIVISIBLEBY = 16;
let B_TEST_STRING = 17;
let B_TEST_INTEGER = 18;
let B_TEST_FLOAT = 19;
let B_TEST_NUMBER = 20;
let B_TEST_ITERABLE = 21;
let B_TEST_MAPPING = 22;
let B_TEST_LOWER = 23;
let B_TEST_UPPER = 24;
let B_TEST_NONE = 25;
let B_TEST_DEFINED = 26;
let B_TEST_UNDEFINED = 27;
let B_TEST_EQ = 28;
let B_TEST_GE = 29;
let B_TEST_GT = 30;
let B_TEST_LT = 31;
let B_TEST_NE = 32;
let B_TEST_IN = 33;
let B_TEST_TEST = 34;
let B_TEST_SAMEAS = 35;
let B_TEST_ESCAPED = 36;
let B_TEST_FILTER = 37;
// methods shared by several types
let B_DEFAULT = 40;
let B_EMPTY_ARRAY = 41;      // what an undefined or none gives for a list
let B_EMPTY_STRING = 42;
let B_EMPTY_STRING_NOARGS = 43;
let B_EMPTY_INT = 44;
let B_EMPTY_UNDEF = 45;
let B_UNDEF_JOIN = 46;
let B_UNDEF_STRIP = 47;
let B_NONE_STRING = 48;
// int, float, bool
let B_INT_ABS = 50;
let B_INT_INT = 51;
let B_INT_FLOAT = 52;
let B_FLOAT_ABS = 53;
let B_FLOAT_INT = 54;
let B_FLOAT_FLOAT = 55;
let B_FLOAT_STRING = 56;
let B_BOOL_INT = 57;
let B_BOOL_FLOAT = 58;
let B_BOOL_STRING = 59;
// string
let B_STR_UPPER = 60;
let B_STR_LOWER = 61;
let B_STR_STRIP = 62;
let B_STR_RSTRIP = 63;
let B_STR_LSTRIP = 64;
let B_STR_TITLE = 65;
let B_STR_CAPITALIZE = 66;
let B_STR_LENGTH = 67;
let B_STR_STARTSWITH = 68;
let B_STR_ENDSWITH = 69;
let B_STR_SPLIT = 70;
let B_STR_RSPLIT = 71;
let B_STR_REPLACE = 72;
let B_STR_FORMAT = 73;
let B_STR_INT = 74;
let B_STR_FLOAT = 75;
let B_STR_STRING = 76;
let B_STR_SLICE = 77;
let B_STR_SAFE = 78;
let B_STR_INDENT = 79;
let B_STR_JOIN = 80;
// array
let B_ARR_LIST = 90;
let B_ARR_FIRST = 91;
let B_ARR_LAST = 92;
let B_ARR_LENGTH = 93;
let B_ARR_SLICE = 94;
let B_ARR_SELECTATTR = 95;
let B_ARR_SELECT = 96;
let B_ARR_REJECTATTR = 97;
let B_ARR_REJECT = 98;
let B_ARR_SUM = 99;
let B_ARR_JOIN = 100;
let B_ARR_STRING = 101;
let B_ARR_MAP = 102;
let B_ARR_APPEND = 103;
let B_ARR_POP = 104;
let B_ARR_SORT = 105;
let B_ARR_REVERSE = 106;
let B_ARR_MIN = 107;
let B_ARR_MAX = 108;
let B_ARR_UNIQUE = 109;
// object
let B_OBJ_GET = 110;
let B_OBJ_KEYS = 111;
let B_OBJ_VALUES = 112;
let B_OBJ_ITEMS = 113;
let B_OBJ_STRING = 114;
let B_OBJ_LENGTH = 115;
let B_OBJ_DICTSORT = 116;
let B_OBJ_JOIN = 117;
// the task templates' (jinja_tts_norm)
let B_TTS_NORM_SCAN = 120;
let B_TTS_NORM_SUB = 121;
let B_TTS_DICT = 122;
let B_TTS_G2P = 123;

struct Builtin { name: const u8[:], id: i64 }

let GLOBALS: Builtin[38] = [
    Builtin { "raise_exception", B_RAISE_EXCEPTION }, Builtin { "dict", B_DICT },
    Builtin { "namespace", B_NAMESPACE }, Builtin { "strftime_now", B_STRFTIME_NOW },
    Builtin { "range", B_RANGE }, Builtin { "tojson", B_TOJSON },
    Builtin { "test_is_boolean", B_TEST_BOOLEAN }, Builtin { "test_is_callable", B_TEST_CALLABLE },
    Builtin { "test_is_odd", B_TEST_ODD }, Builtin { "test_is_even", B_TEST_EVEN },
    Builtin { "test_is_false", B_TEST_FALSE }, Builtin { "test_is_true", B_TEST_TRUE },
    Builtin { "test_is_divisibleby", B_TEST_DIVISIBLEBY }, Builtin { "test_is_string", B_TEST_STRING },
    Builtin { "test_is_integer", B_TEST_INTEGER }, Builtin { "test_is_float", B_TEST_FLOAT },
    Builtin { "test_is_number", B_TEST_NUMBER }, Builtin { "test_is_iterable", B_TEST_ITERABLE },
    Builtin { "test_is_sequence", B_TEST_ITERABLE }, Builtin { "test_is_mapping", B_TEST_MAPPING },
    Builtin { "test_is_lower", B_TEST_LOWER }, Builtin { "test_is_upper", B_TEST_UPPER },
    Builtin { "test_is_none", B_TEST_NONE }, Builtin { "test_is_defined", B_TEST_DEFINED },
    Builtin { "test_is_undefined", B_TEST_UNDEFINED }, Builtin { "test_is_eq", B_TEST_EQ },
    Builtin { "test_is_equalto", B_TEST_EQ }, Builtin { "test_is_ge", B_TEST_GE },
    Builtin { "test_is_gt", B_TEST_GT }, Builtin { "test_is_greaterthan", B_TEST_GT },
    Builtin { "test_is_lt", B_TEST_LT }, Builtin { "test_is_lessthan", B_TEST_LT },
    Builtin { "test_is_ne", B_TEST_NE }, Builtin { "test_is_in", B_TEST_IN },
    Builtin { "test_is_test", B_TEST_TEST }, Builtin { "test_is_sameas", B_TEST_SAMEAS },
    Builtin { "test_is_escaped", B_TEST_ESCAPED }, Builtin { "test_is_filter", B_TEST_FILTER },
];

let INT_METHODS: Builtin[7] = [
    Builtin { "default", B_DEFAULT }, Builtin { "abs", B_INT_ABS }, Builtin { "int", B_INT_INT },
    Builtin { "float", B_INT_FLOAT }, Builtin { "safe", B_TOJSON }, Builtin { "string", B_TOJSON },
    Builtin { "tojson", B_TOJSON },
];

// Python's str() of a float: its repr
let FLOAT_METHODS: Builtin[7] = [
    Builtin { "default", B_DEFAULT }, Builtin { "abs", B_FLOAT_ABS }, Builtin { "int", B_FLOAT_INT },
    Builtin { "float", B_FLOAT_FLOAT }, Builtin { "safe", B_FLOAT_STRING }, Builtin { "string", B_FLOAT_STRING },
    Builtin { "tojson", B_TOJSON },
];

let STRING_METHODS: Builtin[23] = [
    Builtin { "default", B_DEFAULT }, Builtin { "upper", B_STR_UPPER }, Builtin { "lower", B_STR_LOWER },
    Builtin { "strip", B_STR_STRIP }, Builtin { "rstrip", B_STR_RSTRIP }, Builtin { "lstrip", B_STR_LSTRIP },
    Builtin { "title", B_STR_TITLE }, Builtin { "capitalize", B_STR_CAPITALIZE },
    Builtin { "length", B_STR_LENGTH }, Builtin { "startswith", B_STR_STARTSWITH },
    Builtin { "endswith", B_STR_ENDSWITH }, Builtin { "split", B_STR_SPLIT }, Builtin { "rsplit", B_STR_RSPLIT },
    Builtin { "replace", B_STR_REPLACE }, Builtin { "format", B_STR_FORMAT }, Builtin { "int", B_STR_INT },
    Builtin { "float", B_STR_FLOAT }, Builtin { "string", B_STR_STRING }, Builtin { "slice", B_STR_SLICE },
    Builtin { "safe", B_STR_SAFE }, Builtin { "tojson", B_TOJSON }, Builtin { "indent", B_STR_INDENT },
    Builtin { "join", B_STR_JOIN },
];

let BOOL_METHODS: Builtin[6] = [
    Builtin { "default", B_DEFAULT }, Builtin { "int", B_BOOL_INT }, Builtin { "float", B_BOOL_FLOAT },
    Builtin { "safe", B_BOOL_STRING }, Builtin { "string", B_BOOL_STRING }, Builtin { "tojson", B_TOJSON },
];

let ARRAY_METHODS: Builtin[22] = [
    Builtin { "default", B_DEFAULT }, Builtin { "list", B_ARR_LIST }, Builtin { "first", B_ARR_FIRST },
    Builtin { "last", B_ARR_LAST }, Builtin { "length", B_ARR_LENGTH }, Builtin { "slice", B_ARR_SLICE },
    Builtin { "selectattr", B_ARR_SELECTATTR }, Builtin { "select", B_ARR_SELECT },
    Builtin { "rejectattr", B_ARR_REJECTATTR }, Builtin { "reject", B_ARR_REJECT }, Builtin { "sum", B_ARR_SUM },
    Builtin { "join", B_ARR_JOIN }, Builtin { "string", B_ARR_STRING }, Builtin { "tojson", B_TOJSON },
    Builtin { "map", B_ARR_MAP }, Builtin { "append", B_ARR_APPEND }, Builtin { "pop", B_ARR_POP },
    Builtin { "sort", B_ARR_SORT }, Builtin { "reverse", B_ARR_REVERSE }, Builtin { "min", B_ARR_MIN },
    Builtin { "max", B_ARR_MAX }, Builtin { "unique", B_ARR_UNIQUE },
];

// no default: it got in gpt-oss's way
let OBJECT_METHODS: Builtin[10] = [
    Builtin { "get", B_OBJ_GET }, Builtin { "keys", B_OBJ_KEYS }, Builtin { "list", B_OBJ_KEYS },
    Builtin { "values", B_OBJ_VALUES }, Builtin { "items", B_OBJ_ITEMS }, Builtin { "tojson", B_TOJSON },
    Builtin { "string", B_OBJ_STRING }, Builtin { "length", B_OBJ_LENGTH }, Builtin { "dictsort", B_OBJ_DICTSORT },
    Builtin { "join", B_OBJ_JOIN },
];

let NONE_METHODS: Builtin[11] = [
    Builtin { "default", B_DEFAULT }, Builtin { "tojson", B_TOJSON }, Builtin { "string", B_NONE_STRING },
    Builtin { "safe", B_NONE_STRING }, Builtin { "items", B_EMPTY_ARRAY }, Builtin { "map", B_EMPTY_ARRAY },
    Builtin { "reject", B_EMPTY_ARRAY }, Builtin { "rejectattr", B_EMPTY_ARRAY },
    Builtin { "select", B_EMPTY_ARRAY }, Builtin { "selectattr", B_EMPTY_ARRAY }, Builtin { "unique", B_EMPTY_ARRAY },
];

let UNDEFINED_METHODS: Builtin[28] = [
    Builtin { "default", B_DEFAULT }, Builtin { "capitalize", B_EMPTY_STRING_NOARGS },
    Builtin { "first", B_EMPTY_UNDEF }, Builtin { "items", B_EMPTY_ARRAY }, Builtin { "join", B_UNDEF_JOIN },
    Builtin { "last", B_EMPTY_UNDEF }, Builtin { "length", B_EMPTY_INT }, Builtin { "list", B_EMPTY_ARRAY },
    Builtin { "lower", B_EMPTY_STRING_NOARGS }, Builtin { "map", B_EMPTY_ARRAY }, Builtin { "max", B_EMPTY_UNDEF },
    Builtin { "min", B_EMPTY_UNDEF }, Builtin { "reject", B_EMPTY_ARRAY }, Builtin { "rejectattr", B_EMPTY_ARRAY },
    Builtin { "replace", B_EMPTY_STRING }, Builtin { "reverse", B_EMPTY_ARRAY }, Builtin { "safe", B_EMPTY_STRING },
    Builtin { "select", B_EMPTY_ARRAY }, Builtin { "selectattr", B_EMPTY_ARRAY }, Builtin { "sort", B_EMPTY_ARRAY },
    Builtin { "string", B_EMPTY_STRING }, Builtin { "strip", B_UNDEF_STRIP }, Builtin { "sum", B_EMPTY_INT },
    Builtin { "title", B_EMPTY_STRING_NOARGS }, Builtin { "truncate", B_EMPTY_STRING },
    Builtin { "unique", B_EMPTY_ARRAY }, Builtin { "upper", B_EMPTY_STRING_NOARGS },
    Builtin { "wordcount", B_EMPTY_INT },
];

fn lookup(table: const Builtin[:], name: const u8[:]) -> i64 {
    for b in table { if b.name == name { return b.id; } }
    return -1;
}

fn global_builtin(name: const u8[:]) -> i64 { lookup(GLOBALS[..], name) }

// test_is_<name>
fn test_builtin(name: const u8[:]) -> i64 {
    var full: u8[>..] = [];
    full.append("test_is_");
    full.append(name);
    return lookup(GLOBALS[..], full);
}

// The method name of v, or -1. A function or keyword argument has none.
fn type_builtin(v: i64, name: const u8[:]) -> i64 {
    return match kind(v) {
        Int => lookup(INT_METHODS[..], name),
        Float => lookup(FLOAT_METHODS[..], name),
        String => lookup(STRING_METHODS[..], name),
        Bool => lookup(BOOL_METHODS[..], name),
        Array, Tuple => lookup(ARRAY_METHODS[..], name),
        Object => if vals[v].builtins { lookup(OBJECT_METHODS[..], name) } else { -1 },
        None => lookup(NONE_METHODS[..], name),
        Undef => lookup(UNDEFINED_METHODS[..], name),
        Func => -1,    // no attributes: func.foo and func['foo'] are undefined
        Kwarg => { fail(str(tname(v), " has no builtins")); -1 },
    };
}

// input's method name bound to input; undefined when it has none and
// undef_on_missing, an error otherwise.
fn try_builtin_func(c: Ctx, name: const u8[:], input: i64, undef_on_missing: bool) -> i64 {
    if stats {
        mark_used(input, false, 0);
        if name == "selectattr" { vals[input].ops |= OP_SELECTATTR; }
    }
    let id = type_builtin(input, name);
    if id >= 0 { return mk_func(name, id, input); }
    if undef_on_missing { return mk_undef_hint(name); }
    fail(str("Unknown (built-in) filter '", name, "' for type ", tname(input)));
    return -1;
}

// input | name(args).
recursive fn apply_filter_by_name(c: Ctx, filter: const u8[:], input: i64, a: Args) -> i64 {
    let name = if filter == "count" { "length" } else if filter == "d" { "default" }
               else if filter == "e" { "escape" } else if filter == "trim" { "strip" } else { filter };
    var inp = input;
    // the string filters take anything, as its text
    if kind(inp) != ValKind.Undef && kind(inp) != ValKind.String &&
       (name == "capitalize" || name == "lower" || name == "replace" || name == "strip" ||
        name == "title" || name == "upper" || name == "wordcount") {
        inp = copy_string(as_string(inp));
    }
    let f = try_builtin_func(c, name, inp, false);
    return invoke(f, a);
}

// A new string value with the parts of s.
fn copy_string(s: i64) -> i64 {
    let first = parts.len;
    push_parts(s);
    return mk_parts(first);
}

//
// arguments
//

fn fname(a: Args) -> const u8[:] { if a.name >= 0 { sbytes(a.name) } else { "" } }

fn get_pos(a: Args, k: i64) -> i64 {
    if a.n > k { return arg(a, k); }
    fail(str("Function '", fname(a), "' expected at least ", k + 1, " arguments, got ", a.n));
    return -1;
}

fn get_pos_or(a: Args, k: i64, d: i64) -> i64 { if a.n > k { arg(a, k) } else { d } }

fn get_kwarg(a: Args, key: const u8[:], d: i64) -> i64 {
    for k in a.n {
        let v = arg(a, k);
        if kind(v) == ValKind.Kwarg && sbytes(vals[v].a) == key { return vals[v].b; }
    }
    return d;
}

// The keyword argument key, or else the positional one at pos (if it is not
// a keyword argument), or undefined.
fn get_kwarg_or_pos(a: Args, key: const u8[:], pos: i64) -> i64 {
    let v = get_kwarg(a, key, -1);
    if v >= 0 && kind(v) != ValKind.Undef { return v; }
    if pos < a.n && kind(arg(a, pos)) != ValKind.Kwarg { return arg(a, pos); }
    return if v >= 0 { v } else { mk_undef() };
}

// Fails on a keyword argument other than the names given.
fn ensure_kwargs(a: Args, n1: const u8[:], n2: const u8[:]) {
    for k in a.n {
        let v = arg(a, k);
        if kind(v) != ValKind.Kwarg { continue; }
        let key = sbytes(vals[v].a);
        if key != n1 && key != n2 {
            fail(str("Function '", fname(a), "' got an unexpected keyword argument '", key, "'"));
        }
    }
}

fn ensure_count(a: Args, lo: i64, hi: i64) {
    if a.n < lo || a.n > hi {
        fail(str("Function '", fname(a), "' expected between ", lo, " and ", hi, " arguments, got ", a.n));
    }
}

// The C++ type name of a value class, as typeid gives it.
fn class_name(w: u8) -> const u8[:] {
    return match w {
        'S' => "St10shared_ptrIN5jinja14value_string_tEE",
        'I' => "St10shared_ptrIN5jinja11value_int_tEE",
        'F' => "St10shared_ptrIN5jinja13value_float_tEE",
        'B' => "St10shared_ptrIN5jinja12value_bool_tEE",
        'A' => "St10shared_ptrIN5jinja13value_array_tEE",
        _ => "St10shared_ptrIN5jinja14value_object_tEE",
    };
}

// Whether v is of class w: S string, I int, F float, B bool, A array (or
// tuple), O object.
fn is_class(v: i64, w: u8) -> bool {
    let k = kind(v);
    return match w {
        'S' => k == ValKind.String, 'I' => k == ValKind.Int, 'F' => k == ValKind.Float, 'B' => k == ValKind.Bool,
        'A' => k == ValKind.Array || k == ValKind.Tuple, _ => k == ValKind.Object,
    };
}

fn ensure_val(a: Args, v: i64, w: u8) {
    if !is_class(v, w) {
        fail(str("Function '", fname(a), "' expected value of type ", class_name(w), ", got ", tname(v)));
    }
}

// The first `required` arguments there must be, of the classes in w.
fn ensure_vals(a: Args, w: const u8[:], required: i64) {
    ensure_count(a, required, 999);
    for k in required { if a.n > k { ensure_val(a, arg(a, k), w[k]); } }
}

//
// calling a builtin
//

recursive fn call_builtin(id: i64, a: Args) -> i64 {
    if id >= B_TEST_BOOLEAN && id <= B_TEST_FILTER { return call_test(id, a); }
    if id == B_ARR_SELECTATTR || id == B_ARR_SELECT || id == B_ARR_REJECTATTR || id == B_ARR_REJECT {
        return select_or_reject(a, id == B_ARR_REJECTATTR || id == B_ARR_REJECT, id == B_ARR_SELECTATTR || id == B_ARR_REJECTATTR);
    }
    if id == B_ARR_MAP { return array_map(a); }
    if id == B_ARR_SORT { return array_sort(a); }
    if id == B_ARR_UNIQUE || id == B_ARR_MIN || id == B_ARR_MAX { return array_pick(id, a); }
    if id == B_OBJ_DICTSORT { return object_dictsort(a); }
    if id >= B_STR_UPPER && id <= B_STR_JOIN { return call_string(id, a); }
    if id >= B_TTS_NORM_SCAN && id <= B_TTS_G2P { return call_tts(id, a); }
    return call_other(id, a);
}

fn call_other(id: i64, a: Args) -> i64 {
    if id == B_RAISE_EXCEPTION {
        ensure_vals(a, "S", 1);
        fail(str("Jinja Exception: ", sbytes(arg(a, 0))));
    }
    if id == B_DICT { return to_object(a); }
    if id == B_NAMESPACE {
        // unlike a dict, a namespace has no methods: ns.items is the attribute
        let o = to_object(a);
        vals[o].builtins = false;
        return o;
    }
    if id == B_STRFTIME_NOW {
        ensure_vals(a, "S", 1);
        var buf: u8[100] = [0; 100];
        let n = number::c_strftime(buf[..], sbytes(arg(a, 0)), now);
        if n == 0 { fail("strftime_now: failed to format time"); }
        return mk_str(buf[..n], 0);
    }
    if id == B_RANGE { return range(a); }
    if id == B_TOJSON { return tojson(a); }
    if id == B_DEFAULT {
        ensure_count(a, 2, 3);
        let check_bool = truthy(get_kwarg_or_pos(a, "boolean", 2));
        let v = get_pos(a, 0);
        let no_value = if check_bool { !truthy(v) } else { is_null(v) };
        return if no_value { get_pos(a, 1) } else { v };
    }
    if id == B_EMPTY_ARRAY { return mk_array(); }
    if id == B_EMPTY_STRING { return mk_empty(); }
    if id == B_EMPTY_STRING_NOARGS {
        ensure_kwargs(a, "", "");
        ensure_count(a, 1, 1);
        return mk_empty();
    }
    if id == B_EMPTY_INT { return mk_int(0); }
    if id == B_EMPTY_UNDEF { return mk_undef(); }
    if id == B_UNDEF_JOIN {
        ensure_kwargs(a, "d", "attribute");
        ensure_count(a, 1, 3);
        return mk_empty();
    }
    if id == B_UNDEF_STRIP {
        ensure_kwargs(a, "chars", "");
        ensure_count(a, 1, 2);
        return mk_empty();
    }
    if id == B_NONE_STRING { return mk_str("None", 0); }
    if id == B_INT_ABS { ensure_vals(a, "I", 1); return mk_int(abs(vals[arg(a, 0)].i)); }
    if id == B_INT_INT { ensure_vals(a, "I", 1); return mk_int(vals[arg(a, 0)].i); }
    if id == B_INT_FLOAT { ensure_vals(a, "I", 1); return mk_float(vals[arg(a, 0)].i); }
    if id == B_FLOAT_ABS {
        ensure_vals(a, "F", 1);
        let v = vals[arg(a, 0)].f;
        return mk_float(if v < 0.0 { -v } else { v });
    }
    if id == B_FLOAT_INT { ensure_vals(a, "F", 1); return mk_int(float_to_int(vals[arg(a, 0)].f)); }
    if id == B_FLOAT_FLOAT { ensure_vals(a, "F", 1); return mk_float(vals[arg(a, 0)].f); }
    if id == B_FLOAT_STRING {
        ensure_vals(a, "F", 1);
        var out: u8[>..] = [];
        number::float_repr(out, vals[arg(a, 0)].f);
        return mk_str(out, 0);
    }
    if id == B_BOOL_INT { ensure_vals(a, "B", 1); return mk_int(vals[arg(a, 0)].i); }
    if id == B_BOOL_FLOAT { ensure_vals(a, "B", 1); return mk_float(vals[arg(a, 0)].i); }
    if id == B_BOOL_STRING { ensure_vals(a, "B", 1); return mk_str(if vals[arg(a, 0)].i != 0 { "True" } else { "False" }, 0); }
    if id == B_ARR_LIST {
        ensure_vals(a, "A", 1);
        let v = arg(a, 0);
        return mk_array_of(ValKind.Array, vals[v].a, vals[v].n);
    }
    if id == B_ARR_FIRST || id == B_ARR_LAST {
        ensure_vals(a, "A", 1);
        let v = arg(a, 0);
        if arr_len(v) == 0 { return mk_undef(); }
        return arr_at(v, if id == B_ARR_FIRST { 0 } else { arr_len(v) - 1 });
    }
    if id == B_ARR_LENGTH { ensure_vals(a, "A", 1); return mk_int(arr_len(arg(a, 0))); }
    if id == B_ARR_SLICE { return array_slice(a); }
    if id == B_ARR_SUM { return array_sum(a); }
    if id == B_ARR_JOIN { return array_join(a); }
    if id == B_ARR_STRING || id == B_OBJ_STRING {
        ensure_vals(a, if id == B_ARR_STRING { "A" } else { "O" }, 1);
        if stats { mark_used(arg(a, 0), true, 0); }
        return copy_string(as_string(arg(a, 0)));
    }
    if id == B_ARR_APPEND {
        ensure_count(a, 2, 999);
        let v = get_pos(a, 0);
        if !is_array(v) { fail("append: first argument must be an array"); }
        if kind(v) == ValKind.Tuple { fail("Attempting to modify immutable type"); }
        arr_push(v, get_pos(a, 1));
        return v;
    }
    if id == B_ARR_POP {
        ensure_count(a, 1, 2);
        ensure_vals(a, "AI", 1);
        let v = arg(a, 0);
        var index = if a.n == 2 { as_int(arg(a, 1)) } else { -1 };
        if kind(v) == ValKind.Tuple { fail("Attempting to modify immutable type"); }
        let len = arr_len(v);
        if index < 0 { index += len; }
        if index < 0 || index >= len { fail(str("Index ", index, " out of bounds for array of size ", len)); }
        let r = arr_at(v, index);
        let x = vals[v];
        for k in index..len - 1 { items[x.a + k] = items[x.a + k + 1]; }
        vals[v].n = len - 1;
        return r;
    }
    if id == B_ARR_REVERSE {
        ensure_vals(a, "A", 1);
        let v = arg(a, 0);
        let r = new_val(Val { kind: kind(v), .. });
        for k in arr_len(v) { arr_push(r, arr_at(v, arr_len(v) - 1 - k)); }
        return r;
    }
    if id == B_OBJ_GET {
        ensure_count(a, 2, 3);
        let o = arg(a, 0);
        if kind(o) != ValKind.Object { fail("get: first argument must be an object"); }
        if kind(arg(a, 1)) != ValKind.String { fail("get: second argument must be a string (key)"); }
        let d = if a.n == 3 { arg(a, 2) } else { mk_none() };
        let v = obj_get(o, arg(a, 1));
        return if v >= 0 { v } else { d };
    }
    if id == B_OBJ_KEYS || id == B_OBJ_VALUES || id == B_OBJ_ITEMS {
        ensure_vals(a, "O", 1);
        let o = arg(a, 0);
        let r = mk_array();
        for k in obj_len(o) {
            if id == B_OBJ_KEYS { arr_push(r, obj_key(o, k)); }
            else if id == B_OBJ_VALUES { arr_push(r, obj_value(o, k)); }
            else {
                let t = mk_tuple();
                arr_push(t, obj_key(o, k));
                arr_push(t, obj_value(o, k));
                arr_push(r, t);
            }
        }
        return r;
    }
    if id == B_OBJ_LENGTH { ensure_vals(a, "O", 1); return mk_int(obj_len(arg(a, 0))); }
    if id == B_OBJ_JOIN { not_implemented("object join not implemented"); }
    fail("unknown builtin");
    return -1;
}

fn call_test(id: i64, a: Args) -> i64 {
    if id == B_TEST_ODD || id == B_TEST_EVEN {
        ensure_vals(a, "I", 1);
        let odd = vals[arg(a, 0)].i % 2 != 0;
        return mk_bool(if id == B_TEST_ODD { odd } else { !odd });
    }
    if id == B_TEST_DIVISIBLEBY {
        ensure_vals(a, "II", 2);
        let x = vals[arg(a, 0)].i;
        let y = vals[arg(a, 1)].i;
        if y == 0 { fail("divisibleby: division by zero"); }
        // INT64_MIN % -1 overflows
        return mk_bool(y == -1 || x % y == 0);
    }
    if id == B_TEST_LOWER || id == B_TEST_UPPER {
        ensure_vals(a, "S", 1);
        let v = vals[arg(a, 0)];
        for k in v.n {
            for c in part_bytes(parts[v.a + k]) {
                if id == B_TEST_LOWER && c >= 'A' && c <= 'Z' { return mk_bool(false); }
                if id == B_TEST_UPPER && c >= 'a' && c <= 'z' { return mk_bool(false); }
            }
        }
        return mk_bool(true);
    }
    if id >= B_TEST_EQ && id <= B_TEST_NE {
        ensure_count(a, 2, 2);
        let op = match id { B_TEST_EQ => Cmp.Eq, B_TEST_GE => Cmp.Ge, B_TEST_GT => Cmp.Gt, B_TEST_LT => Cmp.Lt, _ => Cmp.Ne };
        return mk_bool(compare(arg(a, 0), arg(a, 1), op));
    }
    if id == B_TEST_IN {
        ensure_count(a, 2, 999);
        return mk_bool(test_is_in(arg(a, 0), arg(a, 1)));
    }
    if id == B_TEST_TEST {
        ensure_vals(a, "S", 1);
        return mk_bool(test_builtin(sbytes(arg(a, 0))) >= 0);
    }
    if id == B_TEST_SAMEAS {
        // whether a and b are the same object (Python caches small ints)
        ensure_count(a, 2, 999);
        let x = arg(a, 0);
        let y = arg(a, 1);
        let kx = kind(x);
        let ky = kind(y);
        var res = false;
        if kx != ValKind.Undef && ky != ValKind.Undef {
            if kx == ValKind.None && ky == ValKind.None { res = true; }
            else if kx == ValKind.Bool && ky == ValKind.Bool { res = vals[x].i == vals[y].i; }
            else if kx == ValKind.Int && ky == ValKind.Int { res = vals[x].i >= -5 && vals[x].i <= 256 && vals[x].i == vals[y].i; }
            else { res = x == y; }
        }
        return mk_bool(res);
    }
    if id == B_TEST_ESCAPED { not_implemented("escaped test not implemented"); }
    if id == B_TEST_FILTER { not_implemented("filter test not implemented"); }
    ensure_count(a, 1, 999);
    let v = get_pos(a, 0);
    let k = kind(v);
    let r = match id {
        B_TEST_BOOLEAN => k == ValKind.Bool,
        B_TEST_CALLABLE => k == ValKind.Func,
        B_TEST_FALSE => k == ValKind.Bool && vals[v].i == 0,
        B_TEST_TRUE => k == ValKind.Bool && vals[v].i != 0,
        B_TEST_STRING => k == ValKind.String,
        B_TEST_INTEGER => k == ValKind.Int,
        B_TEST_FLOAT => k == ValKind.Float,
        B_TEST_NUMBER => k == ValKind.Int || k == ValKind.Float,
        B_TEST_ITERABLE => k == ValKind.Object || k == ValKind.Array || k == ValKind.Tuple || k == ValKind.String || k == ValKind.Undef,
        B_TEST_MAPPING => k == ValKind.Object,
        B_TEST_NONE => k == ValKind.None,
        B_TEST_DEFINED => k != ValKind.Undef,
        _ => k == ValKind.Undef,
    };
    return mk_bool(r);
}

// needle in haystack (test_is_in).
fn test_is_in(needle: i64, haystack: i64) -> bool {
    let k = kind(haystack);
    match k {
        Undef => { return false; },
        Array, Tuple => {
            for i in arr_len(haystack) { if equiv(needle, arr_at(haystack, i)) { return true; } }
            return false;
        },
        String => {
            if kind(needle) != ValKind.String {
                fail(str("'in' test expects args[1] as string when args[0] is string, got args[1] as ", tname(needle)));
            }
            return find(sbytes(haystack), sbytes(needle)) >= 0;
        },
        Object => { return obj_find(haystack, needle) >= 0; },
        _ => {},
    }
    fail(str("'in' test expects iterable as first argument, got ", tname(haystack)));
    return false;
}

enum Cmp { Eq, Ge, Gt, Lt, Ne }

// value_compare: numbers as floats, strings (and a string with a number) by
// their text, bools for equality only; any other pair is equal as == says,
// and not ordered.
fn compare(a: i64, b: i64, op: Cmp) -> bool {
    let ka = kind(a);
    let kb = kind(b);
    let na = ka == ValKind.Int || ka == ValKind.Float;
    let nb = kb == ValKind.Int || kb == ValKind.Float;
    if na && nb {
        let x = vals[a].f;
        let y = vals[b].f;
        return match op { Eq => x == y, Ge => x >= y, Gt => x > y, Lt => x < y, _ => x != y };
    }
    if (kb == ValKind.String && na) || (ka == ValKind.String && nb) || (ka == ValKind.String && kb == ValKind.String) {
        let c = cmp_bytes(sbytes(as_string(a)), sbytes(as_string(b)));
        return match op { Eq => c == 0, Ge => c >= 0, Gt => c > 0, Lt => c < 0, _ => c != 0 };
    }
    if ka == ValKind.Bool && kb == ValKind.Bool {
        if op == Cmp.Eq { return vals[a].i == vals[b].i; }
        if op == Cmp.Ne { return vals[a].i != vals[b].i; }
        fail("Unsupported comparison operator for bool type");
    }
    // any other pair: equality follows == and !=, ordering is not defined
    if op == Cmp.Eq { return equiv(a, b); }
    if op == Cmp.Ne { return !equiv(a, b); }
    return false;
}

// std::string's compare: bytes as unsigned, then length.
fn cmp_bytes(x: const u8[:], y: const u8[:]) -> i64 {
    for i in min(x.len, y.len) {
        if x[i] != y[i] { return if x[i] < y[i] { -1 } else { 1 }; }
    }
    return if x.len < y.len { -1 } else if x.len > y.len { 1 } else { 0 };
}

// val[attr] for an array or object (an attribute of digits indexes an
// array), or d.
fn get_attribute(val: i64, attr: i64, d: i64) -> i64 {
    if kind(attr) == ValKind.Undef { return d; }
    let k = kind(val);
    if k == ValKind.Array || k == ValKind.Tuple {
        var idx = attr;
        if kind(attr) == ValKind.String {
            let s = sbytes(attr);
            var digits = s.len > 0;
            for c in s { if c < '0' || c > '9' { digits = false; } }
            if digits {
                let v, ok = parse_int(s);
                idx = if ok { mk_int(v) } else { mk_undef() };
            }
        }
        let ik = kind(idx);
        if ik != ValKind.Int && ik != ValKind.Bool { return d; }
        var i = vals[idx].i;
        let len = arr_len(val);
        if i < 0 { i += len; }
        if i < 0 || i >= len { return d; }
        return arr_at(val, i);
    }
    if k == ValKind.Object {
        let v = obj_get(val, attr);
        return if v >= 0 { v } else { d };
    }
    return d;
}

// dict() and namespace(): from pairs, an object, keyword arguments.
fn to_object(a: Args) -> i64 {
    let out = mk_object();
    let iter = get_pos_or(a, 0, -1);
    var iter_first = false;
    if iter >= 0 && is_array(iter) {
        iter_first = true;
        for i in arr_len(iter) {
            let it = arr_at(iter, i);
            if is_array(it) && arr_len(it) == 2 {
                obj_set(out, arr_at(it, 0), arr_at(it, 1));
            } else {
                fail(str("namespace/dict() iterable argument must consist of tuples, not ", tname(it)));
            }
        }
    } else if iter >= 0 && kind(iter) == ValKind.Object {
        iter_first = true;
        for i in obj_len(iter) { obj_set(out, obj_key(iter, i), obj_value(iter, i)); }
    }
    for k in a.n {
        let v = arg(a, k);
        if kind(v) == ValKind.Kwarg {
            obj_set(out, vals[v].a, vals[v].b);
        } else if !iter_first {
            fail(str("namespace/dict() arguments must be kwargs, dict and/or iterable of tuples, not ", tname(v)));
        }
        iter_first = false;
    }
    return out;
}

fn range(a: Args) -> i64 {
    ensure_count(a, 1, 3);
    ensure_vals(a, "III", 1);
    var start = 0;
    var stop = 0;
    var step = 1;
    if a.n == 1 {
        stop = as_int(arg(a, 0));
    } else {
        start = as_int(arg(a, 0));
        stop = as_int(arg(a, 1));
        if a.n == 3 { step = as_int(arg(a, 2)); }
    }
    if step == 0 { fail("range() step argument must not be zero"); }
    let out = mk_array();
    var i = start;
    if step > 0 { while i < stop { arr_push(out, mk_int(i)); i += step; } }
    else { while i > stop { arr_push(out, mk_int(i)); i += step; } }
    return out;
}

fn tojson(a: Args) -> i64 {
    ensure_count(a, 1, 5);
    let ascii = get_kwarg_or_pos(a, "ensure_ascii", 1);
    let indent_v = get_kwarg_or_pos(a, "indent", 2);
    let seps = get_kwarg_or_pos(a, "separators", 3);
    let sort = get_kwarg_or_pos(a, "sort_keys", 4);
    if stats { mark_used(get_pos(a, 0), true, 0); }
    let indent = if kind(indent_v) == ValKind.Int { vals[indent_v].i } else { -1 };
    let ensure_ascii = truthy(ascii);
    var item_sep: u8[>..] = [];
    var key_sep: u8[>..] = [];
    let ns = if is_array(seps) { arr_len(seps) } else { 0 };
    if ns > 0 { item_sep.append(sbytes(as_string(arr_at(seps, 0)))); } else { item_sep.append(if indent < 0 { ", " } else { "," }); }
    if ns > 1 { key_sep.append(sbytes(as_string(arr_at(seps, 1)))); } else { key_sep.append(": "); }
    var out: u8[>..] = [];
    to_json(out, get_pos(a, 0), 0, indent, item_sep, key_sep, truthy(sort));
    var res = -1;
    if ensure_ascii {
        var esc: u8[>..] = [];
        ensure_ascii_json(esc, out);
        res = mk_str(esc, 0);
    } else {
        res = mk_str(out, 0);
    }
    var mark: u32 = 0xFFFFFFFF;
    var has_string = false;
    common_string_mark(get_pos(a, 0), mark, has_string, false, 0);
    // a separator of any type is written into the result, so input text nested in it counts too
    for i in min(ns, 2) { common_string_mark(arr_at(seps, i), mark, has_string, true, 0); }
    if has_string && mark != 0 { parts[vals[res].a].mark = mark_normalize(mark); }
    return res;
}

// Unmarked text is structure and is skipped; text with any input part
// counts like any other string (add_input_text_mark).
fn add_input_text_mark(s: i64, mark: u32&, has_string: bool&) {
    let v = vals[s];
    var any = false;
    for k in v.n { if parts[v.a + k].mark != 0 { any = true; } }
    if any {
        has_string = true;
        mark &= common_mark(s);
    }
}

// Many-to-one: only the bits common to every string inside v kept in mark;
// numbers and other scalars carry no text. With input_only, unmarked
// strings are structure and are skipped, as object keys are
// (common_string_mark).
recursive fn common_string_mark(v: i64, mark: u32&, has_string: bool&, input_only: bool, depth: i64) {
    fn nested() { if depth >= LIMIT { fail_plain(str("value is nested more than ", LIMIT, " levels deep")); } }
    match kind(v) {
        String => {
            if input_only {
                add_input_text_mark(v, mark, has_string);
            } else {
                has_string = true;
                mark &= common_mark(v);
            }
        },
        Array, Tuple => {
            nested();
            for j in arr_len(v) { common_string_mark(arr_at(v, j), mark, has_string, input_only, depth + 1); }
        },
        Object => {
            nested();
            for j in obj_len(v) {
                let key = obj_key(v, j);
                if kind(key) == ValKind.String { add_input_text_mark(key, mark, has_string); }
                common_string_mark(obj_value(v, j), mark, has_string, input_only, depth + 1);
            }
        },
        _ => {},
    }
}

// The non-ASCII characters in the strings of JSON s as \u escapes, the
// rest as it is (json_ensure_ascii_preserving_format).
fn ensure_ascii_json(out: u8[>..]&, s: const u8[:]) {
    var in_string = false;
    var escaped = false;
    var pos = 0;
    while pos < s.len {
        let c = s[pos];
        if !in_string {
            out.push(c);
            if c == '"' { in_string = true; }
            pos++;
            continue;
        }
        if escaped { out.push(c); escaped = false; pos++; continue; }
        if c == '\\' { out.push(c); escaped = true; pos++; continue; }
        if c == '"' { out.push(c); in_string = false; pos++; continue; }
        if c < 0x80 { out.push(c); pos++; continue; }
        let cp, n = utf8::decode(s, pos);
        if n == 0 { out.append("\\ufffd"); pos++; continue; }
        if cp <= 0xFFFF {
            u16_escape(out, cp);
        } else {
            let v = cp - 0x10000;
            u16_escape(out, 0xD800 + ((v >> 10) & 0x3FF));
            u16_escape(out, 0xDC00 + (v & 0x3FF));
        }
        pos += n;
    }
}

fn u16_escape(out: u8[>..]&, v: i64) {
    out.append("\\u");
    for i in 4 { out.push("0123456789abcdef"[(v >> (12 - 4 * i)) & 15]); }
}

// select, reject, selectattr, rejectattr.
recursive fn select_or_reject(a: Args, reject: bool, attr: bool) -> i64 {
    let test_pos = if attr { 2 } else { 1 };
    ensure_count(a, test_pos, 999);
    ensure_val(a, get_pos(a, 0), 'A');
    var name = -1;
    if attr {
        name = get_pos(a, 1);
        ensure_val(a, name, 'S');
    }
    var test = -1;
    if a.n > test_pos {
        ensure_val(a, arg(a, test_pos), 'S');
        test = test_builtin(sbytes(arg(a, test_pos)));
        if test < 0 { fail(str(fname(a), ": unknown test '", sbytes(arg(a, test_pos)), "'")); }
    }
    let arr = arg(a, 0);
    let out = mk_array();
    let undef = mk_undef();
    for i in arr_len(arr) {
        let item = arr_at(arr, i);
        let v = if attr { get_attribute(item, name, undef) } else { item };
        var selected = false;
        if test < 0 {
            selected = truthy(v);
        } else {
            let mark = argstack.len;
            argstack.push(v);
            for k in test_pos + 1..a.n { argstack.push(arg(a, k)); }
            let r = call_builtin(test, Args { ctx: a.ctx, at: mark, n: argstack.len - mark });
            argstack.resize(mark);
            selected = truthy(r);
        }
        if reject { selected = !selected; }
        if selected { arr_push(out, item); }
    }
    return out;
}

// map('filter', args...) or map(attribute='name', default=d).
recursive fn array_map(a: Args) -> i64 {
    ensure_count(a, 2, 999);
    let v = arg(a, 0);
    if !is_array(v) { fail("map: first argument must be an array"); }
    let out = new_val(Val { kind: kind(v), .. });
    if kind(arg(a, 1)) != ValKind.Kwarg {
        let filter = arg(a, 1);
        if kind(filter) != ValKind.String { fail("map: filter name must be a string"); }
        let fargs = Args { ctx: a.ctx, at: a.at + 2, n: a.n - 2 };
        for i in arr_len(v) {
            let r = apply_filter_by_name(a.ctx, sbytes(filter), arr_at(v, i), fargs);
            arr_push(out, r);
        }
        return out;
    }
    let attribute = get_kwarg_or_pos(a, "attribute", 1);
    let d = get_kwarg(a, "default", mk_undef());
    for i in arr_len(v) { arr_push(out, get_attribute(arr_at(v, i), attribute, d)); }
    return out;
}

// sort(reverse=false, case_sensitive=false, attribute=none), by std_sort.
recursive fn array_sort(a: Args) -> i64 {
    ensure_count(a, 1, 4);
    let v = get_pos(a, 0);
    if !is_array(v) { fail("sort: first argument must be an array"); }
    let reverse = truthy(get_kwarg_or_pos(a, "reverse", 1));
    get_kwarg_or_pos(a, "case_sensitive", 2);
    let attribute = get_kwarg_or_pos(a, "attribute", 3);
    let op = if reverse { Cmp.Gt } else { Cmp.Lt };
    let out = new_val(Val { kind: kind(v), .. });
    for i in arr_len(v) { arr_push(out, arr_at(v, i)); }
    let undef = mk_undef();
    let by_attribute = kind(attribute) != ValKind.Undef;
    std_sort(vals[out].a, vals[out].a + vals[out].n) { x, y =>
        let kx = if by_attribute { get_attribute(x, attribute, undef) } else { x };
        let ky = if by_attribute { get_attribute(y, attribute, undef) } else { y };
        compare(kx, ky, op)
    };
    return out;
}

//
// std::sort as libstdc++ does it, over items[first..last] with less(x, y) on
// their values: an introsort (the median of three as the pivot, a heap sort
// once 2 log2(n) levels are used up) left in runs of at most 16, then an
// insertion sort. The order it leaves equal elements in is llama.cpp's.
//

fn floor_log2(n: i64) -> i64 {
    var k = 0;
    var x = n;
    while x > 1 { x >>= 1; k++; }
    return k;
}

fn std_swap(i: i64, j: i64) {
    let t = items[i];
    items[i] = items[j];
    items[j] = t;
}

recursive fn std_sort<F>(first: i64, last: i64) {
    guard last - first > 1 else { return; }
    std_introsort_loop(first, last, 2 * floor_log2(last - first), F);
    // __final_insertion_sort
    if last - first > 16 {
        std_insertion_sort(first, first + 16, F);
        for i in first + 16..last { std_linear_insert(i, F); }
    } else {
        std_insertion_sort(first, last, F);
    }
}

recursive fn std_introsort_loop<F>(first: i64, last0: i64, depth0: i64) {
    var last = last0;
    var depth = depth0;
    while last - first > 16 {
        if depth == 0 {
            std_heap_sort(first, last, F);
            return;
        }
        depth--;
        // __unguarded_partition_pivot
        let mid = first + (last - first) / 2;
        std_median_to_first(first, first + 1, mid, last - 1, F);
        let cut = std_unguarded_partition(first + 1, last, first, F);
        std_introsort_loop(cut, last, depth, F);
        last = cut;
    }
}

recursive fn std_median_to_first<F>(result: i64, a: i64, b: i64, c: i64) {
    if F(items[a], items[b]) {
        if F(items[b], items[c]) { std_swap(result, b); }
        else if F(items[a], items[c]) { std_swap(result, c); }
        else { std_swap(result, a); }
    } else if F(items[a], items[c]) { std_swap(result, a); }
    else if F(items[b], items[c]) { std_swap(result, c); }
    else { std_swap(result, b); }
}

recursive fn std_unguarded_partition<F>(first0: i64, last0: i64, pivot: i64) -> i64 {
    var first = first0;
    var last = last0;
    loop {
        while F(items[first], items[pivot]) { first++; }
        last--;
        while F(items[pivot], items[last]) { last--; }
        if !(first < last) { return first; }
        std_swap(first, last);
        first++;
    }
}

recursive fn std_insertion_sort<F>(first: i64, last: i64) {
    guard first != last else { return; }
    for i in first + 1..last {
        if F(items[i], items[first]) {
            let v = items[i];
            var j = i;
            while j > first { items[j] = items[j - 1]; j--; }
            items[first] = v;
        } else {
            std_linear_insert(i, F);
        }
    }
}

// __unguarded_linear_insert
recursive fn std_linear_insert<F>(at: i64) {
    let v = items[at];
    var last = at;
    var next = at - 1;
    while F(v, items[next]) {
        items[last] = items[next];
        last = next;
        next--;
    }
    items[last] = v;
}

// __partial_sort(first, last, last): make_heap, then sort_heap
recursive fn std_heap_sort<F>(first: i64, last: i64) {
    let len = last - first;
    if len >= 2 {
        var parent = (len - 2) / 2;
        loop {
            let v = items[first + parent];
            std_adjust_heap(first, parent, len, v, F);
            if parent == 0 { break; }
            parent--;
        }
    }
    var end = last;
    while end - first > 1 {
        end--;
        let v = items[end];
        items[end] = items[first];
        std_adjust_heap(first, 0, end - first, v, F);
    }
}

recursive fn std_adjust_heap<F>(first: i64, hole0: i64, len: i64, v: i64) {
    let top = hole0;
    var hole = hole0;
    var child = hole0;
    while child < (len - 1) / 2 {
        child = 2 * (child + 1);
        if F(items[first + child], items[first + child - 1]) { child--; }
        items[first + hole] = items[first + child];
        hole = child;
    }
    if len & 1 == 0 && child == (len - 2) / 2 {
        child = 2 * (child + 1);
        items[first + hole] = items[first + child - 1];
        hole = child - 1;
    }
    // __push_heap
    var parent = (hole - 1) / 2;
    while hole > top && F(items[first + parent], v) {
        items[first + hole] = items[first + parent];
        hole = parent;
        parent = (hole - 1) / 2;
    }
    items[first + hole] = v;
}

// unique, min and max.
recursive fn array_pick(id: i64, a: Args) -> i64 {
    ensure_count(a, 1, if id == B_ARR_UNIQUE { 3 } else { 4 });
    ensure_vals(a, "A", 1);
    let v = arg(a, 0);
    get_kwarg_or_pos(a, "case_sensitive", 1);
    let attribute = get_kwarg_or_pos(a, "attribute", 2);
    let undef = mk_undef();
    let by_attr = kind(attribute) != ValKind.Undef;
    if id == B_ARR_UNIQUE {
        let out = mk_array();
        let seen = mk_array();
        for i in arr_len(v) {
            let item = arr_at(v, i);
            let key = if by_attr { get_attribute(item, attribute, undef) } else { item };
            var dup = false;
            for k in arr_len(seen) { if compare(arr_at(seen, k), key, Cmp.Eq) { dup = true; break; } }
            if !dup { arr_push(seen, key); arr_push(out, item); }
        }
        return out;
    }
    if arr_len(v) == 0 { return undef; }
    var result = arr_at(v, 0);
    let op = if id == B_ARR_MIN { Cmp.Lt } else { Cmp.Gt };
    for i in arr_len(v) {
        let item = arr_at(v, i);
        let x = if by_attr { get_attribute(item, attribute, undef) } else { item };
        let y = if by_attr { get_attribute(result, attribute, undef) } else { result };
        if compare(x, y, op) { result = item; }
    }
    return result;
}

// dictsort(case_sensitive, by='key'|'value', reverse): a sorted copy.
recursive fn object_dictsort(a: Args) -> i64 {
    let input = get_pos(a, 0);
    get_kwarg_or_pos(a, "case_sensitive", 1);
    let by = get_kwarg_or_pos(a, "by", 2);
    let reverse = truthy(get_kwarg_or_pos(a, "reverse", 3));
    let by_value = kind(by) == ValKind.String && sbytes(by) == "value";
    let out = mk_object();
    if kind(input) == ValKind.Object {
        for k in obj_len(input) { obj_append(out, obj_key(input, k), obj_value(input, k)); }
    }
    let op = if reverse { Cmp.Gt } else { Cmp.Lt };
    let n = vals[out].n;
    let w = if by_value { 1 } else { 0 };
    // a list of (key, value) tuples, sorted by the key or the value
    let res = mk_array();
    for k in n {
        let t = mk_tuple();
        arr_push(t, items[vals[out].a + 2 * k]);
        arr_push(t, items[vals[out].a + 2 * k + 1]);
        arr_push(res, t);
    }
    std_sort(vals[res].a, vals[res].a + vals[res].n) { x, y => compare(arr_at(x, w), arr_at(y, w), op) };
    return res;
}

// Python's slice of a sequence of len items: the indices, in order.
fn slice_bounds(len: i64, start: i64, stop: i64, step: i64) -> i64, i64 {
    var a = start;
    var b = stop;
    if step > 0 {
        a = if a < 0 { max(len + a, 0) } else { min(a, len) };
        b = if b < 0 { max(len + b, 0) } else { min(b, len) };
    } else {
        a = if a < 0 { max(len + a, 0) } else { min(a, len - 1) };
        b = if b < -1 { max(len + b, -1) } else { min(b, len - 1) };
    }
    return a, b;
}

// The start, stop and step of slice(start, stop, step) after the value.
fn slice_args(a: Args, w: const u8[:]) -> i64, i64, i64 {
    ensure_count(a, 1, 4);
    ensure_vals(a, w, 2);
    let a0 = get_pos(a, 1);
    let a1 = get_pos_or(a, 2, mk_undef());
    let a2 = get_pos_or(a, 3, mk_undef());
    var start = 0;
    var stop = 0;
    var step = 1;
    if a.n == 1 {
        stop = as_int(a0);
    } else if a.n == 2 {
        start = as_int(a0);
        stop = as_int(a1);
    } else {
        start = as_int(a0);
        stop = as_int(a1);
        step = as_int(a2);
    }
    if step == 0 { fail("slice step cannot be zero"); }
    return start, stop, step;
}

fn array_slice(a: Args) -> i64 {
    let start, stop, step = slice_args(a, "AII");
    let v = arg(a, 0);
    let len = arr_len(v);
    let lo, hi = slice_bounds(len, start, stop, step);
    let out = new_val(Val { kind: kind(v), .. });
    let dir = if step > 0 { 1 } else { -1 };
    var i = lo;
    while dir * i < dir * hi {
        if i >= 0 && i < len { arr_push(out, arr_at(v, i)); }
        i += step;
    }
    return out;
}

// items|sum(attribute, start): computed in doubles as the + operator, an
// int if every operand is one.
fn array_sum(a: Args) -> i64 {
    ensure_kwargs(a, "attribute", "start");
    ensure_count(a, 1, 3);
    ensure_vals(a, "A", 1);
    let undef = mk_undef();
    let attribute = get_kwarg_or_pos(a, "attribute", 1);
    let start = get_kwarg_or_pos(a, "start", 2);
    var is_float = kind(start) == ValKind.Float;
    var sum = if kind(start) == ValKind.Undef { 0.0 } else { as_float(start) };
    let v = get_pos(a, 0);
    for i in arr_len(v) {
        let item = arr_at(v, i);
        let x = if kind(attribute) == ValKind.Undef { item } else { get_attribute(item, attribute, undef) };
        if kind(x) == ValKind.Undef && kind(attribute) != ValKind.Undef {
            fail(str("sum: ", tname(item), " has no attribute '", sbytes(as_string(attribute)), "'"));
        }
        if kind(x) != ValKind.Int && kind(x) != ValKind.Float { fail(str("sum: unsupported operand type ", tname(x))); }
        is_float = is_float || kind(x) == ValKind.Float;
        sum += as_float(x);
    }
    return if is_float { mk_float(sum) } else { mk_int(float_to_int(sum)) };
}

fn array_join(a: Args) -> i64 {
    ensure_kwargs(a, "d", "attribute");
    ensure_count(a, 1, 3);
    let v = get_pos(a, 0);
    if !is_array(v) { fail("join() first argument must be an array"); }
    let delim_v = get_kwarg_or_pos(a, "d", 1);
    let attribute = get_kwarg_or_pos(a, "attribute", 2);
    let undef = mk_undef();
    // join is a concatenation, like ~: every item and delimiter keeps the marks of its own parts
    let delim = if kind(delim_v) != ValKind.Undef { as_string(delim_v) } else { mk_empty() };
    let mark = gather.len;
    let n = arr_len(v);
    for i in n {
        var item = arr_at(v, i);
        if kind(attribute) != ValKind.Undef { item = get_attribute(item, attribute, undef); }
        let k = kind(item);
        if k != ValKind.String && k != ValKind.Int && k != ValKind.Float { fail("join() can only join arrays of strings or numerics"); }
        let sv = as_string(item);
        let s = vals[sv];
        for j in s.n { gather.push(parts[s.a + j]); }
        if i < n - 1 {
            let d = vals[delim];
            for j in d.n { gather.push(parts[d.a + j]); }
        }
    }
    return take_gathered(mark);
}

//
// strings
//

fn call_string(id: i64, a: Args) -> i64 {
    if id == B_STR_UPPER || id == B_STR_LOWER || id == B_STR_TITLE || id == B_STR_CAPITALIZE {
        ensure_kwargs(a, "", "");
        ensure_count(a, 1, 1);
        ensure_vals(a, "S", 1);
        return transform(arg(a, 0), id);
    }
    if id == B_STR_STRIP || id == B_STR_RSTRIP || id == B_STR_LSTRIP {
        // string_strip_impl
        let name = if id == B_STR_STRIP { "strip" } else if id == B_STR_RSTRIP { "rstrip" } else { "lstrip" };
        ensure_kwargs(a, "chars", "");
        ensure_count(a, 1, 2);
        if kind(get_pos(a, 0)) != ValKind.String { fail(str(name, "() first argument must be a string")); }
        let chars = get_kwarg_or_pos(a, "chars", 1);
        if kind(chars) != ValKind.Undef && kind(chars) != ValKind.None && kind(chars) != ValKind.String {
            fail(str(name, "() argument must be None or str"));
        }
        let c = if kind(chars) == ValKind.String { chars } else { mk_undef() };
        return strip(arg(a, 0), id != B_STR_RSTRIP, id != B_STR_LSTRIP, c);
    }
    if id == B_STR_LENGTH { ensure_vals(a, "S", 1); return mk_int(vals[arg(a, 0)].i); }
    if id == B_STR_STARTSWITH || id == B_STR_ENDSWITH {
        ensure_vals(a, "SS", 2);
        let s = sbytes(arg(a, 0));
        let p = sbytes(arg(a, 1));
        return mk_bool(if id == B_STR_STARTSWITH { starts_with(s, p) } else { ends_with(s, p) });
    }
    if id == B_STR_SPLIT || id == B_STR_RSPLIT { return split(a, id == B_STR_RSPLIT); }
    if id == B_STR_REPLACE { return replace(a); }
    if id == B_STR_FORMAT { return format_string(a); }
    if id == B_STR_INT {
        let input = get_pos(a, 0);
        let d = get_kwarg_or_pos(a, "default", 1);
        let base_v = get_kwarg_or_pos(a, "base", 2);
        let base = if kind(base_v) == ValKind.Undef { 10 } else { as_int(base_v) };
        if base != 0 && (base < 2 || base > 36) { fail("int() base must be 0 or between 2 and 36"); }
        if kind(input) != ValKind.String { fail("int() first argument must be a string"); }
        // without leading and trailing whitespace, so the parsers must use the whole string
        let stripped = strip(input, true, true, mk_undef());
        let str = sbytes(stripped);
        // in base 0, Python takes the 0x, 0o and 0b prefixes, and a leading 0 as decimal,
        // not octal; a matching prefix is also allowed in base 16, 8 or 2
        var int_str: u8[>..] = [];
        int_str.append(str);
        var parse_base = if base == 0 { 10 } else { base };
        let prefix_pos: i64 = if str.len > 0 && (str[0] == '+' || str[0] == '-') { 1 } else { 0 };
        if prefix_pos + 2 < str.len && str[prefix_pos] == '0' {
            let ch = str[prefix_pos + 1];
            let prefix_base = if ch == 'x' || ch == 'X' { 16 } else if ch == 'o' || ch == 'O' { 8 }
                              else if ch == 'b' || ch == 'B' { 2 } else { 0 };
            if prefix_base != 0 && (base == 0 || base == prefix_base) {
                parse_base = prefix_base;
                // stoll does not know the 0o prefix: "0o" or "0b" goes, the sign stays,
                // only if a digit or letter follows, else "0o-17" would turn into "-17"
                let next = str[prefix_pos + 2];
                let alnum = (next >= '0' && next <= '9') || (next >= 'a' && next <= 'z') || (next >= 'A' && next <= 'Z');
                if prefix_base != 16 && alnum {
                    int_str.clear();
                    int_str.append(str[..prefix_pos]);
                    int_str.append(str[prefix_pos + 2..]);
                }
            }
        }
        var used = 0;
        let v = number::c_stoll(int_str, parse_base, used);
        if used == int_str.len { return mk_int(v); }
        // as jinja2, int(float(str)): "1e3"|int is 1000; strtod reads hex floats, Python does not
        if find(str, "x") < 0 && find(str, "X") < 0 {
            var fused = 0;
            let f = number::c_strtod(str, fused);
            // stod throws when it reads nothing; the range check is false for nan,
            // and keeps the conversion safe
            if fused > 0 && fused == str.len && f >= -9223372036854775808.0 && f < 9223372036854775808.0 {
                return mk_int(float_to_int(f));
            }
        }
        return mk_int(if kind(d) == ValKind.Undef { 0 } else { as_int(d) });
    }
    if id == B_STR_FLOAT {
        ensure_vals(a, "S", 1);
        let d = get_kwarg_or_pos(a, "default", 1);
        var used = 0;
        let v = number::c_strtod(sbytes(arg(a, 0)), used);
        if used > 0 { return mk_float(v); }
        return mk_float(if kind(d) == ValKind.Undef { 0.0 } else { as_float(d) });
    }
    if id == B_STR_STRING { ensure_vals(a, "S", 1); return copy_string(arg(a, 0)); }
    if id == B_STR_SLICE {
        let start, stop, step = slice_args(a, "SII");
        let input = arg(a, 0);
        let s = sbytes(input);
        let lo, hi = slice_bounds(s.len, start, stop, step);
        var out: u8[>..] = [];
        let dir = if step > 0 { 1 } else { -1 };
        var i = lo;
        while dir * i < dir * hi {
            if i >= 0 && i < s.len { out.push(s[i]); }
            i += step;
        }
        let r = mk_str(out, 0);
        mark_input_based_on(r, input);
        return r;
    }
    if id == B_STR_SAFE { ensure_vals(a, "S", 1); return arg(a, 0); }
    if id == B_STR_INDENT { return indent(a); }
    not_implemented("String join builtin not implemented");
    return -1;
}

// upper, lower, title and capitalize, part by part.
fn transform(s: i64, id: i64) -> i64 {
    let v = vals[s];
    let first = parts.len;
    for k in v.n {
        let p = parts[v.a + k];
        let off = text.len;
        var up_next = true;
        for i in p.len {
            var c = text[p.off + i];
            if id == B_STR_UPPER { if c >= 'a' && c <= 'z' { c -= 32; } }
            else if id == B_STR_LOWER { if c >= 'A' && c <= 'Z' { c += 32; } }
            else if id == B_STR_CAPITALIZE {
                if i == 0 { if c >= 'a' && c <= 'z' { c -= 32; } }
                else if c >= 'A' && c <= 'Z' { c += 32; }
            } else {
                if c == ' ' || (c >= 9 && c <= 13) { up_next = true; }
                else if up_next { if c >= 'a' && c <= 'z' { c -= 32; } up_next = false; }
                else if c >= 'A' && c <= 'Z' { c += 32; }
            }
            text.push(c);
        }
        parts.push(Part { off: off, len: p.len, mark: p.mark });
    }
    return mk_parts(first);
}

// Whether c is one of chars (a string), or white space when chars is undefined.
fn is_unicode_whitespace(cp: i64) -> bool {
    return (cp >= 0x0009 && cp <= 0x000D) || (cp >= 0x001C && cp <= 0x0020) || cp == 0x0085 || cp == 0x00A0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
           cp == 0x205F || cp == 0x3000;
}

// string::strip: the codepoints at the ends that are whitespace, or among
// chars (a string, or undefined for whitespace), removed from the parts,
// which keep their marks; an invalid byte is never removed.
fn strip(s: i64, left: bool, right: bool, chars: i64) -> i64 {
    if vals[s].n == 0 { return s; }
    var char_cpts: i64[>..] = [];
    if kind(chars) != ValKind.Undef {
        let cs = sbytes(chars);
        var pos = 0;
        while pos < cs.len {
            let cp, n = utf8::decode(cs, pos);
            // invalid bytes are skipped, so they never match raw bytes of the input
            if n == 0 { pos += 1; } else { char_cpts.push(cp); pos += n; }
        }
    }
    fn match_cp(cp: i64) -> bool {
        if kind(chars) != ValKind.Undef { return contains(char_cpts, cp); }
        return is_unicode_whitespace(cp);
    }
    let full = sbytes(s);
    var start = 0;
    var end = full.len;
    if left {
        while start < end {
            let cp, n = utf8::decode(full, start);
            if n == 0 || !match_cp(cp) { break; }
            start += n;
        }
    }
    if right {
        var new_end = start;
        var pos = start;
        while pos < end {
            let cp, n = utf8::decode(full, pos);
            if n == 0 {
                pos += 1;
                new_end = pos;
            } else {
                pos += n;
                if !match_cp(cp) { new_end = pos; }
            }
        }
        end = new_end;
    }
    let first = parts.len;
    let v = vals[s];
    var offset = 0;
    for k in v.n {
        let p = parts[v.a + k];
        let part_start = offset;
        let part_end = offset + p.len;
        offset = part_end;
        let keep_start = max(part_start, start);
        let keep_end = min(part_end, end);
        if keep_start < keep_end {
            var q = p;
            q.off = p.off + keep_start - part_start;
            q.len = keep_end - keep_start;
            parts.push(q);
        }
    }
    return mk_parts(first);
}

fn split(a: Args, from_right: bool) -> i64 {
    ensure_count(a, 1, 3);
    let input = get_pos(a, 0);
    if kind(input) != ValKind.String { fail(if from_right { "rsplit() first argument must be a string" } else { "split() first argument must be a string" }); }
    var delim: u8[>..] = [];
    if a.n > 1 { delim.append(sbytes(as_string(arg(a, 1)))); } else { delim.push(' '); }
    if delim.len == 0 { fail("empty separator"); }
    var maxsplit = if a.n > 2 { as_int(arg(a, 2)) } else { -1 };
    let s = sbytes(input);
    let out = mk_array();
    var lo = 0;
    var hi = s.len;
    if !from_right {
        loop {
            if maxsplit == 0 { break; }
            let p = find(s[lo..hi], delim[..]);
            if p < 0 { break; }
            let tok = mk_str(s[lo..lo + p], 0);
            mark_input_based_on(tok, input);
            arr_push(out, tok);
            lo += p + delim.len;
            maxsplit--;
        }
    } else {
        loop {
            if maxsplit == 0 { break; }
            let p = rfind(s[lo..hi], delim[..]);
            if p < 0 { break; }
            let tok = mk_str(s[lo + p + delim.len..hi], 0);
            mark_input_based_on(tok, input);
            arr_push(out, tok);
            hi = lo + p;
            maxsplit--;
        }
    }
    let rest = mk_str(s[lo..hi], 0);
    mark_input_based_on(rest, input);
    arr_push(out, rest);
    if from_right {
        let n = arr_len(out);
        let base = vals[out].a;
        for k in n / 2 {
            let t = items[base + k];
            items[base + k] = items[base + n - 1 - k];
            items[base + n - 1 - k] = t;
        }
    }
    return out;
}

fn replace(a: Args) -> i64 {
    ensure_vals(a, "SSSI", 3);
    let s = sbytes(arg(a, 0));
    let old = sbytes(arg(a, 1));
    let new = sbytes(arg(a, 2));
    let count = if a.n > 3 { as_int(arg(a, 3)) } else { -1 };
    if count > 0 { not_implemented("String replace with count argument not implemented"); }
    var out: u8[>..] = [];
    if count == 0 || old == new {
        out.append(s);
    } else if old.len == 0 {
        out.append(new);
        for c in s { out.push(c); out.append(new); }
    } else {
        var pos = 0;
        loop {
            let p = find(s[pos..], old);
            if p < 0 { break; }
            out.append(s[pos..pos + p]);
            out.append(new);
            pos += p + old.len;
        }
        out.append(s[pos..]);
    }
    let r = mk_str(out, 0);
    mark_input_based_on(r, arg(a, 0));
    return r;
}

// 'a {} b'.format(x): only {} placeholders, filled in turn.
fn format_string(a: Args) -> i64 {
    let fmt = get_pos(a, 0);
    if kind(fmt) != ValKind.String { fail("format() first argument must be a string"); }
    let fmt_mark = common_mark(fmt);
    let s = sbytes(fmt);
    // the parts are gathered aside, as the arguments' text makes parts too
    let mark = gather.len;
    var lit = 0;
    var next_arg = 1;
    var i = 0;
    while i < s.len {
        if s[i] != '{' { i++; continue; }
        if i + 1 >= s.len || s[i + 1] != '}' { not_implemented("format() only supports simple '{}' placeholders"); }
        if i > lit { gather_bytes(s[lit..i], fmt_mark); }
        let sv = as_string(get_pos(a, next_arg));
        let v = vals[sv];
        next_arg++;
        for k in v.n { gather.push(parts[v.a + k]); }
        i += 2;
        lit = i;
    }
    if s.len > lit { gather_bytes(s[lit..], fmt_mark); }
    return take_gathered(mark);
}

// A part of new text, onto gather.
fn gather_bytes(b: const u8[:], mark: u32) {
    let off = text.len;
    for c in b { text.push(c); }
    gather.push(Part { off: off, len: b.len, mark: mark });
}

// indent(width=4, first=false, blank=false): every line but the first (and
// empty ones) indented.
fn indent(a: Args) -> i64 {
    ensure_count(a, 1, 4);
    let input = get_pos(a, 0);
    let width = get_kwarg_or_pos(a, "width", 1);
    let first = truthy(get_kwarg_or_pos(a, "first", 2));
    let blank = truthy(get_kwarg_or_pos(a, "blank", 3));
    if kind(input) != ValKind.String { fail("indent() first argument must be a string"); }
    var ind: u8[>..] = [];
    match kind(width) {
        Int => { for i in vals[width].i { ind.push(' '); } },
        String => { ind.append(sbytes(width)); },
        _ => { ind.append("    "); },
    }
    let s = sbytes(input);
    var out: u8[>..] = [];
    var lo = 0;
    var is_first_line = true;
    // the lines std::getline reads: a last newline ends a line, it does not start one
    while lo < s.len {
        var hi = lo;
        while hi < s.len && s[hi] != '\n' { hi++; }
        let line = s[lo..hi];
        if !is_first_line { out.push('\n'); }
        if (if is_first_line { first } else { line.len > 0 || blank }) { out.append(ind); }
        out.append(line);
        is_first_line = false;
        lo = hi + 1;
    }
    if s.len > 0 && s[s.len - 1] == '\n' {
        out.push('\n');
        if blank { out.append(ind); }
    }
    let r = mk_str(out, 0);
    mark_input_based_on(r, input);
    return r;
}
