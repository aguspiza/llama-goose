// llama.cpp's Jinja engine: the runtime, which executes a syntax tree. A
// scope is an object of variables, copied for each loop iteration, macro
// call and call block, so assignments inside one stay inside it.
// port-of: common/jinja/runtime.cpp, common/jinja/runtime.h (runtime, gather_string_parts)
import std;
import exception;
import math;
import .jinja;
import .number;
import .jinja_lexer;
import .jinja_parser;
import .jinja_builtins;

namespace jinja;

// A scope: its variables, and how deep in macro calls it is.
struct Ctx { env: i64, depth: i64 }

// A call's arguments: argstack[at..at + n]. name is the function's (a
// string, or -1), for error messages.
struct Args { ctx: Ctx, at: i64, n: i64, name: i64 = -1 }

fn arg(a: Args, k: i64) -> i64 { argstack[a.at + k] }

// The render in progress: the template's source, whether to record what it
// reads (caps_get), the time strftime_now gives.
var run_src = 0;
var run_src_len = 0;
var stats = false;
var now: i64 = 0;

// A {% break %} or {% continue %} on its way to its loop.
enum Signal { None, Break, Continue }
var signal = Signal.None;

fn run_source() -> const u8[:] { asrc[run_src..run_src + run_src_len] }

// A new context: true, false and none defined (context::context).
fn new_ctx() -> Ctx {
    let env = mk_object();
    vals[env].builtins = false;
    obj_set_name(env, "true", mk_bool(true));
    obj_set_name(env, "True", mk_bool(true));
    obj_set_name(env, "false", mk_bool(false));
    obj_set_name(env, "False", mk_bool(false));
    obj_set_name(env, "none", mk_none());
    obj_set_name(env, "None", mk_none());
    now = number::now();
    return Ctx { env: env, depth: 0 };
}

// A scope inside c: a copy of its variables.
fn scope(c: Ctx) -> Ctx { Ctx { env: obj_copy(c.env), depth: c.depth } }

fn get_var(c: Ctx, name: const u8[:]) -> i64 {
    let v = obj_get_name(c.env, name);
    return if v >= 0 { v } else { mk_undef_hint(name) };
}

fn set_var(c: Ctx, name: const u8[:], v: i64) { obj_set_name(c.env, name, v); }

// Starts rendering program p.
fn begin(p: Program) {
    run_src = p.src;
    run_src_len = p.src_len;
    signal = Signal.None;
    cur_node = -1;
    argstack.clear();
    gather.clear();
}

// Runs program p in c (runtime::execute and gather_string_parts): its
// output, a string whose neighbouring parts of the same kind are joined.
fn render(p: Program, c: Ctx) -> i64 {
    begin(p);
    let results = mk_array();
    for k in p.n {
        let v = exec(list_item(p.body, k), c);
        if signal != Signal.None {
            fail_plain(if signal == Signal.Break { "Break statement executed" } else { "Continue statement executed" });
        }
        arr_push(results, v);
    }
    return gather_string_parts(results);
}

// The value's text, joined (gather_string_parts).
fn gather_string_parts(v: i64) -> i64 {
    let mark = gather.len;
    gather_value(v, 0);
    let first = parts.len;
    var k = mark;
    while k < gather.len {
        let p = gather[k];
        var e = k + 1;
        while e < gather.len && gather[e].mark == p.mark { e++; }
        if e == k + 1 {
            parts.push(p);
        } else {
            let off = text.len;
            for j in k..e {
                let q = gather[j];
                for i in q.len { text.push(text[q.off + i]); }
            }
            parts.push(Part { off: off, len: text.len - off, mark: p.mark });
        }
        k = e;
    }
    gather.resize(mark);
    return mk_parts(first);
}

// Pushes the text of v onto gather: strings and numbers as they are, an
// array's items in turn; nothing for the rest.
recursive fn gather_value(v: i64, depth: i64) {
    let x = vals[v];
    match x.kind {
        String => { for k in x.n { gather.push(parts[x.a + k]); } },
        Int, Float, Bool => {
            let s = as_string(v);
            let y = vals[s];
            for k in y.n { gather.push(parts[y.a + k]); }
        },
        Array, Tuple => {
            if depth >= LIMIT { fail(str("value is nested more than ", LIMIT, " levels deep")); }
            for k in x.n { gather_value(items[x.a + k], depth + 1); }
        },
        _ => {},
    }
}

// The parts gathered since mark, as a string.
fn take_gathered(mark: i64) -> i64 {
    let first = parts.len;
    for k in mark..gather.len { parts.push(gather[k]); }
    gather.resize(mark);
    return mk_parts(first);
}

// Executes the statements, their output one string (exec_statements). A
// break or continue stops them.
recursive fn exec_list(l: i64, n: i64, c: Ctx) -> i64 {
    let mark = gather.len;
    for k in n {
        let v = exec(list_item(l, k), c);
        if signal != Signal.None { break; }
        gather_value(v, 0);
    }
    return take_gathered(mark);
}

// statement::execute: an error names the innermost statement executing.
recursive fn exec(n: i64, c: Ctx) -> i64 {
    let saved = cur_node;
    cur_node = n;
    let r = exec_impl(n, c);
    cur_node = saved;
    return r;
}

recursive fn exec_impl(n: i64, c: Ctx) -> i64 {
    let nd = nodes[n];
    let k = nd.kind;
    match k {
        String => { return mk_str(node_text(n), 0); },
        Int => { return mk_int(nd.i); },
        Float => { return mk_float(nd.f); },
        Ident => { return exec_identifier(n, c); },
        Comment, Noop, Blank => { return mk_undef(); },
        Array, Tuple => {
            let arr = if k == NodeKind.Array { mk_array() } else { mk_tuple() };
            for i in nd.n0 {
                let item = exec(list_item(nd.l0, i), c);
                arr_push(arr, item);
            }
            return arr;
        },
        Object => {
            let obj = mk_object();
            for i in nd.n0 {
                let key = exec(list_item(nd.l0, 2 * i), c);
                let v = exec(list_item(nd.l0, 2 * i + 1), c);
                obj_set(obj, key, v);
            }
            return obj;
        },
        Binary => { return exec_binary(n, c); },
        Chain => { return exec_chain(n, c); },
        Unary => { return exec_unary(n, c); },
        Filter => {
            let input = exec(nd.x, c);
            return apply_filter(c, nd.y, input);
        },
        FilterStmt => {
            let body = exec_list(nd.l0, nd.n0, c);
            return apply_filter(c, nd.x, body);
        },
        Test => { return exec_test(n, c); },
        If => {
            let test = exec(nd.x, c);
            if truthy(test) { return exec_list(nd.l0, nd.n0, c); }
            return exec_list(nd.l1, nd.n1, c);
        },
        For => { return exec_for(n, c); },
        Set => { return exec_set(n, c); },
        Macro => {
            if nodes[nd.x].kind != NodeKind.Ident { fail("Macro name must be an identifier"); }
            let name = mk_str(node_text(nd.x), 0);
            let f = new_val(Val { kind: ValKind.Func, a: FN_MACRO, c: n, name: name, .. });
            set_var(c, node_text(nd.x), f);
            return mk_undef();
        },
        CallStmt => { return exec_call_statement(n, c); },
        Member => { return exec_member(n, c); },
        Call => { return exec_call(n, c); },
        Kwarg => {
            if nodes[nd.x].kind != NodeKind.Ident { fail("Keyword argument key must be identifiers"); }
            let v = exec(nd.y, c);
            let key = mk_str(node_text(nd.x), 0);
            return new_val(Val { kind: ValKind.Kwarg, a: key, b: v, .. });
        },
        Select => {
            // the test and the value are executed in place, not as statements
            let pred = exec_impl(nd.y, c);
            if !truthy(pred) { return mk_undef(); }
            return exec_impl(nd.x, c);
        },
        Ternary => {
            let cond = exec(nd.x, c);
            return if truthy(cond) { exec(nd.y, c) } else { exec(nd.z, c) };
        },
        Break => { signal = Signal.Break; return mk_undef(); },
        Continue => { signal = Signal.Continue; return mk_undef(); },
        Slice => { fail("must be handled by MemberExpression"); return -1; },
        Program => { fail("Cannot execute program directly, use jinja::runtime instead"); return -1; },
        _ => { fail(str("cannot exec ", node_type(k))); return -1; },
    }
}

recursive fn exec_identifier(n: i64, c: Ctx) -> i64 {
    let name = node_text(n);
    let v = obj_get_name(c.env, name);
    if v >= 0 && kind(v) != ValKind.Undef {
        if stats { mark_used(v, false, 0); }
        return v;
    }
    let b = global_builtin(name);
    if b >= 0 { return mk_func(name, b, -1); }
    return mk_undef_hint(name);
}

// A builtin function value, bound to a first argument when this >= 0.
fn mk_func(name: const u8[:], id: i64, this: i64) -> i64 {
    let s = mk_str(name, 0);
    return new_val(Val { kind: ValKind.Func, a: id, b: this, name: s, .. });
}

fn is_null(v: i64) -> bool { kind(v) == ValKind.None || kind(v) == ValKind.Undef }

recursive fn exec_binary(n: i64, c: Ctx) -> i64 {
    let nd = nodes[n];
    let op = node_text(n);
    let left = exec(nd.x, c);
    if op == "and" { return if truthy(left) { exec(nd.y, c) } else { left }; }
    if op == "or" { return if truthy(left) { left } else { exec(nd.y, c) }; }
    let right = exec(nd.y, c);
    return binary(c, op, left, right);
}

// a < b < c: each comparison with the operand before, stopping at the first
// false one, as `and` does; the operands after it are not executed.
recursive fn exec_chain(n: i64, c: Ctx) -> i64 {
    let nd = nodes[n];
    var left = exec(list_item(nd.l0, 0), c);
    var res = -1;
    for i in nd.n1 {
        let right = exec(list_item(nd.l0, i + 1), c);
        res = binary(c, node_text(list_item(nd.l1, i)), left, right);
        if !truthy(res) { break; }
        left = right;
    }
    return res;
}

// The values of a call's arguments onto argstack; *array gives its items,
// **object its members as keyword arguments (exec_call_args).
recursive fn exec_call_args(l: i64, n: i64, c: Ctx) {
    for i in n {
        let a = list_item(l, i);
        if nodes[a].kind != NodeKind.Spread {
            let v = exec(a, c);
            argstack.push(v);
            continue;
        }
        let v = exec(nodes[a].x, c);
        if nodes[a].flag {
            if kind(v) != ValKind.Object { fail(str("Argument after ** must be an object, got ", tname(v))); }
            for k in obj_len(v) {
                let key = obj_key(v, k);
                if kind(key) != ValKind.String { fail(str("Keyword argument key must be a string, got ", tname(key))); }
                let kw = new_val(Val { kind: ValKind.Kwarg, a: key, b: obj_value(v, k), .. });
                argstack.push(kw);
            }
        } else {
            if kind(v) != ValKind.Array && kind(v) != ValKind.Tuple { fail(str("Argument after * must be an array, got ", tname(v))); }
            for k in arr_len(v) { argstack.push(arr_at(v, k)); }
        }
    }
}

// left op right, for an operator that evaluates both.
fn binary(c: Ctx, op: const u8[:], left: i64, right: i64) -> i64 {
    if op == "==" { return mk_bool(equiv(left, right)); }
    if op == "!=" { return mk_bool(!equiv(left, right)); }
    let lk = kind(left);
    let rk = kind(right);
    let is_in = op == "in" || op == "not in";
    let concat = op == "+" || op == "~";

    if lk == ValKind.Undef || rk == ValKind.Undef {
        // anything in undefined is false
        if rk == ValKind.Undef && is_in { return mk_bool(op == "not in"); }
        if concat {
            let r = concat_null_with_str(left, right);
            if r >= 0 { return r; }
        }
        fail(str("Cannot perform operation ", op, " on undefined values"));
    } else if lk == ValKind.None || rk == ValKind.None {
        // none in {'low': 1}: a none on the left is looked up like any value
        if rk != ValKind.None && is_in {
            let member = test_is_in(left, right);
            return mk_bool(if op == "in" { member } else { !member });
        }
        if concat {
            let r = concat_null_with_str(left, right);
            if r >= 0 { return r; }
        }
        fail("Cannot perform operation on null values");
    }

    if (lk == ValKind.Int || lk == ValKind.Float) && (rk == ValKind.Int || rk == ValKind.Float) {
        let a = vals[left].f;
        let b = vals[right].f;
        let is_float = lk == ValKind.Float || rk == ValKind.Float;
        if op == "+" || op == "-" || op == "*" {
            let r = if op == "+" { a + b } else if op == "-" { a - b } else { a * b };
            return if is_float { mk_float(r) } else { mk_int(float_to_int(r)) };
        }
        if op == "/" { return mk_float(a / b); }
        if op == "//" {
            // Python's: rounded toward -inf
            if lk == ValKind.Int && rk == ValKind.Int {
                let x = vals[left].i;
                let y = vals[right].i;
                if y == 0 { fail("integer division by zero"); }
                // INT64_MIN / -1 wraps around
                if y == -1 { return mk_int((0 - (x as! u64)) as! i64); }
                var q = x / y;
                if x % y != 0 && (x < 0) != (y < 0) { q -= 1; }
                return mk_int(q);
            }
            return mk_float(floor(a / b));
        }
        if op == "%" {
            // Python's: the result has the sign of the divisor
            if lk == ValKind.Int && rk == ValKind.Int {
                let x = vals[left].i;
                let y = vals[right].i;
                if y == 0 { fail("integer modulo by zero"); }
                // INT64_MIN % -1 is UB
                if y == -1 { return mk_int(0); }
                var r = x % y;
                if r != 0 && (r < 0) != (y < 0) { r += y; }
                return mk_int(r);
            }
            var rem = fmod(a, b);
            if rem != 0.0 {
                if (rem < 0.0) != (b < 0.0) { rem += b; }
            } else {
                rem = copysign(0.0, b);
            }
            return mk_float(rem);
        }
        if op == "<" { return mk_bool(a < b); }
        if op == ">" { return mk_bool(a > b); }
        if op == ">=" { return mk_bool(a >= b); }
        if op == "<=" { return mk_bool(a <= b); }
    }

    let la = lk == ValKind.Array || lk == ValKind.Tuple;
    let ra = rk == ValKind.Array || rk == ValKind.Tuple;
    if la && ra {
        if op == "+" {
            let r = mk_array();
            for i in arr_len(left) { arr_push(r, arr_at(left, i)); }
            for i in arr_len(right) { arr_push(r, arr_at(right, i)); }
            return r;
        }
    }
    if ra && is_in {
        let member = test_is_in(left, right);
        return mk_bool(if op == "in" { member } else { !member });
    }

    if (lk == ValKind.String || rk == ValKind.String) && concat {
        return mk_concat(as_string(left), as_string(right));
    }

    // Python's string repetition
    if op == "*" && ((lk == ValKind.String && rk == ValKind.Int) || (lk == ValKind.Int && rk == ValKind.String)) {
        let s = if lk == ValKind.String { left } else { right };
        let times = if rk == ValKind.Int { vals[right].i } else { vals[left].i };
        let first = parts.len;
        for i in max(times, 0) { push_parts(s); }
        return if times <= 0 { mk_empty() } else { mk_parts(first) };
    }

    if ((lk == ValKind.String && rk == ValKind.String) || rk == ValKind.Object) && is_in {
        let member = test_is_in(left, right);
        return mk_bool(if op == "in" { member } else { !member });
    }

    // "a" < "b": byte order, the code points' order, as in Python
    if lk == ValKind.String && rk == ValKind.String && (op == "<" || op == ">" || op == "<=" || op == ">=") {
        let d = cmp_bytes(sbytes(left), sbytes(right));
        return mk_bool(if op == "<" { d < 0 } else if op == ">" { d > 0 } else if op == "<=" { d <= 0 } else { d >= 0 });
    }

    fail(str("Unknown operator \"", op, "\" between ", tname(left), " and ", tname(right)));
    return -1;
}

// none + "x" and "x" + undefined: the null is an empty string. -1 if
// neither side is a string.
fn concat_null_with_str(left: i64, right: i64) -> i64 {
    let ln = is_null(left);
    let rn = is_null(right);
    let ls = kind(left) == ValKind.String;
    let rs = kind(right) == ValKind.String;
    if !((ln && rs) || (rn && ls)) { return -1; }
    let a = if ln { mk_empty() } else { as_string(left) };
    let b = if rn { mk_empty() } else { as_string(right) };
    return mk_concat(a, b);
}

// A float to an int, saturating, NaN as 0 (float_to_int).
fn float_to_int(v: f64) -> i64 {
    if v != v { return 0; }
    if v >= 9223372036854775808.0 { return 9223372036854775807; }
    if v <= -9223372036854775808.0 { return -9223372036854775807 - 1; }
    return v as! i64;
}

fn fmod(a: f64, b: f64) -> f64 { a % b }

recursive fn exec_unary(n: i64, c: Ctx) -> i64 {
    let v = exec(nodes[n].x, c);
    let op = node_text(n);
    let k = kind(v);
    if op == "not" { return mk_bool(!truthy(v)); }
    if op == "-" {
        if k == ValKind.Int { return mk_int(-vals[v].i); }
        if k == ValKind.Float { return mk_float(-vals[v].f); }
        fail("Unary - operator requires numeric operand");
    }
    if op == "+" {
        if k == ValKind.Int || k == ValKind.Float { return v; }
        fail("Unary + operator requires numeric operand");
    }
    fail(str("Unknown unary operator '", op, "'"));
    return -1;
}

// input | filter, filter a name or a call.
recursive fn apply_filter(c: Ctx, filter: i64, input: i64) -> i64 {
    let fk = nodes[filter].kind;
    if fk == NodeKind.Ident {
        return apply_filter_by_name(c, node_text(filter), input, Args { ctx: c, at: argstack.len, n: 0 });
    }
    if fk == NodeKind.Call {
        let callee = nodes[filter].x;
        if nodes[callee].kind != NodeKind.Ident { fail("Filter callee must be an identifier"); }
        let mark = argstack.len;
        exec_call_args(nodes[filter].l0, nodes[filter].n0, c);
        let r = apply_filter_by_name(c, node_text(callee), input, Args { ctx: c, at: mark, n: argstack.len - mark });
        argstack.resize(mark);
        return r;
    }
    fail("Invalid filter expression");
    return -1;
}

recursive fn exec_test(n: i64, c: Ctx) -> i64 {
    let nd = nodes[n];
    let input = exec(nd.x, c);
    let mark = argstack.len;
    argstack.push(input);
    let t = nodes[nd.y];
    var id = -1;
    match t.kind {
        Ident => {
            id = nd.y;
        },
        Call => {
            if nodes[t.x].kind != NodeKind.Ident { fail("Test callee must be an identifier"); }
            id = t.x;
            exec_call_args(t.l0, t.n0, c);
        },
        _ => {
            fail("Invalid test expression");
        },
    }
    let b = test_builtin(node_text(id));
    if b < 0 { fail(str("Unknown test '", node_text(id), "'")); }
    if stats {
        mark_used(input, false, 0);
        if node_text(id) == "string" { vals[input].ops |= OP_TEST_IS_STRING; }
    }
    let r = call_builtin(b, Args { ctx: c, at: mark, n: argstack.len - mark });
    argstack.resize(mark);
    if nd.flag { return mk_bool(!truthy(r)); }
    return r;
}

recursive fn exec_for(n: i64, c: Ctx) -> i64 {
    let nd = nodes[n];
    let sc = scope(c);
    let it = nodes[nd.y];
    let is_select = it.kind == NodeKind.Select;
    let iter_expr = if is_select { it.x } else { nd.y };
    var iterable = exec(iter_expr, sc);
    if stats {
        mark_used(iterable, false, 0);
        vals[iterable].ops |= OP_ARRAY_ACCESS;
    }
    if kind(iterable) == ValKind.Undef { iterable = mk_array(); }
    if kind(iterable) != ValKind.Array && kind(iterable) != ValKind.Tuple && kind(iterable) != ValKind.Object &&
       kind(iterable) != ValKind.String {
        fail(str("Expected iterable or object type in for loop: got ", tname(iterable)));
    }
    if kind(iterable) == ValKind.String {
        // a string is iterated byte by byte (llama.cpp splits a multibyte codepoint too)
        let chars = mk_array();
        for i in vals[iterable].i {
            let b = sbytes(iterable)[i];
            let ch = mk_str([b], 0);
            arr_push(chars, ch);
        }
        iterable = chars;
    }
    let ik = kind(iterable);
    let is_obj = ik == ValKind.Object;
    // the items, as they are now: a body that changes the array does not
    // change the loop
    let snap = mk_array();
    if is_obj {
        for i in obj_len(iterable) {
            let t = mk_tuple();
            arr_push(t, obj_key(iterable, i));
            arr_push(t, obj_value(iterable, i));
            arr_push(snap, t);
        }
    } else {
        for i in arr_len(iterable) { arr_push(snap, arr_at(iterable, i)); }
    }

    let lv = nodes[nd.x];
    // the items that pass the select test, and what the loop names each
    // (its key, over an object)
    let chosen = mk_array();
    let chosen_values = mk_array();
    for i in arr_len(snap) {
        let item = arr_at(snap, i);
        var current = item;
        match lv.kind {
            Ident => {
                if is_obj { current = arr_at(item, 0); }
            },
            Tuple => {
                if !is_array(current) { fail(str("Cannot unpack non-iterable type: ", tname(current))); }
                if lv.n0 != arr_len(current) {
                    fail(str("Too ", if lv.n0 > arr_len(current) { "few" } else { "many" }, " items to unpack"));
                }
            },
            _ => {
                fail(str("Invalid loop variable(s): ", node_type(lv.kind)));
            },
        }
        if is_select && it.y >= 0 {
            let ls = scope(sc);
            bind_loopvar(nd.x, item, is_obj, ls);
            let test = exec(it.y, ls);
            if !truthy(test) { continue; }
        }
        arr_push(chosen, item);
        arr_push(chosen_values, current);
    }
    let count = arr_len(chosen);
    let gmark = gather.len;
    var no_iteration = true;
    for i in count {
        let ls = scope(sc);
        let lo = mk_object();
        vals[lo].builtins = false;
        obj_set_name(lo, "index", mk_int(i + 1));
        obj_set_name(lo, "index0", mk_int(i));
        obj_set_name(lo, "revindex", mk_int(count - i));
        obj_set_name(lo, "revindex0", mk_int(count - i - 1));
        obj_set_name(lo, "first", mk_bool(i == 0));
        obj_set_name(lo, "last", mk_bool(i == count - 1));
        obj_set_name(lo, "length", mk_int(count));
        obj_set_name(lo, "previtem", if i > 0 { arr_at(chosen_values, i - 1) } else { mk_undef_hint("previtem") });
        obj_set_name(lo, "nextitem", if i < count - 1 { arr_at(chosen_values, i + 1) } else { mk_undef_hint("nextitem") });
        set_var(ls, "loop", lo);
        bind_loopvar(nd.x, arr_at(chosen, i), is_obj, ls);
        var stopped = false;
        for s in nd.n0 {
            let v = exec(list_item(nd.l0, s), ls);
            if signal != Signal.None { break; }
            gather_value(v, 0);
        }
        if signal == Signal.Continue { signal = Signal.None; continue; }
        if signal == Signal.Break { signal = Signal.None; stopped = true; }
        if stopped { break; }
        no_iteration = false;
    }
    if no_iteration {
        for s in nd.n1 {
            let v = exec(list_item(nd.l1, s), c);
            if signal != Signal.None { break; }
            gather_value(v, 0);
        }
    }
    return take_gathered(gmark);
}

// Sets the loop variable(s) to item in c: a name to the item (a key, over
// an object), names to the item's members.
recursive fn bind_loopvar(lv: i64, item: i64, is_obj: bool, c: Ctx) {
    let nd = nodes[lv];
    if nd.kind == NodeKind.Ident {
        set_var(c, node_text(lv), if is_obj { arr_at(item, 0) } else { item });
        return;
    }
    for j in nd.n0 {
        let e = list_item(nd.l0, j);
        if nodes[e].kind != NodeKind.Ident { fail(str("Cannot unpack non-identifier type: ", node_type(nodes[e].kind))); }
        set_var(c, node_text(e), arr_at(item, j));
    }
}

recursive fn exec_set(n: i64, c: Ctx) -> i64 {
    let nd = nodes[n];
    let rhs = if nd.y >= 0 { exec(nd.y, c) } else { exec_list(nd.l0, nd.n0, c) };
    let a = nodes[nd.x];
    match a.kind {
        Ident => {
            set_var(c, node_text(nd.x), rhs);
        },
        Tuple => {
            if !is_array(rhs) { fail(str("Cannot unpack non-iterable type in set: ", tname(rhs))); }
            if arr_len(rhs) != a.n0 {
                fail(str("Too ", if a.n0 > arr_len(rhs) { "few" } else { "many" }, " items to unpack in set"));
            }
            for i in a.n0 {
                let e = list_item(a.l0, i);
                if nodes[e].kind != NodeKind.Ident { fail(str("Cannot unpack to non-identifier in set: ", node_type(nodes[e].kind))); }
                set_var(c, node_text(e), arr_at(rhs, i));
            }
        },
        Member => {
            // {% set ns.x = value %}
            if a.flag { fail("Cannot assign to computed member"); }
            if nodes[a.y].kind != NodeKind.Ident { fail("Cannot assign to member with non-identifier property"); }
            let obj = exec(a.x, c);
            if kind(obj) != ValKind.Object { fail("Cannot assign to member of non-object"); }
            obj_set_name(obj, node_text(a.y), rhs);
        },
        _ => {
            fail(str("Invalid LHS inside assignment expression: ", node_type(a.kind)));
        },
    }
    return mk_undef();
}

// Binds a macro's (or call block's) parameters, list params, to the
// arguments in c. A parameter with a default takes it when there are
// fewer arguments than parameters, evaluated in the caller's scope.
recursive fn bind_parameters(name: const u8[:], l: i64, nparams: i64, a: Args, c: Ctx) {
    for i in nparams {
        let p = list_item(l, i);
        let pk = nodes[p].kind;
        if i < a.n {
            match pk {
                Ident => {
                    set_var(c, node_text(p), get_kwarg_or_pos(a, node_text(p), i));
                },
                Kwarg => {
                    let key = nodes[p].x;
                    if nodes[key].kind != NodeKind.Ident { fail(str("Keyword argument key must be an identifier in '", name, "'")); }
                    set_var(c, node_text(key), get_kwarg_or_pos(a, node_text(key), i));
                },
                _ => {
                    fail(str("Invalid parameter type in '", name, "'"));
                },
            }
        } else {
            if pk != NodeKind.Kwarg { fail(str("Not enough arguments provided to '", name, "'")); }
            let key = nodes[p].x;
            if nodes[key].kind != NodeKind.Ident { fail(str("Keyword argument key must be an identifier in '", name, "'")); }
            let v = exec(nodes[p].y, a.ctx);
            set_var(c, node_text(key), v);
        }
    }
}

recursive fn exec_call_statement(n: i64, c: Ctx) -> i64 {
    let nd = nodes[n];
    let call = nodes[nd.x];
    let callee = exec(call.x, c);
    if kind(callee) != ValKind.Func { fail(str("Callee is not a function: got ", tname(callee))); }
    // the body, as the function `caller` in the macro
    let captured = scope(c);
    let caller_name = mk_str("caller", 0);
    let f = new_val(Val { kind: ValKind.Func, a: FN_CALLER, c: n, d: captured.env, name: caller_name, .. });
    let call_ctx = scope(c);
    set_var(call_ctx, "caller", f);
    let mark = argstack.len;
    exec_call_args(call.l0, call.n0, c);
    let r = invoke(callee, Args { ctx: call_ctx, at: mark, n: argstack.len - mark });
    argstack.resize(mark);
    return r;
}

recursive fn exec_call(n: i64, c: Ctx) -> i64 {
    let nd = nodes[n];
    let mark = argstack.len;
    exec_call_args(nd.l0, nd.n0, c);
    let callee = exec(nd.x, c);
    if kind(callee) != ValKind.Func { fail(str("Callee is not a function: got ", tname(callee))); }
    let r = invoke(callee, Args { ctx: c, at: mark, n: argstack.len - mark });
    argstack.resize(mark);
    return r;
}

// Calls function f with arguments a, its bound first argument before them.
recursive fn invoke(f: i64, a: Args) -> i64 {
    let fv = vals[f];
    let mark = argstack.len;
    if fv.b >= 0 { argstack.push(fv.b); }
    for k in a.n { argstack.push(argstack[a.at + k]); }
    let args = Args { ctx: a.ctx, at: mark, n: argstack.len - mark, name: fv.name };
    var r = -1;
    if fv.a == FN_MACRO || fv.a == FN_CALLER {
        if a.ctx.depth >= LIMIT { fail(str("macro calls are nested more than ", LIMIT, " levels deep")); }
        let nd = nodes[fv.c];
        var mc = if fv.a == FN_MACRO { scope(a.ctx) } else { scope(Ctx { env: fv.d, depth: 0 }) };
        mc.depth = a.ctx.depth + 1;
        if fv.a == FN_MACRO {
            bind_parameters(node_text(nd.x), nd.l0, nd.n0, args, mc);
            r = exec_list(nd.l1, nd.n1, mc);
        } else {
            bind_parameters("caller", nd.l0, nd.n0, args, mc);
            r = exec_list(nd.l1, nd.n1, mc);
        }
    } else {
        r = call_builtin(fv.a, args);
    }
    argstack.resize(mark);
    return r;
}

recursive fn exec_member(n: i64, c: Ctx) -> i64 {
    let nd = nodes[n];
    let object = exec(nd.x, c);
    let pk = nodes[nd.y].kind;
    var property = -1;
    if nd.flag {
        if pk == NodeKind.Slice {
            let ok = kind(object);
            let size = if ok == ValKind.Array || ok == ValKind.Tuple { arr_len(object) } else if ok == ValKind.String { vals[object].i } else { 0 };
            let sl = nodes[nd.y];
            let step = if sl.z >= 0 { exec(sl.z, c) } else { mk_int(1) };
            let start = if sl.x >= 0 { exec(sl.x, c) } else if as_int(step) < 0 { mk_int(size - 1) } else { mk_int(0) };
            let stop = if sl.y >= 0 { exec(sl.y, c) } else if as_int(step) < 0 { mk_int(-1) } else { mk_int(size) };
            // object.slice(start, stop, step)
            let f = try_builtin_func(c, "slice", object, false);
            let mark = argstack.len;
            argstack.push(start);
            argstack.push(stop);
            argstack.push(step);
            let r = invoke(f, Args { ctx: c, at: mark, n: 3 });
            argstack.resize(mark);
            return r;
        }
        property = exec(nd.y, c);
    } else if pk == NodeKind.Int {
        property = mk_int(nodes[nd.y].i);
        if nodes[nd.y].i < 0 { fail("Static member property cannot be negative"); }
    } else {
        if pk != NodeKind.Ident { fail("Static member property must be an identifier"); }
        property = mk_str(node_text(nd.y), 0);
        // obj.items is the method even when obj has a key "items", as in
        // jinja2; obj['items'] is the value
        let m = try_builtin_func(c, node_text(nd.y), object, true);
        if kind(m) != ValKind.Undef { return m; }
    }
    return member(c, object, property);
}

// object[property], after the slices and methods.
fn member(c: Ctx, object: i64, property: i64) -> i64 {
    var v = mk_undef_hint("object_property");
    if kind(property) == ValKind.Undef { return v; }
    if !hashable(property) { fail(str("Type: ", tname(property), " is not allowed as object key")); }
    let ok = kind(object);
    let pk = kind(property);
    if ok == ValKind.Undef { return v; }
    match ok {
        Object => {
            let key = as_string(property);
            let got = obj_get(object, property);
            if got >= 0 { v = got; }
            if kind(v) == ValKind.Undef { v = try_builtin_func(c, sbytes(key), object, true); }
        },
        Array, Tuple, String => {
            if pk == ValKind.Int || pk == ValKind.Bool {
                var index = vals[property].i;
                if ok == ValKind.String {
                    let len = vals[object].i;
                    if index < 0 {
                        // without negating INT64_MIN
                        let distance = ((-(index + 1)) as! u64) + 1;
                        index = if distance <= (len as! u64) { len - (distance as! i64) } else { -1 };
                    }
                    if index >= 0 && index < len {
                        let b = sbytes(object)[index];
                        v = mk_str([b], 0);
                    }
                } else {
                    let len = arr_len(object);
                    if index < 0 { index += len; }
                    if index >= 0 && index < len { v = arr_at(object, index); }
                }
            } else if pk == ValKind.String {
                v = try_builtin_func(c, sbytes(property), object, true);
            }
        },
        _ => {
            if pk != ValKind.String { fail(str("Cannot access property with non-string: got ", tname(property))); }
            v = try_builtin_func(c, sbytes(property), object, true);
        },
    }
    if stats {
        mark_used(v, false, 0);
        mark_used(object, false, 0);
        mark_used(property, false, 0);
        // an int index into anything but an object is an array access
        if ok != ValKind.Object && (pk == ValKind.Int || pk == ValKind.Bool) { vals[object].ops |= OP_ARRAY_ACCESS; }
    }
    return v;
}

// render with its own handler: the output's text into out; false, and the
// message in err, if the template fails.
fn try_render(p: Program, c: Ctx, out: u8[>..]&) -> bool {
    var ok = false;
    fn body() {
        let r = render(p, c);
        out.append(sbytes(r));
        ok = true;
    }
    exception::try<Fail>(body);
    return ok;
}
