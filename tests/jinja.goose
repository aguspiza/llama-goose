// llama.cpp's test-jinja: renders its template cases (tests/data/jinja_cases.txt,
// made by scripts/extract_jinja_cases.cpp) and compares with what llama.cpp's
// engine made of each, the TTS normalization ones with the dictionaries the
// file gives; then its caps and string-parts checks.
//   jinja [tests/data/jinja_cases.txt] [-v]
import std;
import os;
import exception;
import common from "../common";
import common.jinja;
import common.jinja_lexer;
import common.jinja_parser;
import common.jinja_runtime;
import common.jinja_caps;
import common.jinja_tts_norm;
import common.jdoc;

var data: u8[>..] = [];
var at = 0;

// The next field: "<byte length>\n<bytes>\n".
fn field() -> const u8[:] {
    var n = 0;
    while data[at] != '\n' { n = n * 10 + (data[at] - '0'); at += 1; }
    at += 1;
    let s = data[at..at + n];
    at += n + 1;
    return s;
}

var out: u8[>..] = [];

// Sets the members of the JSON object json as variables (global_from_json).
fn set_json(c: jinja::Ctx, json: const u8[:], mark: u32) {
    let v = jinja::from_json(json, mark);
    if jinja::kind(v) != jinja::ValKind.Object { jinja::fail_plain("global_from_json: input JSON value must be an object"); }
    for k in jinja::obj_len(v) { jinja::obj_set(c.env, jinja::obj_key(v, k), jinja::obj_value(v, k)); }
}

// Renders tmpl with the variables in the JSON object vars (none if empty):
// true and the output, or false and the error.
fn render(tmpl: const u8[:], vars: const u8[:], tts: bool) -> bool, bool {
    var ok = false;
    var skipped = false;
    out.clear();
    fn body() {
        jinja::reset();
        let src, len = jinja::tokenize(tmpl);
        let p = jinja::parse(src, len);
        let c = jinja::new_ctx();
        if tts { jinja::add_tts_builtins(c); }
        if vars.len > 0 { set_json(c, vars, jinja::MARK_INPUT); }
        let r = jinja::render(p, c);
        out.append(jinja::sbytes(r));
        ok = true;
    }
    exception::try<jinja::Fail>(body) { fail =>
        out.clear();
        out.append(jinja::err);
        skipped = fail.not_implemented;
    };
    return ok, skipped;
}

fn main() {
    let args = args();
    var path: const u8[:] = "tests/data/jinja_cases.txt";
    var verbose = false;
    for a, i in args {
        if i == 0 { continue; }
        if a == "-v" { verbose = true; } else { path = a; }
    }
    if !read_file(path, data) { print("cannot read ", path); exit(1); }

    var checked = 0;
    var failed = 0;
    var skipped = 0;
    jinja::tts_dicts_clear();
    while at < data.len {
        let kind = field();
        let name = field();
        let tmpl = field();
        let vars = field();
        let expected = field();
        let status = field();
        let result = field();
        if kind == "D" {
            // a test dictionary: its keys and values, JSON arrays of strings
            jinja::tts_dict_begin(name);
            let keys = jdoc::parse(tmpl);
            let values = jdoc::parse(vars);
            for k in jdoc::len(keys) { jinja::tts_dict_add(jdoc::str_of(jdoc::at(keys, k)), jdoc::str_of(jdoc::at(values, k))); }
            continue;
        }
        let tts = kind.len == 2 && kind[1] == 'N';
        let what = kind[..1];
        let ok, skip = render(tmpl, vars, tts);
        checked++;
        var good = true;
        if status == "skip" {
            good = skip;
            if good { skipped++; }
        } else if what == "L" {
            good = !ok == (status == "error");
        } else if status == "error" {
            // llama.cpp failed: so must this, and for an error case with the expected message
            good = !ok && !skip && (what != "E" || find(out, expected) >= 0);
        } else {
            good = ok && out == result;
        }
        if !good {
            failed++;
            print("FAIL ", what, " ", name);
            if verbose {
                print("  template: ", tmpl);
                print("  vars:     ", vars);
                print("  llama.cpp ", status, ": ", result);
                print("  goose     ", if ok { "ok" } else if skip { "skip" } else { "error" }, ": ", out);
            }
        }
    }
    let more = test_caps() + test_stats() + test_string_parts() + test_custom_marks() + test_value_mark_input() + test_tts_dict_find() + test_std_sort();
    print(checked, " checked, ", failed + more, " failed, ", skipped, " not implemented in llama.cpp either");
    if failed + more > 0 { exit(1); }
}

var checks_failed = 0;

fn check(what: const u8[:], ok: bool) {
    if !ok { print("FAIL ", what); checks_failed++; }
}

fn parse(tmpl: const u8[:]) -> jinja::Program {
    let src, len = jinja::tokenize(tmpl);
    return jinja::parse(src, len);
}

// test-jinja's test_caps.
fn test_caps() -> i64 {
    checks_failed = 0;
    fn caps(tmpl: const u8[:]) -> jinja::Caps {
        var c = jinja::Caps { .. };
        fn body() { c = jinja::caps_get(parse(tmpl)); }
        exception::try<jinja::Fail>(body) { f => print("caps_get failed: ", jinja::err); checks_failed++; };
        return c;
    }
    var c = caps("{% for message in messages %}{{ message['role'] + ': ' + message['content'] }}{% endfor %}");
    check("string content: supports string content", c.supports_string_content);
    check("string content: does not support typed content", !c.supports_typed_content);
    c = caps("{% for message in messages %}{% for content in message['content'] | selectattr('type', 'equalto', 'text') %}{{ content['text'] }}{% endfor %}{% endfor %}");
    check("typed content, raises on string: does not support string content", !c.supports_string_content);
    check("typed content, raises on string: supports typed content", c.supports_typed_content);
    c = caps("{% for message in messages %}{{ message['content'][0]['text'] }}{% endfor %}");
    check("typed content, silently drops string: does not support string content", !c.supports_string_content);
    check("typed content, silently drops string: supports typed content", c.supports_typed_content);
    c = caps("{% for message in messages %}{% if message['content'] %}{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for part in message['content'] %}{{ part['text'] }}{% endfor %}{% endif %}{% endif %}{% endfor %}");
    check("string and typed content: supports string content", c.supports_string_content);
    check("string and typed content: supports typed content", c.supports_typed_content);
    return checks_failed;
}

// test-jinja's test_stats: what a render marks as read.
fn test_stats() -> i64 {
    checks_failed = 0;
    fn body() {
        jinja::reset();
        let tmpl = "{{val.num}} {{val.str}} {{val.arr[0]}} {{val.obj.key1}} {{val.nested | tojson}}";
        let p = parse(tmpl);
        let c = jinja::new_ctx();
        set_json(c, "{\"val\": {\"num\": 1, \"str\": \"abc\", \"arr\": [1, 2, 3], \"obj\": {\"key1\": 1, \"key2\": 2, \"key3\": 3}, \"nested\": {\"inner_key1\": [1, 2], \"inner_key2\": {\"a\": \"x\", \"b\": \"y\"}}, \"mixed\": {\"used\": 1, \"unused\": 2}}}", jinja::MARK_INPUT);
        jinja::stats = true;
        jinja::render(p, c);
        jinja::stats = false;
        let v = jinja::get_var(c, "val");
        fn used(x: i64) -> bool { jinja::vals[x].used }
        fn at(x: i64, k: const u8[:]) -> i64 { jinja::obj_get_name(x, k) }
        check("num is used", used(at(v, "num")));
        check("str is used", used(at(v, "str")));
        check("arr is used", used(at(v, "arr")));
        check("arr[0] is used", used(jinja::arr_at(at(v, "arr"), 0)));
        check("arr[1] is not used", !used(jinja::arr_at(at(v, "arr"), 1)));
        check("obj is used", used(at(v, "obj")));
        check("obj.key1 is used", used(at(at(v, "obj"), "key1")));
        check("obj.key2 is not used", !used(at(at(v, "obj"), "key2")));
        check("inner_key1[0] is used", used(jinja::arr_at(at(at(v, "nested"), "inner_key1"), 0)));
        check("inner_key2.a is used", used(at(at(at(v, "nested"), "inner_key2"), "a")));
    }
    exception::try<jinja::Fail>(body) { f => print("stats render failed: ", jinja::err); checks_failed++; };
    jinja::stats = false;
    return checks_failed;
}

// test-jinja's test_string_parts: neighbours of the same kind are joined.
fn test_string_parts() -> i64 {
    checks_failed = 0;
    fn body() {
        jinja::reset();
        let p = parse("{{ val.a }}{{ val.b }}-{{ val.c }}");
        let c = jinja::new_ctx();
        set_json(c, "{\"val\": {\"a\": \"A\", \"b\": \"B\", \"c\": \"C\"}}", jinja::MARK_INPUT);
        let rv = jinja::render(p, c);
        let r = jinja::vals[rv];
        check("3 parts after the merge", r.n == 3);
        if r.n == 3 {
            let p0 = jinja::parts[r.a];
            let p1 = jinja::parts[r.a + 1];
            let p2 = jinja::parts[r.a + 2];
            check("part 0 is the merged input", jinja::part_bytes(p0) == "AB" && p0.mark != 0);
            check("part 1 is from the template", jinja::part_bytes(p1) == "-" && p1.mark == 0);
            check("part 2 is input", jinja::part_bytes(p2) == "C" && p2.mark != 0);
        }
    }
    exception::try<jinja::Fail>(body) { f => print("string parts render failed: ", jinja::err); checks_failed++; };
    return checks_failed;
}

// test-jinja's "custom mark bitfield": marks are kept, merged and combined.
// sort and dictsort over more than 16 items with equal keys: the order
// libstdc++'s std::sort leaves them in, as llama.cpp's engine rendered each
// template of tests/data/jinja_sort.txt (a template, then its output).
fn test_std_sort() -> i64 {
    checks_failed = 0;
    var d: u8[>..] = [];
    if !read_file("tests/data/jinja_sort.txt", d) { check("tests/data/jinja_sort.txt", false); return checks_failed; }
    var lines: i64[>..] = [];
    lines.push(0);
    for c, i in d { if c == '\n' { lines.push(i + 1); } }
    var k = 0;
    while k + 2 < lines.len {
        let tmpl = d[lines[k]..lines[k + 1] - 1];
        let expected = d[lines[k + 1]..lines[k + 2] - 1];
        let ok, skip = render(tmpl, "", false);
        check(str("std::sort order: ", tmpl[..min(tmpl.len, 60)]), ok && out == expected);
        k += 2;
    }
    return checks_failed;
}

// test-jinja's checks of common_tts_dict_find (its key without a value
// cannot be stored here: an entry holds both).
fn test_tts_dict_find() -> i64 {
    checks_failed = 0;
    jinja::tts_dicts_clear();
    jinja::tts_dict_begin("big");
    for i in 1000 {
        var key: u8[>..] = [];
        key.append("k");
        if i < 1000 { key.push('0'); }
        if i < 100 { key.push('0'); }
        if i < 10 { key.push('0'); }
        format(key, i);
        jinja::tts_dict_add(key, str(i));
    }
    let d = jinja::tts_dicts[0];
    var ok = true;
    for i in 1000 {
        let e = jinja::tts_entries[d.first + i];
        let found, at = jinja::tts_dict_find(d, jinja::tts_span(e.key));
        ok = ok && found && jinja::tts_span(jinja::tts_entries[at].value) == str(i);
    }
    for k in ["k", "k10000", "a"] {
        let found, at = jinja::tts_dict_find(d, k);
        ok = ok && !found;
    }
    check("every key of a large dictionary is found, none extra", ok);

    // the GGUF is not trusted: with keys in any order, a hit must be an entry of the dictionary
    let alphabet = "ab\t\n\xff\"{";
    var rng: u64 = 42;
    fn next() -> i64 {
        rng = rng * 6364136223846793005 + 1442695040888963407;
        return (rng >> 33) as! i64;
    }
    fn random_str(max_len: i64) -> u8[>..] {
        var r: u8[>..] = [];
        for _ in next() % (max_len + 1) { r.push(alphabet[next() % alphabet.len]); }
        return r;
    }
    ok = true;
    for _ in 20000 {
        jinja::tts_dicts_clear();
        jinja::tts_dict_begin("d");
        for j in next() % 8 { jinja::tts_dict_add(random_str(2), str(j)); }
        let key = random_str(2);
        let found, at = jinja::tts_dict_find(jinja::tts_dicts[0], key);
        if found { ok = ok && jinja::tts_span(jinja::tts_entries[at].key) == key; }
    }
    check("random keys in any order: every hit is an entry of the dictionary", ok);
    jinja::tts_dicts_clear();
    return checks_failed;
}

fn test_custom_marks() -> i64 {
    checks_failed = 0;
    let MARK_A: u32 = 2;
    let MARK_B: u32 = 4;
    let I = jinja::MARK_INPUT;
    var parts: jinja::Part[>..] = [];
    fn render_marked(tmpl: const u8[:]) {
        jinja::reset();
        let p = parse(tmpl);
        let c = jinja::new_ctx();
        set_json(c, "{\"a\": \"A\"}", MARK_A);
        jinja::set_var(c, "b", jinja::from_json("\"B\"", MARK_B));
        jinja::set_var(c, "ab", jinja::from_json("\"X\"", MARK_A | MARK_B));
        jinja::set_var(c, "i", jinja::from_json("\"I\"", jinja::MARK_INPUT));
        let rv = jinja::render(p, c);
        let r = jinja::vals[rv];
        parts.clear();
        for k in r.n { parts.push(jinja::parts[r.a + k]); }
    }
    fn one(what: const u8[:], tmpl: const u8[:], mark: u32) {
        render_marked(tmpl);
        check(what, parts.len == 1 && parts[0].mark == mark);
    }
    fn body() {
        render_marked("{{ a }}{{ a }}{{ b }}-{{ i }}");
        check("4 parts", parts.len == 4);
        if parts.len == 4 {
            check("same marks are merged", jinja::part_bytes(parts[0]) == "AA" && parts[0].mark == (I | MARK_A));
            check("different marks are not merged", jinja::part_bytes(parts[1]) == "B" && parts[1].mark == (I | MARK_B));
            check("template part has no mark", jinja::part_bytes(parts[2]) == "-" && parts[2].mark == 0);
            check("bool true is MARK_INPUT", jinja::part_bytes(parts[3]) == "I" && parts[3].mark == I);
        }
        one("common bits of a and ab", "{{ (a ~ ab) | replace('x', 'y') }}", I | MARK_A);
        one("a and b are still input", "{{ (a ~ b) | replace('x', 'y') }}", I);
        one("a and template is not input", "{{ (a ~ '-') | replace('x', 'y') }}", 0);
        render_marked("{{ ab | upper }}");
        check("one-to-one keeps the mark", parts.len == 1 && jinja::part_bytes(parts[0]) == "X" && parts[0].mark == (I | MARK_A | MARK_B));
    }
    exception::try<jinja::Fail>(body) { f => print("custom marks render failed: ", jinja::err); checks_failed++; };
    return checks_failed;
}

// test-jinja's "value_mark_input": strings marked recursively, none read from the JSON.
fn test_value_mark_input() -> i64 {
    checks_failed = 0;
    let MARK_A: u32 = 2;
    let MARK_B: u32 = 4;
    let I = jinja::MARK_INPUT;
    fn body() {
        jinja::reset();
        let p = parse("{{ a }}-{{ arr[0] }}{{ arr[1].k }}-{{ obj['__value__'] }}-{{ obj['__mark__'] }}");
        let c = jinja::new_ctx();
        let v = jinja::from_json("{\"a\": \"A\", \"arr\": [\"B\", {\"k\": \"C\"}], \"obj\": {\"__mark__\": 0, \"__value__\": \"X\"}}", I);
        jinja::mark_input(jinja::obj_get_name(v, "a"), MARK_A, 0);
        jinja::mark_input(jinja::obj_get_name(v, "arr"), MARK_B, 0);
        for k in jinja::obj_len(v) { jinja::obj_set(c.env, jinja::obj_key(v, k), jinja::obj_value(v, k)); }
        let rv = jinja::render(p, c);
        let r = jinja::vals[rv];
        check("6 parts", r.n == 6);
        if r.n == 6 {
            let q = jinja::parts[r.a..r.a + 6];
            check("string is marked", jinja::part_bytes(q[0]) == "A" && q[0].mark == (I | MARK_A));
            check("nested strings are marked", jinja::part_bytes(q[2]) == "BC" && q[2].mark == (I | MARK_B));
            check("__mark__ in JSON is ignored", jinja::part_bytes(q[4]) == "X" && q[4].mark == I);
            check("template part", jinja::part_bytes(q[5]) == "-0" && q[5].mark == 0);
        }
    }
    exception::try<jinja::Fail>(body) { f => print("value_mark_input render failed: ", jinja::err); checks_failed++; };
    return checks_failed;
}
