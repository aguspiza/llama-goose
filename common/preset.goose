// Model presets, as the server's router keeps them: each a name and a set
// of options with their values, read from an INI file, from the models of
// the download cache or of a directory, or from the command line, and
// turned into a child server's arguments. The options are the argument
// parser's (common/arg.goose), plus three a preset alone has.
// port-of: common/preset.cpp
import std;
import .arg;
import .download;
namespace preset;

let DEFAULT_NAME = "default";

extern fn c_path_sep() -> i64 = "lg_path_sep";
// dir / name as std::filesystem joins them (with its preferred separator)
fn join_path(dir: const u8[:], name: const u8[:]) -> u8[>..] {
    var out = str(dir);
    let sep = c_path_sep() as! u8;
    if out.len > 0 && out[out.len - 1] != '/' && out[out.len - 1] != sep { out.push(sep); }
    out.append(name);
    return out;
}
let LOAD_ON_STARTUP = "__PRESET_LOAD_ON_STARTUP";
let STOP_TIMEOUT = "__PRESET_STOP_TIMEOUT";
let DEDUP_CACHE_MODELS = "__PRESET_DEDUP_CACHE_MODELS";

struct Span { at: i64, len: i64 }

// An option of a preset: its option (an index into arg::opts, or -1 - i for
// the i-th preset-only one) and its value.
struct Entry { opt: i64, val: Span }

// A preset: its name and its entries, ents[at..at + n], in the order of
// their options' first names (std::map<common_arg, ...>).
struct Preset { name: Span, at: i64 = 0, n: i64 = 0 }

var text: u8[>..] = [];
var ents: Entry[>..] = [];

fn keep(s: const u8[:]) -> Span {
    let at = text.len;
    text.append(s);
    return Span { at: at, len: s.len };
}

fn get(s: Span) -> const u8[:] { text[s.at..s.at + s.len] }

fn name_of(p: Preset) -> const u8[:] { get(p.name) }

fn entries(p: Preset) -> const Entry[:] { ents[p.at..p.at + p.n] }

fn value(e: Entry) -> const u8[:] { get(e.val) }

// common_params_add_preset_options: the options a preset has and the command line has not
fn preset_only_name(i: i64) -> const u8[:] { if i == 0 { "load-on-startup" } else if i == 1 { "stop-timeout" } else { "dedup-cache-models" } }
fn preset_only_env(i: i64) -> const u8[:] { if i == 0 { LOAD_ON_STARTUP } else if i == 1 { STOP_TIMEOUT } else { DEDUP_CACHE_MODELS } }
let N_PRESET_ONLY = 3;

fn is_preset_only(opt: i64) -> bool { opt < 0 }

// An option's names, separated by spaces: the first sorts the options, the
// last is the one written (--long-form).
fn names(opt: i64) -> const u8[:] { if opt < 0 { preset_only_name(-1 - opt) } else { arg::get(arg::opts[opt].args) } }
fn neg_names(opt: i64) -> const u8[:] { if opt < 0 { "" } else { arg::get(arg::opts[opt].neg) } }
fn env_of(opt: i64) -> const u8[:] { if opt < 0 { preset_only_env(-1 - opt) } else { arg::get(arg::opts[opt].env) } }
// a flag: no value (value_hint == nullptr && value_hint_2 == nullptr)
fn is_flag(opt: i64) -> bool { opt >= 0 && (arg::opts[opt].kind == arg::Kind.Void || arg::opts[opt].kind == arg::Kind.Bool) }
fn two_values(opt: i64) -> bool { opt >= 0 && arg::opts[opt].kind == arg::Kind.StrStr }

fn first_word(s: const u8[:]) -> const u8[:] {
    var i = 0;
    while i < s.len && s[i] != ' ' { i++; }
    return s[..i];
}

fn last_word(s: const u8[:]) -> const u8[:] {
    var i = s.len;
    while i > 0 && s[i - 1] != ' ' { i--; }
    return s[i..];
}

fn rm_leading_dashes(s: const u8[:]) -> const u8[:] {
    var i = 0;
    while i < s.len && s[i] == '-' { i++; }
    return s[i..];
}

// strcmp: the order of std::map's keys
fn less(a: const u8[:], b: const u8[:]) -> bool {
    let n = min(a.len, b.len);
    for i in n {
        if a[i] != b[i] { return a[i] < b[i]; }
    }
    return a.len < b.len;
}

fn opt_less(a: i64, b: i64) -> bool { less(first_word(names(a)), first_word(names(b))) }

// The same key of std::map<common_arg, ...>: the same first name.
fn same_opt(a: i64, b: i64) -> bool { first_word(names(a)) == first_word(names(b)) }

// A preset of name and the entries given, each option once (its last
// value), sorted.
fn make(name: const u8[:], given: const Entry[:]) -> Preset {
    var sorted: Entry[>..] = [];
    for e in given {
        var at = sorted.len;
        var replaced = false;
        for s, k in sorted {
            if same_opt(s.opt, e.opt) { sorted[k] = e; replaced = true; break; }
            if opt_less(e.opt, s.opt) { at = k; break; }
        }
        guard !replaced else { continue; }
        sorted.push(e);
        var k = sorted.len - 1;
        while k > at { sorted[k] = sorted[k - 1]; k--; }
        sorted[at] = e;
    }
    let p = Preset { name: keep(name), at: ents.len, n: sorted.len };
    ents.append(sorted);
    return p;
}

fn renamed(p: Preset, name: const u8[:]) -> Preset { Preset { name: keep(name), at: p.at, n: p.n } }

// key_to_opt: an option by its name (without the dashes) or its environment
// variable (LLAMA_ARG_NO_ too, for an option with negated names); the last
// of the options with it, the preset-only ones after the others. -1 - N_PRESET_ONLY none.
let NONE = -100;
fn find_key(key: const u8[:]) -> i64 {
    var found = NONE;
    for o, k in arg::opts {
        if key_of(k, key) { found = k; }
    }
    for i in N_PRESET_ONLY {
        if key == preset_only_name(i) || key == preset_only_env(i) { found = -1 - i; }
    }
    return found;
}

fn key_of(k: i64, key: const u8[:]) -> bool {
    let o = arg::opts[k];
    let env = arg::get(o.env);
    if env.len > 0 && env == key { return true; }
    if env.len > 0 && o.neg.len > 0 && starts_with(env, "LLAMA_ARG_") && key == str("LLAMA_ARG_NO_", env["LLAMA_ARG_".len..]) { return true; }
    var hit = false;
    each_split(arg::get(o.args), ' ') { if rm_leading_dashes(it) == key { hit = true; } };
    each_split(arg::get(o.neg), ' ') { if rm_leading_dashes(it) == key { hit = true; } };
    return hit;
}

// The option of an environment variable, an entry of the preset (opt.env == env).
fn entry_by_env(p: Preset, env: const u8[:]) -> i64 {
    for e, i in entries(p) {
        let ev = env_of(e.opt);
        if ev.len > 0 && ev == env { return i; }
    }
    return -1;
}

// common_preset::set_option: the option of env given value; false if no
// option has env.
fn set_option(p: Preset, env: const u8[:], v: const u8[:]) -> Preset, bool {
    var given: Entry[>..] = [];
    given.append(entries(p));
    let i = entry_by_env(p, env);
    if i >= 0 {
        given[i].val = keep(v);
        return make(name_of(p), given), true;
    }
    let opt = find_key(env);
    guard opt != NONE else { return p, false; }
    given.push(Entry { opt: opt, val: keep(v) });
    return make(name_of(p), given), true;
}

fn unset_option(p: Preset, env: const u8[:]) -> Preset {
    let i = entry_by_env(p, env);
    guard i >= 0 else { return p; }
    var given: Entry[>..] = [];
    for e, k in entries(p) { if k != i { given.push(e); } }
    return make(name_of(p), given);
}

fn get_option(p: Preset, env: const u8[:], out: u8[>..]&) -> bool {
    let i = entry_by_env(p, env);
    guard i >= 0 else { return false; }
    out.clear();
    out.append(value(entries(p)[i]));
    return true;
}

// common_preset::merge: other's options over p's.
fn merge(p: Preset, other: Preset) -> Preset {
    var given: Entry[>..] = [];
    given.append(entries(p));
    given.append(entries(other));
    return make(name_of(p), given);
}

// common_preset::to_args: the command line, each argument ended by a NUL,
// after bin_path if given; the preset-only options left out, a flag whose
// value is false by its negated name (or left out).
fn to_args(p: Preset, bin_path: const u8[:], out: u8[>..]&) -> bool {
    if bin_path.len > 0 { out.append(bin_path); out.push(0); }
    for e in entries(p) {
        guard !is_preset_only(e.opt) else { continue; }
        guard !two_values(e.opt) else { return false; }
        if is_flag(e.opt) {
            if arg::is_falsey(value(e)) {
                let neg = neg_names(e.opt);
                guard neg.len > 0 else { continue; }
                out.append(last_word(neg));
                out.push(0);
                continue;
            }
            out.append(last_word(names(e.opt)));
            out.push(0);
            continue;
        }
        out.append(last_word(names(e.opt)));
        out.push(0);
        out.append(value(e));
        out.push(0);
    }
    return true;
}

// common_preset::to_ini
fn to_ini(p: Preset, out: u8[>..]&) {
    out.append(str("[", name_of(p), "]\n"));
    for e in entries(p) {
        out.append(rm_leading_dashes(last_word(names(e.opt))));
        out.append(" = ");
        for c in value(e) {
            if c == '\n' { out.append("\\\n"); } else { out.push(c); }
        }
        out.push('\n');
    }
    out.push('\n');
}

// A list of presets, sorted by name (std::map<std::string, common_preset>).
fn index_of(list: const Preset[:], name: const u8[:]) -> i64 {
    for p, i in list { if name_of(p) == name { return i; } }
    return -1;
}

// p into the list in its place by name, replacing one of the same name.
fn put(list: Preset[>..]&, p: Preset) {
    let i = index_of(list, name_of(p));
    if i >= 0 { list[i] = p; return; }
    var at = list.len;
    for q, k in list { if less(name_of(p), name_of(q)) { at = k; break; } }
    list.push(p);
    var k = list.len - 1;
    while k > at { list[k] = list[k - 1]; k--; }
    list[at] = p;
}

// common_preset_context::cascade: added's presets merged over those of
// base of the same name, the others added.
fn cascade(base: const Preset[:], added: const Preset[:]) -> Preset[>..] {
    var out: Preset[>..] = [];
    out.append(base);
    for p in added {
        let i = index_of(out, name_of(p));
        if i >= 0 { out[i] = merge(out[i], p); } else { put(out, p); }
    }
    return out;
}

// cascade(base, presets): each preset over base, under its name.
fn cascade_over(base: Preset, presets: const Preset[:]) -> Preset[>..] {
    var out: Preset[>..] = [];
    for p in presets { put(out, renamed(merge(base, p), name_of(p))); }
    return out;
}

// canonical_tag: a tag's quant ("-q4_k_m" or ".Q4_K_M" at its end), upper case
fn canonical_tag(tag: const u8[:]) -> u8[>..] {
    var i = tag.len;
    while i > 0 && is_tag_char(tag[i - 1]) { i--; }
    let start = if i > 0 && i < tag.len && (tag[i - 1] == '-' || tag[i - 1] == '.') { i } else { 0 };
    var out: u8[>..] = [];
    for c in tag[start..] { out.push(if c >= 'a' && c <= 'z' { c - 32 } else { c }); }
    return out;
}

fn is_tag_char(c: u8) -> bool { (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' }

// The INI file's sections, each with its keys and values, sorted by
// section and key (parse_ini_from_file's maps): a section that comes again
// starts empty. "" and false when it does not parse.
struct Kv { section: Span, key: Span, val: Span }

fn is_ident_start(c: u8) -> bool { (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' }
fn is_ident(c: u8) -> bool { is_ident_start(c) || (c >= '0' && c <= '9') || c == '.' || c == '-' }

fn parse_ini(s: const u8[:], kvs: Kv[>..]&, sections: Span[>..]&) -> bool {
    var section = keep(DEFAULT_NAME);
    var i = 0;
    let n = s.len;
    fn skip_ws() { while i < n && (s[i] == ' ' || s[i] == '\t') { i++; } }
    fn at_newline() -> bool { i < n && (s[i] == '\n' || s[i] == '\r') }
    fn eat_newline() { if i + 1 < n && s[i] == '\r' && s[i + 1] == '\n' { i += 2; } else if at_newline() { i++; } }
    // eol ::= ws comment? (newline / EOF)
    fn eol() -> bool {
        skip_ws();
        if i < n && (s[i] == ';' || s[i] == '#') { while i < n && !at_newline() { i++; } }
        guard i == n || at_newline() else { return false; }
        eat_newline();
        return true;
    }
    while i < n {
        let line = i;
        skip_ws();
        if i < n && s[i] == '[' && line == i {
            // header-line ::= "[" ws [^]]+ ws "]" eol
            i++;
            skip_ws();
            let a = i;
            while i < n && s[i] != ']' { i++; }
            guard i > a && i < n else { return false; }
            let name = s[a..i];
            i++;
            guard eol() else { return false; }
            section = keep(name);
            // parsed[section] = {}: a section that comes again forgets its keys
            var kept: Kv[>..] = [];
            for kv in kvs { if get(kv.section) != name { kept.push(kv); } }
            kvs.clear();
            kvs.append(kept);
            var known = false;
            for sec in sections { if get(sec) == name { known = true; } }
            if !known { sections.push(section); }
            continue;
        }
        i = line;
        if i < n && is_ident_start(s[i]) {
            // kv-line ::= ident ws "=" ws value eol
            let a = i;
            while i < n && is_ident(s[i]) { i++; }
            let key = s[a..i];
            skip_ws();
            if i < n && s[i] == '=' {
                i++;
                skip_ws();
                let v0 = i;
                // value ::= (!(ws ([;#] / newline / EOF)) .)*
                var v1 = i;
                while i < n {
                    var j = i;
                    while j < n && (s[j] == ' ' || s[j] == '\t') { j++; }
                    if j == n || s[j] == ';' || s[j] == '#' || s[j] == '\n' || s[j] == '\r' { break; }
                    i++;
                    v1 = i;
                }
                i = v1;
                guard eol() else { return false; }
                var replaced = false;
                for kv, k in kvs {
                    if get(kv.section) == get(section) && get(kv.key) == key { kvs[k].val = keep(s[v0..v1]); replaced = true; }
                }
                if !replaced { kvs.push(Kv { section: section, key: keep(key), val: keep(s[v0..v1]) }); }
                continue;
            }
            i = line;
        }
        // comment-line / blank-line
        guard eol() else { return false; }
    }
    return true;
}

// common_preset_context::load_from_ini: the presets of the file's sections,
// "*" the global one (into global); "" or the reason it fails.
fn load_from_ini(path: const u8[:], out: Preset[>..]&, global: Preset&) -> u8[>..] {
    var contents: u8[>..] = [];
    guard file_exists(path) else { return str("preset file does not exist: ", path); }
    guard read_file(path, contents) else { return str("failed to open server preset file: ", path); }
    var kvs: Kv[>..] = [];
    var sections: Span[>..] = [];
    guard parse_ini(contents, kvs, sections) else { return str("failed to parse server config file: ", path); }
    // the sections in their order (std::map), the default one with the keys before any header
    var names_sorted: u8[>..] = [];
    var order: i64[>..] = [];
    var all: Span[>..] = [];
    var has_default_keys = false;
    for kv in kvs { if get(kv.section) == DEFAULT_NAME { has_default_keys = true; } }
    if has_default_keys { all.push(keep(DEFAULT_NAME)); }
    for sec in sections { if get(sec) != DEFAULT_NAME || !has_default_keys { all.push(sec); } }
    var sorted: Span[>..] = [];
    for sec in all {
        var at = sorted.len;
        for q, k in sorted { if less(get(sec), get(q)) { at = k; break; } }
        sorted.push(sec);
        var k = sorted.len - 1;
        while k > at { sorted[k] = sorted[k - 1]; k--; }
        sorted[at] = sec;
    }
    for sec in sorted {
        var name = str(get(sec));
        if name.len == 0 { name = str(DEFAULT_NAME); }
        if name != "*" && name != DEFAULT_NAME {
            var colon = -1;
            for c, k in name { if c == ':' { colon = k; } }
            if colon >= 0 {
                let tag = str(name[colon + 1..]);
                let canon = canonical_tag(tag);
                if canon != tag {
                    let renamed_tag = str(name[..colon + 1], canon);
                    name = copy(renamed_tag);
                }
            }
        }
        // the section's keys in their order
        var keys: Kv[>..] = [];
        for kv in kvs {
            guard get(kv.section) == get(sec) else { continue; }
            var at = keys.len;
            for q, k in keys { if less(get(kv.key), get(q.key)) { at = k; break; } }
            keys.push(kv);
            var k = keys.len - 1;
            while k > at { keys[k] = keys[k - 1]; k--; }
            keys[at] = kv;
        }
        var given: Entry[>..] = [];
        for kv in keys {
            let key = get(kv.key);
            if key == "version" { continue; }
            let opt = find_key(key);
            guard opt != NONE else { return str("option '", key, "' not recognized in preset '", name, "'"); }
            if neg_names(opt).len > 0 {
                // a negated name reverses the value
                var neg = false;
                each_split(neg_names(opt), ' ') { if rm_leading_dashes(it) == key { neg = true; } };
                let v = if neg { if arg::is_truthy(get(kv.val)) { "false" } else { "true" } } else { get(kv.val) };
                given.push(Entry { opt: opt, val: keep(v) });
            } else {
                given.push(Entry { opt: opt, val: kv.val });
            }
        }
        guard !(name == DEFAULT_NAME && given.len == 0) else { continue; }
        let p = make(name, given);
        if name == "*" { global = p; } else { put(out, p); }
    }
    return "";
}

// load_from_cache: a preset for each cached model (repo:tag), its -hf
fn load_from_cache(out: Preset[>..]&) {
    var models: u8[>..] = [];
    download::cached_models(models);
    each_split(models, '\n') {
        if it.len > 0 {
            let p, ok = set_option(make(it, []), "LLAMA_ARG_HF_REPO", it);
            put(out, p);
        }
    };
}

// draft_prefixes: the sidecar files of a speculative draft
fn is_draft_file(fname: const u8[:]) -> bool { starts_with(fname, "mtp-") || starts_with(fname, "dspark-") || starts_with(fname, "dflash-") }
fn is_mmproj_file(fname: const u8[:]) -> bool { contains_bytes(fname, "mmproj") }

fn contains_bytes(s: const u8[:], sub: const u8[:]) -> bool {
    guard sub.len <= s.len else { return false; }
    for i in s.len - sub.len + 1 { if s[i..i + sub.len] == sub { return true; } }
    return false;
}

fn ends_with(s: const u8[:], suf: const u8[:]) -> bool { s.len >= suf.len && s[s.len - suf.len..] == suf }

fn replace_all(s: const u8[:], from: const u8[:], to: const u8[:]) -> u8[>..] {
    var out: u8[>..] = [];
    var i = 0;
    while i < s.len {
        if i + from.len <= s.len && s[i..i + from.len] == from { out.append(to); i += from.len; } else { out.push(s[i]); i++; }
    }
    return out;
}

// load_from_models_dir: a preset for each model of the directory, a GGUF
// file (its name without .gguf) or a subdirectory with one (its name, with
// its mmproj and draft files, the first shard of a split model); "" or the reason it fails.
fn load_from_models_dir(dir: const u8[:], out: Preset[>..]&) -> u8[>..] {
    guard is_dir(dir) else { return str("error: '", dir, "' does not exist or is not a directory\n"); }
    var names: u8[>..] = [];
    list_dir(dir, names);
    var found: Preset[>..] = [];
    each_split(names, '\n') { if it.len > 0 { scan_entry(dir, it, found); } };
    for p in found { put(out, p); }
    return "";
}

// A directory's entry: a model file, or a subdirectory with one.
fn scan_entry(dir: const u8[:], name: const u8[:], found: Preset[>..]&) {
    let full = join_path(dir, name);
    if is_dir(full) {
        var model: u8[>..] = [];
        var first_shard: u8[>..] = [];
        var mmproj: u8[>..] = [];
        var draft: u8[>..] = [];
        var files: u8[>..] = [];
        list_dir(full, files);
        each_split(files, '\n') {
            let f = join_path(full, it);
            if it.len > 0 && ends_with(it, ".gguf") && !is_dir(f) {
                if is_mmproj_file(it) { mmproj.clear(); mmproj.append(f); }
                else if is_draft_file(it) { if draft.len == 0 { draft.append(f); } }
                else if contains_bytes(it, "-00001-of-") { first_shard.clear(); first_shard.append(f); }
                else { model.clear(); model.append(f); }
            }
        };
        let path = if first_shard.len > 0 { first_shard[..] } else { model[..] };
        guard path.len > 0 else { return; }
        var p, ok = set_option(make(name, []), "LLAMA_ARG_MODEL", path);
        if mmproj.len > 0 { p, ok = set_option(p, "LLAMA_ARG_MMPROJ", mmproj); }
        if draft.len > 0 { p, ok = set_option(p, "LLAMA_ARG_SPEC_DRAFT_MODEL", draft); }
        put(found, p);
        return;
    }
    guard ends_with(name, ".gguf") && !is_mmproj_file(name) && !is_draft_file(name) else { return; }
    let p, ok = set_option(make(replace_all(name, ".gguf", ""), []), "LLAMA_ARG_MODEL", full);
    put(found, p);
}

// load_from_args (common_params_to_map): the options of the command line,
// args[0] the program; "" or the reason it fails.
fn load_from_args(args: const u8[:][>..]&, out: Preset&) -> u8[>..] {
    var given: Entry[>..] = [];
    var i = 1;
    while i < args.len {
        var a = str(args[i]);
        if starts_with(a, "--") { for k in a.len { if a[k] == '_' { a[k] = '-'; } } }
        let k, positive = arg::find_opt(a);
        guard k >= 0 else { return str("error: invalid argument: ", a); }
        let o = arg::opts[k];
        var v: u8[>..] = [];
        match o.kind {
            Void, Bool => { v.append(if positive { "1" } else { "0" }); },
            Int, Str => {
                guard i + 1 < args.len else { return "expected value for argument"; }
                i++;
                v.append(args[i]);
            },
            StrStr => { return "error: argument with 2 values is not yet supported\n"; },
        }
        given.push(Entry { opt: k, val: keep(v) });
        i++;
    }
    out = make(DEFAULT_NAME, given);
    return "";
}
