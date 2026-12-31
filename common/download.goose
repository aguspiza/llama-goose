// llama.cpp's model downloads from Hugging Face: -hf <user>/<model>[:quant]
// (with -hff, -hft and --offline) picks the repository's GGUF file for the
// quant (Q4_K_M, then Q8_0, then the first, when none is given), with all
// its split parts and, for the programs that take one, its mmproj, and
// downloads them into the Hugging Face cache that huggingface_hub shares
// (blobs by their hash, linked from the commit's snapshot). A file already
// there is not downloaded again; with --offline, or when the Hub cannot be
// reached, the cached snapshot is used. The requests go through libcurl,
// loaded when the first one is made.
// Not ported: the cache's lock files (two programs downloading the same
// file at once), downloads from a plain URL (-mu), Docker registries, the
// repository's preset.ini and the speculative-decoding sidecars.
// port-of: common/download.cpp (common_download_get_hf_plan, find_best_model, find_best_sibling, get_gguf_split_info, common_download_file_single_online, common_list_cached_models, common_download_resolve_path, common_remote_get_content), common/hf-cache.cpp, common/arg.cpp (common_models_handler_apply), common/common.cpp (common_get_model_endpoint)
// port-of: common/http.h (common_http_format_host, common_http_parse_url, common_http_resolve_location)
import std;
import os;
import base64;
import .jdoc;

namespace download;

extern fn c_request(url: const u8[:], header_lines: const u8[:], head: i64, path: const u8[:], resume_from: i64, bar: i64) -> i64 = "common_http_request";
extern fn c_get_pinned(url: const u8[:], header_lines: const u8[:], resolve: const u8[:], max_size: i64, timeout: i64) -> i64 = "common_http_get_pinned";
extern fn c_body(out: u8[:]) -> i64 = "common_http_body";
extern fn c_headers(out: u8[:]) -> i64 = "common_http_headers";
extern fn c_error(out: u8[:]) -> i64 = "common_http_error";
extern fn c_file_size(path: const u8[:]) -> i64 = "common_file_size";
extern fn c_symlink(target: const u8[:], link: const u8[:]) -> i64 = "common_symlink";
extern fn c_link_target(path: const u8[:], out: u8[:]) -> i64 = "common_link_target";
// A router's download child: each file's progress told to the router (to file, a FILE *,
// each line after prefix), and the router's stop
extern fn report_to(file: u64, prefix: const u8[:]) = "common_http_report_to";
extern fn c_report(url: const u8[:], downloaded: i64, total: i64, throttled: i64) = "common_http_report";
extern fn cancel() = "common_http_cancel";
extern fn c_cancelled() -> i64 = "common_http_cancelled";

let PARTIAL_SUFFIX = ".downloadInProgress";

// The flags, as common/arg sets them.
var hf_repo: u8[>..] = [];      // -hf <user>/<model>[:quant]
var hf_file: u8[>..] = [];      // -hff: this file of the repository
var hf_token: u8[>..] = [];     // -hft, or HF_TOKEN
var offline = false;            // --offline

fn fail(msg: const u8[:]) {
    write_stderr(str("error: ", msg, "\n"));
    exit(1);
}

// The Hub's address: MODEL_ENDPOINT, HF_ENDPOINT, or huggingface.co; with
// a '/' at the end.
fn endpoint() -> u8[>..] {
    var e: u8[>..] = [];
    if !env("MODEL_ENDPOINT", e) || e.len == 0 {
        e.clear();
        if !env("HF_ENDPOINT", e) || e.len == 0 { e.clear(); e.append("https://huggingface.co/"); }
    }
    if e[e.len - 1] != '/' { e.push('/'); }
    return e;
}

// The Hugging Face cache, where huggingface_hub keeps it.
fn cache_dir() -> u8[>..] {
    var v: u8[>..] = [];
    if env("LLAMA_CACHE", v) && v.len > 0 { return v; }
    v.clear();
    if env("HF_HUB_CACHE", v) && v.len > 0 { return v; }
    v.clear();
    if env("HUGGINGFACE_HUB_CACHE", v) && v.len > 0 { return v; }
    v.clear();
    if env("HF_HOME", v) && v.len > 0 { v.append("/hub"); return v; }
    v.clear();
    if env("XDG_CACHE_HOME", v) && v.len > 0 { v.append("/huggingface/hub"); return v; }
    v.clear();
    if (env("USERPROFILE", v) && v.len > 0) || (env("HOME", v) && v.len > 0) {
        v.append("/.cache/huggingface/hub");
        return v;
    }
    fail("Failed to determine HF cache directory");
    return v;
}

// The directory at path and those above it.
fn make_dirs(path: const u8[:]) {
    for c, i in path {
        if (c == '/' || c == '\\') && i > 0 && path[i - 1] != ':' { make_dir(path[..i]); }
    }
    make_dir(path);
}

fn parent(path: const u8[:]) -> const u8[:] {
    var end = 0;
    for c, i in path { if c == '/' || c == '\\' { end = i; } }
    return path[..end];
}

fn is_hex(s: const u8[:], n: i64) -> bool {
    guard s.len == n else { return false; }
    for c in s {
        guard (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F') else { return false; }
    }
    return true;
}

// A path inside the snapshot: relative, without "." or ".." parts.
fn is_valid_subpath(p: const u8[:]) -> bool {
    guard p.len > 0 && p[0] != '/' && p[0] != '\\' && find(p, ":") < 0 && find(p, "\\") < 0 else { return false; }
    var ok = true;
    each_split(p, '/') { if it.len == 0 || it == "." || it == ".." { ok = false; } };
    return ok;
}

// The request headers, with the token when it is one of the Hub's.
fn request_headers(json: bool) -> u8[>..] {
    var h: u8[>..] = [];
    h.append("User-Agent: llama-goose\n");
    if json { h.append("Accept: application/json\n"); }
    if starts_with(hf_token, "hf_") { h.append(str("Authorization: Bearer ", hf_token, "\n")); }
    return h;
}

fn last_error() -> u8[>..] {
    var e: u8[>..] = [];
    e.resize(512, 0);
    let n = c_error(e);
    e.resize(n, 0);
    return e;
}

fn last_body() -> u8[>..] {
    var b: u8[>..] = [];
    let n = c_body(b[..]);
    b.resize(n, 0);
    c_body(b);
    return b;
}

// The value of the last response's header name (case-insensitive), less
// the blanks around it, and whether it has one.
fn last_header(name: const u8[:]) -> u8[>..], bool {
    var hs: u8[>..] = [];
    let n = c_headers(hs[..]);
    hs.resize(n, 0);
    c_headers(hs);
    var v: u8[>..] = [];
    var at = 0;
    while at < hs.len {
        var e = at;
        while e < hs.len && hs[e] != '\n' { e++; }
        let line = hs[at..e];
        at = e + 1;
        guard line.len > name.len && line[name.len] == ':' else { continue; }
        var same = true;
        for c, i in name { if ascii_lower(line[i]) != ascii_lower(c) { same = false; } }
        guard same else { continue; }
        var s = name.len + 1;
        var t = line.len;
        while s < t && (line[s] == ' ' || line[s] == '\t') { s++; }
        while t > s && (line[t - 1] == '\r' || line[t - 1] == ' ' || line[t - 1] == '\t') { t--; }
        v.append(line[s..t]);
        return v, true;
    }
    return v, false;
}

fn ascii_lower(c: u8) -> u8 { if c >= 'A' && c <= 'Z' { c - 'A' + 'a' } else { c } }

// common_http_format_host: an IPv6 literal host in brackets, for a URL.
fn format_host(host: const u8[:]) -> u8[>..] {
    return if find(host, ":") >= 0 { str("[", host, "]") } else { str(host) };
}

// What is wrong with a URL, or with a request: none, a runtime_error (a
// server's 500) or an invalid_argument (its 400).
enum UrlError { None, Runtime, InvalidArgument }

// std::stoi as common_http_parse_url uses it: the leading blanks, a sign
// and the digits; no digits are an invalid_argument, a number out of an
// int's range an out_of_range (a logic_error: a runtime 500 for the server).
fn stoi(s: const u8[:]) -> i64, UrlError {
    var i = 0;
    while i < s.len && (s[i] == ' ' || (s[i] >= '\t' && s[i] <= '\r')) { i++; }
    var neg = false;
    if i < s.len && (s[i] == '+' || s[i] == '-') { neg = s[i] == '-'; i++; }
    var v = 0;
    var digits = 0;
    while i < s.len && s[i] >= '0' && s[i] <= '9' {
        if v < 1 << 40 { v = v * 10 + (s[i] - '0'); }
        i++;
        digits++;
    }
    guard digits > 0 else { return 0, UrlError.InvalidArgument; }
    let n = if neg { -v } else { v };
    guard n >= -2147483648 && n <= 2147483647 else { return 0, UrlError.Runtime; }
    return n, UrlError.None;
}

// common_http_parse_url: a URL's scheme, user info ("user:password", empty
// when it has none), host (an IPv6 literal without its brackets), port
// and path; what is wrong with it in err, with its kind.
fn parse_url(url: const u8[:], err: u8[>..]&) -> u8[>..], u8[>..], u8[>..], i64, u8[>..], UrlError {
    var scheme: u8[>..] = [];
    var auth: u8[>..] = [];
    var host: u8[>..] = [];
    var path: u8[>..] = [];
    let se = find(url, "://");
    guard se >= 0 else {
        err.append("invalid URL: no scheme");
        return scheme, auth, host, 0, path, UrlError.Runtime;
    }
    scheme.append(url[..se]);
    guard scheme == "http" || scheme == "https" else {
        err.append(str("unsupported URL scheme: ", scheme));
        return scheme, auth, host, 0, path, UrlError.Runtime;
    }
    var r0 = se + 3;
    let at = find(url[r0..], "@");
    if at >= 0 {
        auth.append(url[r0..r0 + at]);
        if find(auth, ":") < 0 { auth.push(':'); }
        r0 += at + 1;
    }
    let slash = find(url[r0..], "/");
    let hp = if slash >= 0 { url[r0..r0 + slash] } else { url[r0..] };
    path.append(if slash >= 0 { url[r0 + slash..] } else { "/" });
    var ps = hp.len;                    // where the port starts in hp: none
    if hp.len > 0 && hp[0] == '[' {
        let close = find(hp, "]");
        guard close >= 0 else {
            err.append(str("invalid IPv6 URL authority: ", hp));
            return scheme, auth, host, 0, path, UrlError.Runtime;
        }
        if close + 1 < hp.len && hp[close + 1] == ':' { ps = close + 2; }
        host.append(hp[1..close]);
    } else {
        let colon = find(hp, ":");
        if colon >= 0 { ps = colon + 1; }
        host.append(if colon >= 0 { hp[..colon] } else { hp });
    }
    var port = if scheme == "http" { 80 } else { 443 };
    if ps < hp.len {
        let n, e = stoi(hp[ps..]);
        guard e == UrlError.None else {
            err.append("stoi");
            return scheme, auth, host, 0, path, e;
        }
        port = n;
    }
    return scheme, auth, host, port, path, UrlError.None;
}

// common_http_resolve_location: a redirect's Location against the URL it
// came from (a URL parsed already).
fn resolve_location(base_url: const u8[:], location: const u8[:]) -> u8[>..] {
    guard find(location, "://") < 0 else { return str(location); }
    var err: u8[>..] = [];
    let scheme, auth, host, port, bpath, e = parse_url(base_url, err);
    if starts_with(location, "//") { return str(scheme, ":", location); }
    let origin = str(scheme, "://", format_host(host), ":", port);
    let q = find(bpath, "?");
    let path = if q >= 0 { bpath[..q] } else { bpath[..] };
    if location.len > 0 && location[0] == '/' { return str(origin, location); }
    if location.len > 0 && location[0] == '?' { return str(origin, path, location); }
    return str(origin, path[..rfind(path, "/") + 1], location);
}

// common_remote_get_content with a resolve_host: a GET of url, its body
// into out, each hop's host given to R, which gives the address to
// connect to (or fails), and so the redirects followed here, 5 at most.
// The body is kept to max_size bytes (more fails the request), and
// timeout seconds without data fail it. The status; what went wrong in
// err (the status then -1), with its kind. The requests send no token.
fn remote_get_content<R>(url: const u8[:], max_size: i64, timeout: i64, out: u8[>..]&, err: u8[>..]&) -> i64, UrlError {
    var cur: u8[>..] = [];
    cur.append(url);
    for n_redirects in 1 << 30 {
        let scheme, auth, host, port, path, e = parse_url(cur, err);
        guard e == UrlError.None else { return -1, e; }
        guard host.len > 0 else {
            err.append("error: invalid URL format");
            return -1, UrlError.Runtime;
        }
        let addr = R(host);
        var h: u8[>..] = [];
        h.append("User-Agent: llama-goose\n");
        if auth.len > 0 {
            var b: u8[>..] = [];
            base64::encode(b, auth);
            h.append(str("Authorization: Basic ", b, "\n"));
        }
        // the URL as httplib sends it: the host and port, then the path
        let status = c_get_pinned(str(scheme, "://", format_host(host), ":", port, path), h,
                                  str(host, ":", port, ":", format_host(addr)), max_size, timeout);
        guard status >= 0 else {
            err.append("error: cannot make GET request");
            return -1, UrlError.Runtime;
        }
        if status >= 300 && status < 400 {
            let loc, has = last_header("Location");
            if has {
                guard n_redirects < 5 else {
                    err.append("error: too many redirects");
                    return -1, UrlError.Runtime;
                }
                let next = resolve_location(cur, loc);
                cur = copy(next);
                continue;
            }
        }
        out.append(last_body());
        return status, UrlError.None;
    }
    return -1, UrlError.Runtime;
}

// GET url's JSON into jdoc: the root value, or -1 (the error is logged).
fn api_get(url: const u8[:]) -> i64 {
    let status = c_request(url, request_headers(true), 0, "", 0, 0);
    guard status >= 0 else {
        write_stderr(str("api_get: error: ", last_error(), "\n"));
        return -1;
    }
    let body = last_body();
    guard status == 200 else {
        jdoc::reset();
        let e = jdoc::parse(body);
        let msg = if e >= 0 && jdoc::is_str(jdoc::get(e, "error")) { jdoc::str_of(jdoc::get(e, "error")) } else { body[..] };
        write_stderr(str("api_get: error: GET failed (", status, "): ", msg, "\n"));
        return -1;
    }
    jdoc::reset();
    let root = jdoc::parse(body);
    if root < 0 { write_stderr("api_get: JSON error\n"); }
    return root;
}

// A file of the repository: its path in the repository, where it goes
// (local: the blob, or the snapshot entry when there is no hash or it is
// there already), the snapshot entry, its URL and its hash, all as spans
// of text.
struct Span { at: i64 = 0, n: i64 = 0 }
struct File { path: Span, local: Span, final: Span, url: Span, oid: Span }

var text: u8[>..] = [];
var files: File[>..] = [];

fn keep(s: const u8[:]) -> Span {
    let at = text.len;
    text.append(s);
    return Span { at: at, n: s.len };
}

fn get(s: Span) -> const u8[:] { text[s.at..s.at + s.n] }

fn repo_folder(repo: const u8[:]) -> u8[>..] {
    var f: u8[>..] = [];
    f.append("models--");
    for c in repo { if c == '/' { f.append("--"); } else { f.push(c); } }
    return f;
}

// The branch's commit (main, or the first), kept in the cache's refs/.
fn repo_commit(repo: const u8[:], repo_path: const u8[:]) -> u8[>..] {
    var commit: u8[>..] = [];
    let root = api_get(str(endpoint(), "api/models/", repo, "/refs"));
    guard root >= 0 else { return commit; }
    let branches = jdoc::get(root, "branches");
    guard jdoc::is_arr(branches) else {
        write_stderr(str("get_repo_commit: missing 'branches' for '", repo, "'\n"));
        return commit;
    }
    var name: u8[>..] = [];
    for k in 0..jdoc::len(branches) {
        let b = jdoc::at(branches, k);
        let n = jdoc::get(b, "name");
        let c = jdoc::get(b, "targetCommit");
        guard jdoc::is_str(n) && jdoc::is_str(c) else { continue; }
        guard is_hex(jdoc::str_of(c), 40) else { continue; }
        guard is_valid_subpath(jdoc::str_of(n)) else { continue; }
        if jdoc::str_of(n) == "main" || name.len == 0 {
            name.clear(); name.append(jdoc::str_of(n));
            commit.clear(); commit.append(jdoc::str_of(c));
            if name == "main" { break; }
        }
    }
    guard commit.len > 0 else {
        write_stderr(str("get_repo_commit: no valid branch for '", repo, "'\n"));
        return commit;
    }
    let ref_path = str(repo_path, "/refs/", name);
    make_dirs(parent(ref_path));
    write_file_atomic(ref_path, commit);
    return commit;
}

// The repository's files, from the Hub, into files.
fn repo_files(repo: const u8[:], repo_path: const u8[:]) {
    let commit = repo_commit(repo, repo_path);
    guard commit.len > 0 else {
        write_stderr(str("get_repo_files: failed to resolve commit for ", repo, "\n"));
        return;
    }
    let ep = endpoint();
    let root = api_get(str(ep, "api/models/", repo, "/tree/", commit, "?recursive=true"));
    guard jdoc::is_arr(root) else { return; }
    for k in 0..jdoc::len(root) {
        let item = jdoc::at(root, k);
        guard jdoc::get_str(item, "type", "") == "file" && jdoc::is_str(jdoc::get(item, "path")) else { continue; }
        let path = jdoc::str_of(jdoc::get(item, "path"));
        guard is_valid_subpath(path) else {
            write_stderr(str("get_repo_files: skip invalid path: ", path, "\n"));
            continue;
        }
        let lfs = jdoc::get(item, "lfs");
        let oid = if jdoc::is_obj(lfs) { jdoc::get_str(lfs, "oid", "") } else { jdoc::get_str(item, "oid", "") };
        guard oid.len == 0 || is_hex(oid, 40) || is_hex(oid, 64) else { continue; }
        let final = str(repo_path, "/snapshots/", commit, "/", path);
        let local: u8[>..] = if oid.len > 0 && !file_exists(final) { str(repo_path, "/blobs/", oid) } else { copy(final) };
        files.push(File { path: keep(path), local: keep(local), final: keep(final),
                          url: keep(str(ep, repo, "/resolve/", commit, "/", path)), oid: keep(oid) });
    }
}

// The cached snapshot's files (of refs/main, or the first ref), into files.
fn cached_files(repo_path: const u8[:]) {
    var refs: u8[>..] = [];
    guard list_dir(str(repo_path, "/refs"), refs) else { return; }
    var commit: u8[>..] = [];
    each_split(refs, '\n') {
        var c: u8[>..] = [];
        if it.len > 0 && read_file(str(repo_path, "/refs/", it), c) {
            let first, rest, has_more = split_once(c, '\n');
            let line = trim(first);
            if is_hex(line, 40) && (it == "main" || commit.len == 0) { commit.clear(); commit.append(line); }
        }
    };
    guard commit.len > 0 else { return; }
    let snap = str(repo_path, "/snapshots/", commit);
    var dirs: u8[>..] = [];
    dirs.push(0);
    while dirs.len > 0 {
        // the directories still to list, NUL-ended, relative to snap
        var end = dirs.len - 1;
        var start = end;
        while start > 0 && dirs[start - 1] != 0 { start -= 1; }
        let rel = str(dirs[start..end]);
        dirs.resize(start, 0);
        var names: u8[>..] = [];
        let dir: u8[>..] = if rel.len > 0 { str(snap, "/", rel) } else { str(snap) };
        guard list_dir(dir, names) else { continue; }
        each_split(names, '\n') {
            if it.len > 0 {
                let r = if rel.len > 0 { str(rel, "/", it) } else { str(it) };
                let full = str(snap, "/", r);
                if is_dir(full) { dirs.append(r); dirs.push(0); }
                else { files.push(File { path: keep(r), local: keep(full), final: keep(full), url: keep(""), oid: keep("") }); }
            }
        };
    }
}

// is_valid_repo_id: owner/name of [A-Za-z0-9_], a [/.-] between two of them, one '/'
fn is_valid_repo_id(r: const u8[:]) -> bool {
    guard r.len > 0 && r.len <= 256 else { return false; }
    var slash = 0;
    var special = true;
    for c in r {
        if (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' { special = false; }
        else if c == '/' || c == '.' || c == '-' {
            guard !special else { return false; }
            if c == '/' { slash++; }
            special = true;
        } else { return false; }
    }
    return !special && slash == 1;
}

// common_list_cached_models: each cached repository's models (a file that
// is the first of its split, with a tag, not a sidecar), "repo:tag" a line
// each, once, in the cache's order.
fn cached_models(out: u8[>..]&) {
    let cache = cache_dir();
    var repos: u8[>..] = [];
    guard is_dir(cache) && list_dir(cache, repos) else { return; }
    each_split(repos, '\n') { if it.len > 0 { cached_repo_models(cache, it, out); } };
    files.clear();
}

// A cache folder's models into out, those not there yet.
fn cached_repo_models(cache: const u8[:], folder: const u8[:], out: u8[>..]&) {
    guard starts_with(folder, "models--") && is_dir(str(cache, "/", folder, "/snapshots")) else { return; }
    var repo: u8[>..] = [];
    var i = "models--".len;
    while i < folder.len {
        if i + 1 < folder.len && folder[i] == '-' && folder[i + 1] == '-' { repo.push('/'); i += 2; } else { repo.push(folder[i]); i++; }
    }
    guard is_valid_repo_id(repo) else { return; }
    files.clear();
    cached_files(str(cache, "/", folder));
    for f in files {
        let sp = split_info(get(f.path));
        let prefix = get(sp.prefix);
        guard sp.index == 1 && sp.tag.n > 0 else { continue; }
        guard find(prefix, "mmproj") < 0 && find(prefix, "mtp-") < 0 && find(prefix, "dflash-") < 0 &&
              find(prefix, "eagle3-") < 0 && find(prefix, "dspark-") < 0 else { continue; }
        let line = str(repo, ":", get(sp.tag));
        var dup = false;
        each_split(out, '\n') { if it == line { dup = true; } };
        guard !dup else { continue; }
        out.append(line);
        out.push('\n');
    }
}

// common_download_resolve_path: the cached file of a model (repo[:tag]) the
// way -hf picks it, without the network; "" if it is not in the cache.
fn cached_path(repo_tag: const u8[:]) -> u8[>..] {
    var repo = str(repo_tag);
    var tag: u8[>..] = [];
    let c = rfind(repo_tag, ":");
    if c >= 0 { repo.resize(c, 0); tag.append(repo_tag[c + 1..]); }
    files.clear();
    cached_files(str(cache_dir(), "/", repo_folder(repo)));
    let i = best_model(tag);
    let path = if i >= 0 { str(get(files[i].local)) } else { str("") };
    files.clear();
    return path;
}

// The mmproj the cache holds beside the model of a repo (and tag) for
// llama.cpp's offline -hf: "" without one.
fn cached_mmproj(repo_tag: const u8[:]) -> u8[>..] {
    var repo = str(repo_tag);
    var tag: u8[>..] = [];
    let c = rfind(repo_tag, ":");
    if c >= 0 { repo.resize(c, 0); tag.append(repo_tag[c + 1..]); }
    files.clear();
    cached_files(str(cache_dir(), "/", repo_folder(repo)));
    let i = best_model(tag);
    let m = if i >= 0 { best_sibling(get(files[i].path), "mmproj") } else { -1 };
    let path = if m >= 0 { str(get(files[m].local)) } else { str("") };
    files.clear();
    return path;
}

// common_download_sidecars: what a download pulls beside a model, by name, the
// keyword of its files, and whether it is a draft (which resolves at the tag)
let SIDECAR_NAMES = ["mmproj", "mtp", "dflash", "eagle3", "dspark"];
let SIDECAR_KEYWORDS = ["mmproj", "mtp-", "dflash-", "eagle3-", "dspark-"];
let SIDECAR_DRAFT = [false, true, true, true, true];

// common_download_split_repo_tag: repo[:tag], the repository before the first ':', the tag after
// the last; false (llama.cpp's invalid_argument) unless the repository is two parts at a '/'
let INVALID_REPO = "error: invalid HF repo format, expected <user>/<model>[:quant]\n";

fn split_repo_tag(repo_tag: const u8[:], repo: u8[>..]&, tag: u8[>..]&) -> bool {
    repo.clear();
    tag.clear();
    let first = find(repo_tag, ":");
    let last = rfind(repo_tag, ":");
    if first >= 0 { repo.append(repo_tag[..first]); tag.append(repo_tag[last + 1..]); } else { repo.append(repo_tag); }
    var slashes = 0;
    for c in repo { if c == '/' { slashes++; } }
    return slashes == 1;
}

// common_download_get_hf_plan over the cache (offline) of repo, into files:
// preset.ini when there is one, else the model of the tag (its split parts,
// the first first) and each sidecar wanted.
struct Plan { preset: i64 = -1, primary: i64 = -1, side: i64[5] = [-1, -1, -1, -1, -1], parts: i64[>..] = [] }

fn cached_plan(repo: const u8[:], tag: const u8[:], want: const bool[:]) -> Plan { plan_of(repo, tag, want, false) }

// common_download_get_hf_plan: the Hub's files when online (the cache's if it cannot be reached), else the cache's
fn plan_of(repo: const u8[:], tag: const u8[:], want: const bool[:], online: bool) -> Plan {
    var plan = Plan {};
    files.clear();
    text.clear();
    let repo_path = str(cache_dir(), "/", repo_folder(repo));
    if online { repo_files(repo, repo_path); }
    if files.len == 0 { cached_files(repo_path); }
    guard files.len > 0 else { return plan; }
    for f, i in files { if get(f.path) == "preset.ini" { plan.preset = i; return plan; } }
    plan.primary = best_model(tag);
    var want_draft = false;
    for w, k in want { if w && SIDECAR_DRAFT[k] { want_draft = true; } }
    if plan.primary < 0 && !want_draft {
        write_stderr(str("common_download_get_hf_plan: no GGUF files found in repository ", repo, "\n"));
        list_ggufs();
        return plan;
    }
    let primary_path = if plan.primary >= 0 { get(files[plan.primary].path) } else { "" };
    if plan.primary >= 0 {
        let sp = split_info(primary_path);
        if sp.count <= 1 {
            plan.parts.push(plan.primary);
        } else {
            for f, i in files {
                let si = split_info(get(f.path));
                if si.count == sp.count && get(si.prefix) == get(sp.prefix) { plan.parts.push(i); }
            }
        }
    }
    for w, k in want {
        guard w else { continue; }
        if SIDECAR_DRAFT[k] { plan.side[k] = best_sibling(primary_path, SIDECAR_KEYWORDS[k], tag); }
        else if plan.primary >= 0 { plan.side[k] = best_sibling(primary_path, SIDECAR_KEYWORDS[k]); }
    }
    var has_draft = false;
    for k in 5 { if SIDECAR_DRAFT[k] && plan.side[k] >= 0 { has_draft = true; } }
    if plan.primary < 0 && !has_draft {
        write_stderr(str("common_download_get_hf_plan: no GGUF files found in repository ", repo, "\n"));
        list_ggufs();
    }
    return plan;
}

// The full path a symbolic link at path leads to, "" when it is not one.
fn link_target(path: const u8[:]) -> u8[>..] {
    var buf: u8[>..] = [];
    buf.resize(4096, 0);
    let n = c_link_target(path, buf);
    buf.resize(n, 0);
    return buf;
}

// fs::remove_all: path and all it holds (a link, not what it leads to); the
// number of entries removed. The directories found are emptied deepest first.
fn remove_all(path: const u8[:]) -> i64 {
    var n = 0;
    guard is_dir(path) && link_target(path).len == 0 else { return if delete_file(path) { 1 } else { 0 }; }
    var todo: u8[>..] = [];       // the directories still to list, NUL-ended
    var dirs: u8[>..] = [];       // every directory, parents before children
    todo.append(path);
    todo.push(0);
    while todo.len > 0 {
        var start = todo.len - 1;
        while start > 0 && todo[start - 1] != 0 { start -= 1; }
        let dir = str(todo[start..todo.len - 1]);
        todo.resize(start, 0);
        dirs.append(dir);
        dirs.push(0);
        var names: u8[>..] = [];
        guard list_dir(dir, names) else { continue; }
        each_split(names, '\n') {
            if it.len > 0 {
                let full = str(dir, "/", it);
                if is_dir(full) && link_target(full).len == 0 { todo.append(full); todo.push(0); }
                else if delete_file(full) { n++; }
            }
        };
    }
    let all = split_nul(dirs);
    var k = all.len;
    while k > 0 {
        k--;
        if delete_dir(all[k]) { n++; }
    }
    return n;
}

// hf_cache::remove_cached_repo: the repository's folder
fn remove_cached_repo(repo: const u8[:]) -> bool {
    guard is_valid_repo_id(repo) else {
        write_stderr(str("remove_cached_repo: invalid repository: ", repo, "\n"));
        return false;
    }
    return remove_all(str(cache_dir(), "/", repo_folder(repo))) > 0;
}

// remove_snapshot_entries: the snapshot entries of repo (each NUL-ended in
// entries), then the blobs no remaining entry leads to
fn remove_snapshot_entries(repo: const u8[:], entries: const u8[:]) -> bool {
    var blobs: u8[>..] = [];
    for e in split_nul(entries) {
        let t = link_target(e);
        if t.len > 0 { blobs.append(t); blobs.push(0); }
    }
    for e in split_nul(entries) {
        if !delete_file(e) { write_stderr(str("remove_snapshot_entries: failed to remove ", e, "\n")); }
    }
    guard blobs.len > 0 else { return true; }
    var referenced: u8[>..] = [];
    files.clear();
    text.clear();
    cached_files(str(cache_dir(), "/", repo_folder(repo)));
    for f in files {
        let t = link_target(get(f.local));
        if t.len > 0 { referenced.append(t); referenced.push(0); }
    }
    files.clear();
    let still = split_nul(referenced);
    for b in split_nul(blobs) {
        if !still.contains(b) && !delete_file(b) { write_stderr(str("remove_snapshot_entries: failed to remove blob ", b, "\n")); }
    }
    return true;
}

// The NUL-ended strings of s.
fn split_nul(s: const u8[:]) -> const u8[:][>..] {
    var out: const u8[:][>..] = [];
    var start = 0;
    for c, i in s { if c == 0 { out.push(s[start..i]); start = i + 1; } }
    return out;
}

// common_download_remove: a model's files in the cache, its whole repository
// without a tag; with one, the files of that tag that no other tag loads
fn remove(repo_tag: const u8[:]) -> bool {
    var repo: u8[>..] = [];
    var tag: u8[>..] = [];
    guard split_repo_tag(repo_tag, repo, tag) else { return false; }
    guard tag.len > 0 else { return remove_cached_repo(repo); }
    let tag_upper = upper(tag);
    let repo_path = str(cache_dir(), "/", repo_folder(repo));
    files.clear();
    text.clear();
    cached_files(repo_path);
    guard files.len > 0 else { return false; }
    // files_in_use: what the other tags' plans load, with every sidecar
    var others: u8[>..] = [];
    for f in files {
        let sp = split_info(get(f.path));
        guard is_listed(sp) && get(sp.tag) != tag_upper else { continue; }
        let t = str(get(sp.tag));
        guard !split_nul(others).contains(t[..]) else { continue; }
        others.append(t);
        others.push(0);
    }
    var used: u8[>..] = [];
    let all = [true, true, true, true, true];
    for t in split_nul(others) {
        let plan = cached_plan(repo, t, all);
        for i in plan.parts { used.append(get(files[i].local)); used.push(0); }
        for k in plan.side { if k >= 0 { used.append(get(files[k].local)); used.push(0); } }
    }
    files.clear();
    text.clear();
    cached_files(repo_path);
    var entries: u8[>..] = [];
    for f in files {
        let sp = split_info(get(f.path));
        let local = get(f.local);
        if get(sp.tag) == tag_upper && !split_nul(used).contains(local) { entries.append(local); entries.push(0); }
    }
    files.clear();
    guard entries.len > 0 else { return false; }
    return remove_snapshot_entries(repo, entries);
}

// common_download_remove_sidecars: the files of the sidecars named in want
fn remove_sidecars(repo_tag: const u8[:], want: const bool[:]) -> bool {
    var repo: u8[>..] = [];
    var tag: u8[>..] = [];
    guard split_repo_tag(repo_tag, repo, tag) else { return false; }
    let plan = cached_plan(repo, tag, want);
    var entries: u8[>..] = [];
    for k in plan.side { if k >= 0 { entries.append(get(files[k].local)); entries.push(0); } }
    files.clear();
    guard entries.len > 0 else { return false; }
    return remove_snapshot_entries(repo, entries);
}

// is_listed_model: the first of its split, with a tag, not a sidecar
fn is_listed(sp: Split) -> bool {
    let prefix = get(sp.prefix);
    guard sp.index == 1 && sp.tag.n > 0 else { return false; }
    for kw in SIDECAR_KEYWORDS { if find(prefix, kw) >= 0 { return false; } }
    return true;
}

// A GGUF file name's split parts and quant: llama.cpp's gguf_split_info.
struct Split { prefix: Span, tag: Span, index: i64 = 0, count: i64 = 0 }

fn is_tag_char(c: u8) -> bool { (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' }

fn split_info(path: const u8[:]) -> Split {
    guard ends_with(path, ".gguf") else { return Split { prefix: Span {}, tag: Span {} }; }
    var prefix = path[..path.len - 5];
    var index = 1;
    var count = 1;
    // <prefix>-NNNNN-of-NNNNN
    let n = prefix.len;
    if n >= 16 && prefix[n - 15] == '-' && upper(prefix[n - 9..n - 5]) == "-OF-" {
        let a, ok_a = parse_int(prefix[n - 14..n - 9]);
        let b, ok_b = parse_int(prefix[n - 5..n]);
        var digits = true;
        for c in prefix[n - 14..n - 9] { if c < '0' || c > '9' { digits = false; } }
        for c in prefix[n - 5..n] { if c < '0' || c > '9' { digits = false; } }
        if ok_a && ok_b && digits { index = a; count = b; prefix = prefix[..n - 15]; }
    }
    // [-.]<tag> at the end
    var t = prefix.len;
    while t > 0 && is_tag_char(prefix[t - 1]) { t -= 1; }
    var tag: u8[>..] = [];
    if t > 0 && t < prefix.len && (prefix[t - 1] == '-' || prefix[t - 1] == '.') {
        tag.append(prefix[t..]);
        to_upper(tag);
    }
    return Split { prefix: keep(prefix), tag: keep(tag), index: index, count: count };
}

// The bits of a quant: Q4_0 -> 4, F16 -> 16, NVFP4 -> 4.
fn tag_bits(tag: const u8[:]) -> i64 {
    var v = 0;
    var seen = false;
    for c in tag {
        if c >= '0' && c <= '9' { v = v * 10 + (c - '0'); seen = true; }
        else if seen { break; }
    }
    return v;
}

fn quant_bits(path: const u8[:]) -> i64 { tag_bits(get(split_info(path).tag)) }

fn file_name(path: const u8[:]) -> const u8[:] {
    let s = rfind(path, "/");
    return if s >= 0 { path[s + 1..] } else { path };
}

// A model, not an imatrix or an mmproj (or another sidecar) beside it.
fn is_model(path: const u8[:]) -> bool {
    guard ends_with(path, ".gguf") else { return false; }
    let name = file_name(path);
    return find(name, "imatrix") < 0 && find(name, "mmproj") < 0 && find(name, "mtp-") < 0 &&
           find(name, "dflash-") < 0 && find(name, "eagle3-") < 0 && find(name, "dspark-") < 0;
}

fn upper(s: const u8[:]) -> u8[>..] {
    var u = str(s);
    to_upper(u);
    return u;
}

// Whether path has the tag as a whole token: (^|[-./])tag[.-], ignoring case.
fn has_tag(path: const u8[:], tag: const u8[:]) -> bool {
    let p = upper(path);
    let t = upper(tag);
    var at = 0;
    while at + t.len < p.len {
        let k = find(p[at..], t);
        guard k >= 0 else { return false; }
        let s = at + k;
        let e = s + t.len;
        if (s == 0 || p[s - 1] == '-' || p[s - 1] == '.' || p[s - 1] == '/') && e < p.len && (p[e] == '.' || p[e] == '-') { return true; }
        at = s + 1;
    }
    return false;
}

// The model file for the tag (Q4_K_M, then Q8_0, then the first, when no
// tag is given): the first part when it is split. -1 if none.
fn best_model(tag: const u8[:]) -> i64 {
    var tags: const u8[:][>..] = [];
    if tag.len > 0 { tags.push(tag); } else { tags.push("Q4_K_M"); tags.push("Q8_0"); }
    for t in tags {
        for f, i in files {
            let p = get(f.path);
            guard is_model(p) && has_tag(p, t) else { continue; }
            let sp = split_info(p);
            guard sp.count <= 1 || sp.index == 1 else { continue; }
            return i;
        }
    }
    if tag.len == 0 {
        for f, i in files {
            let p = get(f.path);
            guard is_model(p) else { continue; }
            let sp = split_info(p);
            guard sp.count <= 1 || sp.index == 1 else { continue; }
            return i;
        }
    }
    return -1;
}

// A sidecar of the model (find_best_sibling): in its directory or one above
// it (the deepest), then, with a tag (a draft's), the file of that tag, then the
// closest quant. -1 if none.
fn best_sibling(model: const u8[:], keyword: const u8[:], tag: const u8[:] = "") -> i64 {
    let tag_upper = upper(tag);
    let model_bits = if tag_upper.len > 0 { tag_bits(tag_upper) } else { quant_bits(model) };
    let model_dir = parent(model);
    var best = -1;
    var best_depth = 0;
    var best_diff = 0;
    var best_exact = false;
    for f, i in files {
        let p = get(f.path);
        guard ends_with(p, ".gguf") && find(p, keyword) >= 0 else { continue; }
        let dir = parent(p);
        // the sibling's directory holds the model
        guard dir.len == 0 || dir == model_dir || starts_with(model_dir, str(dir, "/")) else { continue; }
        var depth = if dir.len > 0 { 1 } else { 0 };
        for c in dir { if c == '/' { depth += 1; } }
        var diff = quant_bits(p) - model_bits;
        if diff < 0 { diff = -diff; }
        let exact = tag_upper.len > 0 && find(upper(p), str("-", tag_upper, ".")) >= 0;
        if best < 0 || depth > best_depth || (depth == best_depth && exact && !best_exact) ||
           (depth == best_depth && exact == best_exact && diff < best_diff) {
            best = i;
            best_depth = depth;
            best_diff = diff;
            best_exact = exact;
        }
    }
    return best;
}

fn list_ggufs() {
    write_stderr("Available GGUF files:\n");
    for f in files {
        if ends_with(get(f.path), ".gguf") { write_stderr(str(" - ", get(f.path), "\n")); }
    }
}

// Downloads url to path, unless path or alt (the snapshot entry) is there:
// a HEAD for the size and whether the server resumes, then up to 3
// attempts into path + PARTIAL_SUFFIX, each resuming the last.
// Each file's start, its progress and its end are told to a router (the callback of
// common_download_opts, when a download child reports them): a file in the cache
// starts and ends at once.
fn download_file(url: const u8[:], path: const u8[:], alt: const u8[:]) -> bool {
    if file_exists(path) || (alt.len > 0 && file_exists(alt)) {
        c_report(url, 0, 0, 0);
        c_report(url, 0, 0, 0);
        return true;
    }
    guard !offline else {
        write_stderr(str("common_download_file_single: required file is not available in cache (offline mode): ", path, "\n"));
        return false;
    }
    c_report(url, 0, 0, 0);
    let headers = request_headers(false);
    let status = c_request(url, headers, 1, "", 0, 0);
    guard status >= 200 && status < 300 else {
        if status < 0 { write_stderr(str("download: ", last_error(), "\n")); }
        write_stderr(str("download: HEAD ", url, " failed, status: ", status, "\n"));
        c_report(url, 0, 0, 0);
        return false;
    }
    let ranges, has_ranges = last_header("Accept-Ranges");
    let supports_ranges = has_ranges && ranges != "none";
    let length, has_length = last_header("Content-Length");
    var total = 0;
    if has_length {
        for ch in length {
            guard ch >= '0' && ch <= '9' else { total = 0; break; }
            total = total * 10 + (ch - '0') as i64;
        }
    }
    make_dirs(parent(path));
    let tmp = str(path, PARTIAL_SUFFIX);
    // the resume offset, so that a resumed file does not start at 0
    let partial = c_file_size(tmp);
    var downloaded = if supports_ranges && partial > 0 { partial } else { 0 };
    c_report(url, downloaded, total, 1);
    var delay = 2;
    for attempt in 0..3 {
        if c_cancelled() != 0 { break; }
        if attempt > 0 {
            write_stderr(str("common_download_file_single_online: retrying after ", delay, " seconds...\n"));
            sleep(delay);
            delay *= 2;
        }
        var existing = c_file_size(tmp);
        if existing > 0 && !supports_ranges { delete_file(tmp); existing = 0; }
        if existing < 0 { existing = 0; }
        let st = c_request(url, headers, 0, tmp, existing, 1);
        downloaded = max(c_file_size(tmp), 0);
        guard st == 200 || st == 206 else {
            if st < 0 { write_stderr(str("common_pull_file: download failed: ", last_error(), "\n")); }
            else { write_stderr(str("common_pull_file: download received non-successful status code: ", st, "\n")); }
            // a range the server cannot serve: start over
            if st == 416 { delete_file(tmp); }
            continue;
        }
        guard rename_file(tmp, path) else {
            write_stderr(str("common_download_file_single_online: unable to rename file: ", tmp, " to ", path, "\n"));
            c_report(url, downloaded, total, 0);
            return false;
        }
        c_report(url, downloaded, if total > 0 { total } else { downloaded }, 0);
        return true;
    }
    write_stderr("common_download_file_single_online: download failed after 3 attempts\n");
    c_report(url, downloaded, total, 0);
    return false;
}

// The downloaded blob linked from (or, where links cannot be made, moved
// to) its snapshot entry: the entry's path.
var symlinks_disabled = false;

fn finalize(f: File) -> u8[>..] {
    let local = get(f.local);
    let final = get(f.final);
    if local == final || file_exists(final) || !file_exists(local) { return str(final); }
    make_dirs(parent(final));
    if !symlinks_disabled {
        // the blob from the entry's directory: up to the repository's folder
        // (snapshots/<commit>/<path>), then down to blobs/<oid>
        var target: u8[>..] = [];
        target.append("../../");
        for c in get(f.path) { if c == '/' { target.append("../"); } }
        target.append(str("blobs/", get(f.oid)));
        if c_symlink(target, final) != 0 { return str(final); }
        symlinks_disabled = true;
        write_stderr("finalize_file: failed to create symlink\nfinalize_file: switching to degraded mode\n");
    }
    if !rename_file(local, final) {
        write_stderr(str("finalize_file: failed to move file to snapshots: ", final, "\n"));
    }
    return str(final);
}

// resolve for a program that takes no mmproj.
fn resolve(model_path: u8[>..]&) {
    var none: u8[>..] = [];
    resolve(model_path, none, false);
}

// Downloads the files -hf names (when it is given) and gives the model's
// path in model_path, and the mmproj's in mmproj_path when want_mmproj and
// it is empty. Exits on failure, as llama.cpp's programs do.
fn resolve(model_path: u8[>..]&, mmproj_path: u8[>..]&, want_mmproj: bool) {
    guard hf_repo.len > 0 else { return; }
    var repo = str(hf_repo);
    var tag: u8[>..] = [];
    let c = rfind(hf_repo, ":");
    if c >= 0 { repo.resize(c, 0); tag.append(hf_repo[c + 1..]); }
    var slashes = 0;
    for ch in repo { if ch == '/' { slashes += 1; } }
    guard slashes == 1 && repo[0] != '/' && repo[repo.len - 1] != '/' else {
        fail("invalid HF repo format, expected <user>/<model>[:quant]");
        return;
    }
    let repo_path = str(cache_dir(), "/", repo_folder(repo));
    files.clear();
    text.clear();
    if !offline { repo_files(repo, repo_path); }
    if files.len == 0 { cached_files(repo_path); }
    guard files.len > 0 else {
        fail(str("failed to get the files of ", repo, " (not in the cache either)"));
        return;
    }

    var primary = -1;
    if hf_file.len > 0 {
        for f, i in files { if get(f.path) == hf_file { primary = i; break; } }
        if primary < 0 {
            write_stderr(str("common_download_get_hf_plan: file '", hf_file, "' not found in repository\n"));
            list_ggufs();
            exit(1);
        }
    } else {
        primary = best_model(tag);
        if primary < 0 {
            write_stderr(str("common_download_get_hf_plan: no GGUF files found in repository ", repo, "\n"));
            list_ggufs();
            exit(1);
        }
    }

    // the model's split parts, the first one first
    let p = get(files[primary].path);
    let sp = split_info(p);
    var parts: i64[>..] = [];
    if sp.count <= 1 {
        parts.push(primary);
    } else {
        for f, i in files {
            let s = split_info(get(f.path));
            if s.count == sp.count && get(s.prefix) == get(sp.prefix) { parts.push(i); }
        }
    }
    var mmproj = -1;
    if want_mmproj && mmproj_path.len == 0 { mmproj = best_sibling(p, "mmproj"); }

    for i in parts {
        let f = files[i];
        guard download_file(get(f.url), get(f.local), get(f.final)) else { fail(str("Download '", get(f.url), "' failed")); }
        let path = finalize(f);
        if i == primary { model_path.clear(); model_path.append(path); }
    }
    if mmproj >= 0 {
        let f = files[mmproj];
        guard download_file(get(f.url), get(f.local), get(f.final)) else { fail(str("Download '", get(f.url), "' failed")); }
        mmproj_path.clear();
        mmproj_path.append(finalize(f));
    }
}
