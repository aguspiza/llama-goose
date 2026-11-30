// The names of a model's splits: prefix-00001-of-00003.gguf and so on.
// port-of: src/llama.cpp (llama_split_path, llama_split_prefix)
import std;
namespace llama;

// The path of split split_no (from 0) of split_count, after path_prefix.
fn split_path(out: u8[>..]&, path_prefix: const u8[:], split_no: i64, split_count: i64) {
    out.append(path_prefix);
    out.push('-');
    format_int(out, split_no + 1, 10, 5, '0');
    out.append("-of-");
    format_int(out, split_count, 10, 5, '0');
    out.append(".gguf");
}

// The prefix of split_path when it is the name of split split_no of
// split_count, appended to out; false if it is not.
fn split_prefix(out: u8[>..]&, split_path: const u8[:], split_no: i64, split_count: i64) -> bool {
    var postfix: u8[>..] = [];
    llama::split_path(postfix, "", split_no, split_count);
    guard split_path.len > postfix.len else { return false; }
    let size_prefix = split_path.len - postfix.len;
    guard split_path[size_prefix..] == postfix else { return false; }
    out.append(split_path[..size_prefix]);
    return true;
}
