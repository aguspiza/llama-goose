// C's <ctype.h> classes in the C locale that the stdlib has not: llama.cpp's
// std::isspace. The stdlib's is_space, and so its trim, takes space, \t, \n
// and \r; C's takes \v and \f too, and so do llama.cpp's parsers.
import std;

namespace ctype;

fn ascii::is_space(c: u8) -> bool { c == ' ' || (c >= '\t' && c <= '\r') }

// std's trims with C's isspace (llama.cpp's trims: the autoparser's
// trim_whitespace and trim_leading_whitespace, string_strip, ...)
fn ascii::trim_start(s: const u8[:]) -> const u8[:] {
    var a = 0;
    while a < s.len && ascii::is_space(s[a]) { a++; }
    return s[a..];
}

fn ascii::trim_end(s: const u8[:]) -> const u8[:] {
    var e = s.len;
    while e > 0 && ascii::is_space(s[e - 1]) { e--; }
    return s[..e];
}

fn ascii::trim(s: const u8[:]) -> const u8[:] { ascii::trim_end(ascii::trim_start(s)) }
