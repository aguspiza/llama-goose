// C's <ctype.h> classes in the C locale that the stdlib has not: llama.cpp's
// std::isspace. The stdlib's is_space, and so its trim, takes space, \t, \n
// and \r; C's takes \v and \f too, and so do llama.cpp's parsers.
import std;

namespace ctype;

fn ascii::is_space(c: u8) -> bool { c == ' ' || (c >= '\t' && c <= '\r') }
