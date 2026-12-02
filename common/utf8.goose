// UTF-8 as llama.cpp's common_parse_utf8_codepoint and the server's
// is_valid_utf8 read it: by the bytes' structure alone (a lead byte, its
// continuation bytes), overlong forms and surrogates included.
// port-of: tools/server/server-common.cpp (is_valid_utf8)
import std;

namespace utf8;

// The code point of the sequence at s[at], and its length; 0, 0 if it is
// not a whole one (common_parse_utf8_codepoint's success, else nothing).
fn decode(s: const u8[:], at: i64) -> i64, i64 {
    let c = s[at];
    if (c & 0x80) == 0 { return c, 1; }
    if (c & 0x40) == 0 { return 0, 0; }
    var n = 0;
    var cp = 0;
    if (c & 0x20) == 0 { n = 2; cp = c & 0x1F; }
    else if (c & 0x10) == 0 { n = 3; cp = c & 0x0F; }
    else if (c & 0x08) == 0 { n = 4; cp = c & 0x07; }
    else { return 0, 0; }
    for i in 1..n {
        if at + i >= s.len || (s[at + i] & 0xC0) != 0x80 { return 0, 0; }
        cp = (cp << 6) | (s[at + i] & 0x3F);
    }
    return cp, n;
}

// Whether s is whole sequences only (is_valid_utf8).
fn valid(s: const u8[:]) -> bool {
    var i = 0;
    while i < s.len {
        let cp, n = decode(s, i);
        if n == 0 { return false; }
        i += n;
    }
    return true;
}
