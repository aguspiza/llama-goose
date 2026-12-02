// common/utf8: sequences read by their structure alone, as
// common_parse_utf8_codepoint and the server's is_valid_utf8 read them
// (nlohmann's stricter reading is jdoc's).
import std;
import common from "../common";
import common.utf8;

var failed = 0;

fn check(name: const u8[:], ok: bool) {
    if !ok { failed++; print("FAIL ", name); }
}

fn main() {
    let cp, n = utf8::decode("\xF0\x9F\x98\x8A", 0);
    check("4 bytes", cp == 0x1F60A && n == 4);
    let cp2, n2 = utf8::decode("a\xC3\xA9", 1);
    check("2 bytes", cp2 == 0xE9 && n2 == 2);
    let cp3, n3 = utf8::decode("\x80", 0);
    check("continuation lead", cp3 == 0 && n3 == 0);
    let cp4, n4 = utf8::decode("\xE2\x82", 0);
    check("cut", cp4 == 0 && n4 == 0);

    check("ascii", utf8::valid("abc"));
    check("empty", utf8::valid(""));
    check("mixed", utf8::valid("caf\xC3\xA9 \xF0\x9F\x98\x8A"));
    check("overlong kept", utf8::valid("\xC0\x80"));
    check("surrogate kept", utf8::valid("\xED\xA0\x80"));
    check("cut sequence", !utf8::valid("a\xC3"));
    check("bad lead", !utf8::valid("a\xFFb"));
    check("broken sequence", !utf8::valid("\xE2\x82x"));

    if failed > 0 { print(failed, " failed"); exit(1); }
    print("utf8: all passed");
}
