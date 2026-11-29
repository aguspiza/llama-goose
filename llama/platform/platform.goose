// What the port needs to know of the platform's C (platform.c).
namespace platform;

// The bits of a wchar_t: 16 on Windows, 32 elsewhere.
extern fn wchar_bits() -> i64 = "lg_wchar_bits";
