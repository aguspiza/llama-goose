// What the port needs to know of the platform's C (platform.c).
namespace platform;

// Files read and written in pieces (platform.c), for files too big to hold
// at once. A file is 0 when it cannot be opened; paths are UTF-8.
extern fn file_open(path: const u8[:], mode: const u8[:]) -> u64 = "lg_file_open";
extern fn file_close(f: u64) = "lg_file_close";
extern fn file_seek(f: u64, offset: i64) -> bool = "lg_file_seek";
extern fn file_write(f: u64, src: const u8[:]) -> bool = "lg_file_write";
// len bytes of src from offset written to dst (only read if dst is 0): 0 if
// done, 1 if a read failed, 2 if a write did
// dst.len bytes from offset into dst: false if they cannot be read
extern fn file_read(f: u64, offset: i64, dst: u8[:]) -> bool = "lg_file_read";
extern fn file_copy(src: u64, offset: i64, len: i64, dst: u64) -> i64 = "lg_file_copy";

// What std::filesystem tells of a file, as libstdc++ does (platform.c): a
// regular file's size (-1 if path is not one); when a file or directory was
// last written, on file_clock (nanoseconds from 2174-01-01; whole seconds on
// Windows), INT64_MIN if it cannot be read; setting it; file_clock's now.
extern fn file_size(path: const u8[:]) -> i64 = "lg_file_size";
extern fn file_mtime(path: const u8[:]) -> i64 = "lg_file_mtime";
extern fn file_set_mtime(path: const u8[:], t: i64) -> bool = "lg_file_set_mtime";
extern fn file_clock_now() -> i64 = "lg_file_clock_now";

// common_file_lock: a lock file's first byte locked, waiting while another
// process holds it; its descriptor, -1 if the file cannot be opened, -2 if
// it cannot be locked. Released with lock_release.
extern fn lock_acquire(path: const u8[:]) -> i64 = "lg_lock_acquire";
extern fn lock_release(fd: i64) = "lg_lock_release";
