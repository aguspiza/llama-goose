#!/usr/bin/env python3
"""Copies a GGUF file with one UINT32 key's value changed in place: the
tiny models' variants that exercise what their defaults leave out (see
scripts/gen-arch-logits.sh).

    scripts/gguf-set-u32.py in.gguf out.gguf <key> <value>
"""
import struct
import sys


def main():
    src, dst, key, value = sys.argv[1], sys.argv[2], sys.argv[3].encode(), int(sys.argv[4])
    data = bytearray(open(src, 'rb').read())
    # a key is its length (uint64) and its bytes, then its type (uint32) and value
    k = struct.pack('<Q', len(key)) + key
    i = data.find(k)
    if i < 0 or data.find(k, i + 1) >= 0:
        sys.exit(f'{key.decode()}: not found once')
    t = i + len(k)
    (typ,) = struct.unpack_from('<I', data, t)
    if typ != 4:
        sys.exit(f'{key.decode()}: type {typ}, not UINT32')
    struct.pack_into('<I', data, t + 4, value)
    open(dst, 'wb').write(data)


if __name__ == '__main__':
    main()
