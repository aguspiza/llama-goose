#!/usr/bin/env python3
"""Copies a GGUF file with F32 scales added to some of its weights: the
tiny models' variants that exercise the weights' scales (see
scripts/gen-arch-logits.sh), ".scale" and ".input_scale" as llama.cpp's
loader takes them.

    scripts/gguf-add-scales.py in.gguf out.gguf <name>=<shape>...

<name> is the scale's ("blk.0.attn_q.scale", "output.input_scale"), next to
the weight "<base>.weight" it is for; <shape> is one of
  tensor          one value
  channel         one per output channel (the weight's ne[1])
  expert          one per expert (the weight's ne[2])
  channel_expert  one per output channel and expert
The values go from 0.5 to 1.5 and back, so that every one counts.
"""
import struct
import sys

TYPE_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
GGUF_TYPE_STRING, GGUF_TYPE_ARRAY = 8, 9
GGML_TYPE_F32 = 0


class Reader:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def take(self, fmt):
        (v,) = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += struct.calcsize(fmt)
        return v

    def string(self):
        n = self.take('<Q')
        s = self.data[self.pos:self.pos + n]
        self.pos += n
        return s

    def skip_value(self, typ):
        if typ == GGUF_TYPE_STRING:
            self.string()
        elif typ == GGUF_TYPE_ARRAY:
            at, n = self.take('<I'), self.take('<Q')
            for _ in range(n):
                self.skip_value(at)
        else:
            self.pos += TYPE_SIZE[typ]


def pad(n, align):
    return (n + align - 1) // align * align


def main():
    src, dst, specs = sys.argv[1], sys.argv[2], sys.argv[3:]
    data = open(src, 'rb').read()
    r = Reader(data)
    assert r.take('<I') == 0x46554747, 'not a GGUF file'
    version, n_tensors, n_kv = r.take('<I'), r.take('<Q'), r.take('<Q')
    align = 32
    for _ in range(n_kv):
        key = r.string()
        typ = r.take('<I')
        if key == b'general.alignment':
            align = struct.unpack_from('<I', data, r.pos)[0]
        r.skip_value(typ)
    tensors = {}     # name -> dims
    for _ in range(n_tensors):
        name = r.string()
        dims = [r.take('<Q') for _ in range(r.take('<I'))]
        r.take('<I')
        r.take('<Q')
        tensors[name.decode()] = dims + [1] * (4 - len(dims))
    infos_end = r.pos
    data_start = pad(infos_end, align)
    data_size = len(data) - data_start

    new_infos, new_data = b'', b''
    offset = pad(data_size, align)
    for spec in specs:
        name, shape = spec.split('=')
        base = name.rsplit('.', 1)[0]
        w = tensors[base + '.weight']
        dims = {'tensor': [1], 'channel': [w[1]], 'expert': [w[2]], 'channel_expert': [w[1], w[2]]}[shape]
        n = 1
        for d in dims:
            n *= d
        values = [0.75] if n == 1 else [0.5 + abs((i * 0.37) % 2.0 - 1.0) for i in range(n)]
        enc = name.encode()
        new_infos += struct.pack('<Q', len(enc)) + enc + struct.pack('<I', len(dims))
        new_infos += b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', GGML_TYPE_F32, offset)
        body = struct.pack(f'<{n}f', *values)
        new_data += b'\0' * (offset - data_size - len(new_data)) + body
        offset = pad(data_size + len(new_data), align)

    head = struct.pack('<IIQQ', 0x46554747, version, n_tensors + len(specs), n_kv) + data[24:infos_end] + new_infos
    out = head + b'\0' * (pad(len(head), align) - len(head)) + data[data_start:]
    open(dst, 'wb').write(out + new_data)


if __name__ == '__main__':
    main()
