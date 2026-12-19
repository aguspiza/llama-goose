#!/usr/bin/env python3
# Regenerate the op lists of llama/tensor_info.goose from llama.cpp's
# src/llama-arch.cpp: LLM_TENSOR_NAMES gives each tensor's name, and
# LLM_TENSOR_INFOS the op that reads it (run after a sync with upstream).
#   scripts/gen-tensor-info.py <llama.cpp source dir>
import re, sys, os

src = open(os.path.join(sys.argv[1], 'src', 'llama-arch.cpp'), encoding='utf-8').read()
names = dict(re.findall(r'\{\s*(LLM_TENSOR_\w+)\s*,\s*"([^"]+)"\s*\}', src))
infos = re.findall(r'\{\s*(LLM_TENSOR_\w+)\s*,\s*\{\s*LLM_TENSOR_LAYER_\w+\s*,\s*GGML_OP_(\w+)\s*\}\s*\}', src)

# the lists the port knows, in the order op_of looks in them
LISTS = ['NONE', 'GET_ROWS', 'SET_ROWS', 'MUL_MAT', 'MUL_MAT_ID', 'ADD', 'MUL', 'DIV', 'ROPE', 'SSM_CONV',
         'SSM_SCAN', 'RWKV_WKV6', 'IM2COL', 'SCALE']
# two tensors of one name, which the architecture tells apart (tensor_op): the list keeps the
# first (the lexical output, of an architecture not ported, is read by get_rows)
SECOND = {'LLM_TENSOR_SSM_A_NOSCAN', 'LLM_TENSOR_INDEXER_KPOOL_APE', 'LLM_TENSOR_OUTPUT_LEXICAL'}

lists = {k: [] for k in LISTS}
seen = {}
for tensor, op in infos:
    if tensor in SECOND or tensor not in names:
        continue
    name = names[tensor]
    if op not in lists:
        sys.exit(f'{tensor}: op GGML_OP_{op} is not one the port knows')
    if name in seen:
        if seen[name] != op:
            sys.exit(f'{name}: read by {seen[name]} and {op}')
        continue
    seen[name] = op
    lists[op].append(name)

out = []
for k in LISTS:
    out.append(f'let {k}_TENSORS = [')
    line = '   '
    for n in lists[k]:
        item = f' "{n}",'
        if len(line) + len(item) > 116:
            out.append(line)
            line = '   '
        line += item
    out.append(line)
    out.append('];')

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'llama', 'tensor_info.goose')
text = open(path, encoding='utf-8', newline='').read()
start = text.index('let NONE_TENSORS = [')
end = text.index('\n\n', text.index('let SCALE_TENSORS = ['))
text = text[:start] + '\n'.join(out) + text[end:]
open(path, 'w', encoding='utf-8', newline='').write(text)
print('wrote llama/tensor_info.goose')
