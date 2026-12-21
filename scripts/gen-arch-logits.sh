#!/usr/bin/env bash
# Regenerate tests/data/arch_logits.txt: the logits llama.cpp gives for the
# tiny models of test-llama-archs (scripts/extract_arch_logits.cpp), which
# tests/arch_logits.goose compares the port's with.
#   scripts/gen-arch-logits.sh <llama.cpp source dir> <its build dir> <tiny models dir>
# The build must have static libraries (BUILD_SHARED_LIBS=OFF); the tiny
# models come from its test-llama-archs: `test-llama-archs -o <dir>`.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
src=$1
build=$2
models=$3
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

g++ -O1 -std=c++17 -I"$src/include" -I"$src/ggml/include" -I"$src/common" -I"$src/vendor" \
    "$root/scripts/extract_arch_logits.cpp" \
    "$build/common/libllama-common.a" "$build/common/libllama-common-base.a" \
    "$build/src/libllama.a" "$build/ggml/src/ggml.a" "$build/ggml/src/ggml-cpu.a" "$build/ggml/src/ggml-base.a" \
    -o "$tmp/extract.exe"
# variants of the tiny models for what their defaults leave out: DSA's
# indexer keeping 8 keys of the 84 (its default top k keeps them all)
python3 "$root/scripts/gguf-set-u32.py" "$models/deepseek32-moe.gguf" "$models/deepseek32-topk8-moe.gguf" \
    deepseek32.attention.indexer.top_k 8
python3 "$root/scripts/gguf-set-u32.py" "$models/glm-dsa-moe.gguf" "$models/glm-dsa-topk8-moe.gguf" \
    glm-dsa.attention.indexer.top_k 8
python3 "$root/scripts/gguf-set-u32.py" "$models/mistral-large4-moe.gguf" "$models/mistral-large4-topk8-moe.gguf" \
    mistral-large4.attention.indexer.top_k 8
python3 "$root/scripts/gguf-set-u32.py" "$models/dots3note-moe.gguf" "$models/dots3note-topk8-moe.gguf" \
    dots3note.attention.indexer.top_k 8
python3 "$root/scripts/gguf-set-u32.py" "$models/hy_v4-moe.gguf" "$models/hy_v4-topk8-moe.gguf" \
    hy_v4.attention.indexer.top_k 8
python3 "$root/scripts/gguf-set-u32.py" "$models/kimi-k31-moe.gguf" "$models/kimi-k31-topk8-moe.gguf" \
    kimi-k31.attention.indexer.top_k 8
# and minimax-m3's sparse attention keeping 4 blocks of positions (its default keeps them all)
python3 "$root/scripts/gguf-set-u32.py" "$models/minimax-m3-moe.gguf" "$models/minimax-m3-topk4-moe.gguf"     minimax-m3.attention.indexer.top_k 4
# and glm5-next's k-pool indexer keeping 2 pools of 4 tokens and the incomplete one
python3 "$root/scripts/gguf-set-u32.py" "$models/glm5-next-moe.gguf" "$models/glm5-next-topk8-moe.gguf"     glm5-next.attention.indexer.top_k 8
# and qwen4exp's QSA keeping 2 blocks of 4 cells and the incomplete one
python3 "$root/scripts/gguf-set-u32.py" "$models/qwen4exp-moe.gguf" "$models/qwen4exp-topk8-moe.gguf"     qwen4exp.attention.indexer.top_k 8
# and deepseek4's indexer keeping 8 of the compressed blocks
python3 "$root/scripts/gguf-set-u32.py" "$models/deepseek4-moe.gguf" "$models/deepseek4-topk8-moe.gguf"     deepseek4.attention.indexer.top_k 8
# and deepseek41's indexer keeping 8 compressed rows inside 2 candidate blocks
python3 "$root/scripts/gguf-set-u32.py" "$models/deepseek41-moe.gguf" "$tmp/deepseek41-topk8.gguf"     deepseek41.attention.indexer.top_k 8
python3 "$root/scripts/gguf-set-u32.py" "$tmp/deepseek41-topk8.gguf" "$models/deepseek41-topk8-moe.gguf"     deepseek41.attention.indexer.candidate_top_k_blocks 2
# and the weights' scales llama.cpp's loader takes (".scale", ".input_scale"): one per
# tensor, per output channel, per expert, per output channel and expert
python3 "$root/scripts/gguf-add-scales.py" "$models/qwen3-dense.gguf" "$models/qwen3-scaled-dense.gguf" \
    blk.0.attn_q.scale=tensor blk.0.ffn_down.scale=channel blk.1.attn_output.input_scale=tensor \
    blk.1.ffn_up.scale=channel output.scale=channel
python3 "$root/scripts/gguf-add-scales.py" "$models/qwen3moe-moe.gguf" "$models/qwen3moe-scaled-moe.gguf" \
    blk.0.ffn_up_exps.scale=expert blk.0.ffn_gate_exps.scale=channel_expert blk.0.ffn_down_exps.input_scale=expert \
    blk.1.attn_k.scale=channel blk.1.ffn_down_exps.scale=tensor
"$tmp/extract.exe" "$root/tests/data/arch_logits.txt" "$models"/*.gguf
echo "wrote tests/data/arch_logits.txt"
