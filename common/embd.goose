// Embeddings: their normalization and similarity, as llama.cpp's common
// computes them (each product in float, the sums in double).
// port-of: common/common.cpp (common_embd_normalize, common_embd_similarity_cos)
import std;
import math;
namespace embd;

// common_embd_normalize: inp into out, by norm (-1 none, 0 the largest
// absolute value as int16's range, 2 euclidean, others that p-norm).
fn normalize(inp: const f32[:], out: f32[:], norm: i64) {
    var sum = 0.0;
    if norm == -1 {
        sum = 1.0;
    } else if norm == 0 {
        for x in inp { if sum < abs(x) { sum = abs(x); } }
        sum /= 32760.0;
    } else if norm == 2 {
        for x in inp { sum += x * x; }
        sum = sqrt(sum);
    } else {
        for x in inp { sum += pow(abs(x) as f64, norm); }
        sum = pow(sum, 1.0 / norm);
    }
    let scale: f32 = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
    for x, i in inp { out[i] = x * scale; }
}

// common_embd_similarity_cos
fn similarity_cos(a: const f32[:], b: const f32[:]) -> f32 {
    var sum = 0.0;
    var sum1 = 0.0;
    var sum2 = 0.0;
    for i in a.len {
        sum += a[i] * b[i];
        sum1 += a[i] * a[i];
        sum2 += b[i] * b[i];
    }
    if sum1 == 0.0 || sum2 == 0.0 {
        return if sum1 == 0.0 && sum2 == 0.0 { 1.0 } else { 0.0 };
    }
    return (sum / (sqrt(sum1) * sqrt(sum2))) as f32;
}
