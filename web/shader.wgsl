// Pure-FP32 WGSL compute shader for the loopgate single-block looped transformer.
// Architecture matches artifacts/model_meta.json (8,352 float32 params = 33,408 bytes):
//   d_model=40, n_heads=2, d_head=8, d_attn=16, d_ff=32, attn_scale=10.0.
// No LayerNorm/RMSNorm, only b1 bias in the FFN. Default execution is strict f32;
// optional simulated binary16 rounding uses pack2x16float/unpack2x16float so it
// runs on every WebGPU adapter without requiring the optional half-precision extension.

const D_MODEL: u32 = 40u;
const N_HEADS: u32 = 2u;
const D_HEAD: u32 = 8u;
const D_ATTN: u32 = 16u;
const D_FF: u32 = 32u;
const MAX_NODES: u32 = 128u;

// Flat float32 offsets into artifacts/weights.bin
const OFF_W_Q: u32 = 1600u;   // [16, 40] = 640 floats
const OFF_W_K: u32 = 2240u;   // [16, 40] = 640 floats
const OFF_W_V: u32 = 2880u;   // [16, 40] = 640 floats
const OFF_W_O: u32 = 3520u;   // [40, 16] = 640 floats
const OFF_W1: u32 = 4160u;    // [32, 40] = 1280 floats
const OFF_B1: u32 = 5440u;    // [32]     = 32 floats
const OFF_W2: u32 = 5472u;    // [40, 32] = 1280 floats

// 16-byte aligned uniform block (exact size: 32 bytes).
struct Params {
    num_nodes: u32,    // byte 0
    step_idx: u32,     // byte 4
    noise_seed: u32,   // byte 8
    fp16_sim: u32,     // byte 12 (0u = pure FP32, 1u = simulated binary16 rounding)
    attn_scale: f32,   // byte 16 (10.0 direct multiplier)
    noise_sigma: f32,  // byte 20 (0.0 .. 0.1 additive Gaussian weight noise)
    _pad0: u32,        // byte 24
    _pad1: u32,        // byte 28
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> h_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> h_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> attn_probs: array<f32>;

// Shared key/value staging buffers for one head (2 * 1024 * 4 B = 8 KB total).
var<workgroup> shared_k: array<f32, 1024>;
var<workgroup> shared_v: array<f32, 1024>;

// Round to IEEE-754 binary16 precision inside pure FP32 when fp16_sim is enabled.
fn q16(x: f32) -> f32 {
    if (params.fp16_sim == 0u) {
        return x;
    }
    let clamped = clamp(x, -65504.0, 65504.0);
    return unpack2x16float(pack2x16float(vec2<f32>(clamped, 0.0))).x;
}

// Deterministic 32-bit PCG hash for reproducible in-shader Gaussian noise.
fn pcg_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Load a weight from weights.bin, optionally injecting Box-Muller Gaussian noise
// and binary16 quantization simulation.
fn w_at(idx: u32) -> f32 {
    var w = weights[idx];
    if (params.noise_sigma > 0.0) {
        let h1 = pcg_hash((idx * 2u) ^ params.noise_seed);
        let h2 = pcg_hash((idx * 2u + 1u) ^ params.noise_seed);
        let u1 = max(f32(h1) / 4294967296.0, 1e-7);
        let u2 = f32(h2) / 4294967296.0;
        let z = sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
        w = w + params.noise_sigma * z;
    }
    return q16(w);
}

// Executes exactly one shared looped-transformer block:
//   h_mid = h + Attn(h)
//   h_out = h_mid + W2 @ ReLU(W1 @ h_mid + b1)
// Dispatched with workgroup count (1, 1, 1) and MAX_NODES (128) threads per workgroup.
@compute @workgroup_size(128, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n = params.num_nodes;
    let active = tid < n;

    var h_local: array<f32, 40>;
    var ctx: array<f32, 16>;

    for (var d: u32 = 0u; d < D_MODEL; d = d + 1u) {
        if (active) {
            h_local[d] = q16(h_in[tid * D_MODEL + d]);
        } else {
            h_local[d] = 0.0;
        }
    }
    for (var c: u32 = 0u; c < D_ATTN; c = c + 1u) {
        ctx[c] = 0.0;
    }

    // Multi-head self-attention loop with uniform workgroup barriers outside active guards.
    for (var head: u32 = 0u; head < N_HEADS; head = head + 1u) {
        var q_h: array<f32, 8>;

        if (active) {
            let row_base = head * D_HEAD;
            for (var hd: u32 = 0u; hd < D_HEAD; hd = hd + 1u) {
                let row = row_base + hd;
                var q_acc: f32 = 0.0;
                var k_acc: f32 = 0.0;
                var v_acc: f32 = 0.0;

                let q_off = OFF_W_Q + row * D_MODEL;
                let k_off = OFF_W_K + row * D_MODEL;
                let v_off = OFF_W_V + row * D_MODEL;

                for (var d: u32 = 0u; d < D_MODEL; d = d + 1u) {
                    let hv = h_local[d];
                    q_acc = q16(q_acc + q16(hv * w_at(q_off + d)));
                    k_acc = q16(k_acc + q16(hv * w_at(k_off + d)));
                    v_acc = q16(v_acc + q16(hv * w_at(v_off + d)));
                }

                q_h[hd] = q_acc;
                shared_k[tid * D_HEAD + hd] = k_acc;
                shared_v[tid * D_HEAD + hd] = v_acc;
            }
        }

        // Uniform barrier: all 128 lanes must reach this point before reading shared_k/shared_v.
        workgroupBarrier();

        if (active) {
            // Pass 1: maximum scaled dot-product logit for numerically stable softmax.
            var max_score: f32 = -1e30;
            for (var j: u32 = 0u; j < n; j = j + 1u) {
                var dot_qk: f32 = 0.0;
                let k_base = j * D_HEAD;
                for (var hd: u32 = 0u; hd < D_HEAD; hd = hd + 1u) {
                    dot_qk = q16(dot_qk + q16(q_h[hd] * shared_k[k_base + hd]));
                }
                let score = q16(dot_qk * params.attn_scale);
                if (score > max_score) {
                    max_score = score;
                }
            }

            // Pass 2: normalization denominator.
            var sum_exp: f32 = 0.0;
            for (var j: u32 = 0u; j < n; j = j + 1u) {
                var dot_qk: f32 = 0.0;
                let k_base = j * D_HEAD;
                for (var hd: u32 = 0u; hd < D_HEAD; hd = hd + 1u) {
                    dot_qk = q16(dot_qk + q16(q_h[hd] * shared_k[k_base + hd]));
                }
                let score = q16(dot_qk * params.attn_scale);
                sum_exp = q16(sum_exp + q16(exp(q16(score - max_score))));
            }

            // Pass 3: write softmax attention map and accumulate weighted value context.
            let attn_row = (head * n + tid) * n;
            let ctx_base = head * D_HEAD;
            for (var j: u32 = 0u; j < n; j = j + 1u) {
                var dot_qk: f32 = 0.0;
                let k_base = j * D_HEAD;
                let v_base = j * D_HEAD;
                for (var hd: u32 = 0u; hd < D_HEAD; hd = hd + 1u) {
                    dot_qk = q16(dot_qk + q16(q_h[hd] * shared_k[k_base + hd]));
                }
                let score = q16(dot_qk * params.attn_scale);
                let p = q16(q16(exp(q16(score - max_score))) / sum_exp);
                attn_probs[attn_row + j] = p;
                for (var hd: u32 = 0u; hd < D_HEAD; hd = hd + 1u) {
                    ctx[ctx_base + hd] = q16(ctx[ctx_base + hd] + q16(p * shared_v[v_base + hd]));
                }
            }
        }

        // Uniform barrier before the next head overwrites shared_k/shared_v.
        workgroupBarrier();
    }

    if (!active) {
        return;
    }

    // Residual attention projection: h_mid = h + ctx @ w_o^T.
    var h_mid: array<f32, 40>;
    for (var d: u32 = 0u; d < D_MODEL; d = d + 1u) {
        var acc: f32 = 0.0;
        let o_off = OFF_W_O + d * D_ATTN;
        for (var c: u32 = 0u; c < D_ATTN; c = c + 1u) {
            acc = q16(acc + q16(ctx[c] * w_at(o_off + c)));
        }
        h_mid[d] = q16(h_local[d] + acc);
    }

    // FFN hidden layer: ff_hid = ReLU(h_mid @ w1^T + b1).
    var ff_hid: array<f32, 32>;
    for (var m: u32 = 0u; m < D_FF; m = m + 1u) {
        var acc = w_at(OFF_B1 + m);
        let w1_off = OFF_W1 + m * D_MODEL;
        for (var d: u32 = 0u; d < D_MODEL; d = d + 1u) {
            acc = q16(acc + q16(h_mid[d] * w_at(w1_off + d)));
        }
        ff_hid[m] = max(acc, 0.0);
    }

    // Residual FFN output projection: h_out = h_mid + ff_hid @ w2^T.
    let out_base = tid * D_MODEL;
    for (var d: u32 = 0u; d < D_MODEL; d = d + 1u) {
        var acc: f32 = 0.0;
        let w2_off = OFF_W2 + d * D_FF;
        for (var m: u32 = 0u; m < D_FF; m = m + 1u) {
            acc = q16(acc + q16(ff_hid[m] * w_at(w2_off + m)));
        }
        h_out[out_base + d] = q16(h_mid[d] + acc);
    }
}
