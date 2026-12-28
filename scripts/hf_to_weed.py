#!/usr/bin/env python3
"""
hf_to_weed.py — Convert HuggingFace safetensors models to Weed binary format.

(C) Daniel Strano and the Qrack contributors 2026.

This file was produced almost in its entirety, verbatim, by (Anthropic) Claude.

Use of this source code is governed by an MIT-style license that can be
found in the LICENSE file or at https://opensource.org/licenses/MIT.

Usage:
    python3 hf_to_weed.py --model_dir <path_to_hf_model> --output <output.weed>
    python3 hf_to_weed.py --model_dir <path_to_hf_model> --output <output.weed> --arch gpt2
    python3 hf_to_weed.py --list_keys --model_dir <path_to_hf_model>

Supported architectures: gpt2, qwen (text models of Qwen2, 2.5, 3, 3.5, 3.6 and 3.8)
"""

import argparse
import json
import os
import re
import struct
import sys
from collections.abc import Mapping
from pathlib import Path

try:
    from safetensors import safe_open
    import numpy as np
except ImportError:
    print("Missing dependencies. Install with:")
    print("    pip install safetensors numpy")
    sys.exit(1)

try:
    import ml_dtypes
    HAS_ML_DTYPES = True
except ImportError:
    HAS_ML_DTYPES = False

# ---------------------------------------------------------------------------
# ModuleType enum (mirrors module_type.hpp exactly)
# ---------------------------------------------------------------------------
class ModuleType:
    NONE_MODULE_TYPE              = 0
    SEQUENTIAL_T                  = 1
    LINEAR_T                      = 2
    RELU_T                        = 3
    SIGMOID_T                     = 4
    TANH_T                        = 5
    DROPOUT_T                     = 6
    LAYERNORM_T                   = 7
    EMBEDDING_T                   = 8
    GRU_T                         = 9
    LSTM_T                        = 10
    MIGRATE_CPU_T                 = 11
    MIGRATE_GPU_T                 = 12
    SOFTMAX_T                     = 13
    LOGSOFTMAX_T                  = 14
    QRACK_NEURON_T                = 15
    QRACK_NEURON_LAYER_T          = 16
    MULTIHEAD_ATTENTION_T         = 17
    TRANSFORMER_ENCODER_LAYER_T   = 18
    GELU_T                        = 19
    MEAN_T                        = 20
    MIN_T                         = 21
    MAX_T                         = 22
    RESHAPE_T                     = 23
    VARIANCE_T                    = 24
    STDDEV_T                      = 25
    POSITIONAL_ENCODING_T         = 26
    MEAN_CENTER_T                 = 27
    FLATTEN_T                     = 28
    LEARNED_POSITIONAL_ENCODING_T = 29
    RMS_NORM_T                    = 30
    ROPE_T                        = 31
    SWIGLU_T                      = 32
    QWEN_DECODER_LAYER_T          = 33
    MULTIHEAD_ATTENTION_QK_NORM_T = 34
    QUANTIZED_LINEAR_T            = 35
    MIXTURE_OF_EXPERTS_T          = 36
    GATED_DELTA_NET_T             = 37
    MULTIHEAD_ATTENTION_GATED_T   = 38
    PARTIAL_ROPE_T                = 39
    MIXTURE_OF_EXPERTS_SHARED_T   = 40
    MULTIHEAD_ATTENTION_INDEXED_T = 41
    HYPER_CONNECTION_T            = 42
    HYPER_DECODER_LAYER_T         = 43
    NGRAM_LAYER_T                 = 44
    GATED_DELTA_NET_SIGMOID_T     = 45

# StorageType enum — matches storage_type.hpp exactly.
class StorageType:
    NONE_STORAGE_TYPE  = 0
    REAL_CPU_DENSE     = 1
    REAL_GPU_DENSE     = 2
    COMPLEX_CPU_DENSE  = 3
    COMPLEX_GPU_DENSE  = 4
    INT_CPU_DENSE      = 5
    INT_GPU_DENSE      = 6
    REAL_CPU_SPARSE    = 7
    COMPLEX_CPU_SPARSE = 8

gpu_thresh = (1 << 18) * os.cpu_count()

# ---------------------------------------------------------------------------
# Low-level binary writers
# (All integers are little-endian to match x86 native; adjust if needed.)
# tcapint = uint64_t, symint = int64_t, real1 = float32, bool = uint8
# ---------------------------------------------------------------------------
def w_uint32(f, x):  f.write(struct.pack('<I', int(x)))
def w_uint64(f, x):  f.write(struct.pack('<Q', int(x)))
def w_int64(f, x):   f.write(struct.pack('<q', int(x)))
def w_float32(f, x): f.write(struct.pack('<f', float(x)))
def w_bool(f, x):    f.write(struct.pack('?', bool(x)))

def write_module_type(f, mtype): w_uint32(f, mtype)
def write_tcapint(f, x):         w_uint64(f, x)
def write_symint(f, x):          w_int64(f, x)
def write_real(f, x):            w_float32(f, x)
def write_bool(f, x):            w_bool(f, x)

# ---------------------------------------------------------------------------
# Storage writer
# Matches Storage::save() exactly:
#   write_storage_type(os, stype)      → uint32
#   Serializer::write_tcapint(os, size) → uint64
#   <inheriting class writes elements>
#
# For REAL_CPU_DENSE each element is a float32 (real1).
# We always write CPU dense storage — Weed will migrate to GPU if needed.
# Sparse formats are not generated here (no equivalent in HF dense weights).
# ---------------------------------------------------------------------------
def write_storage(f, arr: np.ndarray):
    # Weed is column-major (Fortran order) — flatten accordingly.
    # (Without a copy, if it already is: weights can be over a gigabyte.)
    flat = np.asarray(arr, dtype=np.float32).ravel(order='F')
    # if arr.size > gpu_thresh:
    #     w_uint32(f, StorageType.REAL_GPU_DENSE)  # stype
    # else:
    w_uint32(f, StorageType.REAL_CPU_DENSE)  # stype
    write_symint(f, -1)                      # device ID (GPU)
    write_tcapint(f, flat.size)              # size (element count)
    f.write(flat.data)                  # raw float32 elements, column-major

# ---------------------------------------------------------------------------
# Parameter writer
# Matches Parameter::save(): offset | ndim | (shape,stride)* | storage
# Strides are C-contiguous (row-major).
# ---------------------------------------------------------------------------
DEBUG = False  # set to True to print file offsets for each parameter written

def write_parameter(f, arr: np.ndarray, offset: int = 0, label: str = ''):
    # Weed uses column-major (Fortran) strides: stride[0]=1, stride[i]=prod(shape[:i])
    # This matches the stride computation in forward_int exactly.
    arr_f = np.asfortranarray(arr, dtype=np.float32)
    shape = list(arr_f.shape)
    ndim  = len(shape)
    strides = [1] * ndim
    for i in range(1, ndim):
        strides[i] = strides[i - 1] * shape[i - 1]

    if DEBUG:
        print(f"  PARAM @{f.tell():>10d}  shape={shape}  strides={strides}  {label}")

    write_symint(f, -1)
    write_tcapint(f, offset)
    write_tcapint(f, ndim)
    for s, st in zip(shape, strides):
        write_tcapint(f, s)
        write_tcapint(f, st)
    write_storage(f, arr_f)

# ---------------------------------------------------------------------------
# Module writers — one function per ModuleType used in conversion
# ---------------------------------------------------------------------------
# Weight quantization, set from the CLI. (0 bits stores weights as float32.)
WEIGHT_QUANT_BITS = 0
WEIGHT_ROTATION = 1
WEIGHT_SEED = 0

# RotationType enum (mirrors seeded_rotation.hpp)
ROTATIONS = {'none': 0, 'unitary': 1, 'hadamard': 2, 'haar': 3}
# Mirrors QuantizedLinear::BLOCK
QUANT_BLOCK = 64
# Least mean squared error for a normal distribution, by bits
QUANT_STEPS = {4: 0.3352, 8: 0.0308}

def mt19937_64(seed):
    """Raw output of C++ std::mt19937_64 (which numpy doesn't have)"""
    mask = (1 << 64) - 1
    mt = [seed & mask]
    for i in range(1, 312):
        mt.append((6364136223846793005 * (mt[-1] ^ (mt[-1] >> 62)) + i) & mask)
    while True:
        for i in range(312):
            x = ((mt[i] & 0xFFFFFFFF80000000)
                 | (mt[(i + 1) % 312] & 0x7FFFFFFF))
            mt[i] = (mt[(i + 156) % 312] ^ (x >> 1)
                     ^ (0xB5026F5AA96619E9 if x & 1 else 0))
        for x in mt:
            x ^= (x >> 29) & 0x5555555555555555
            x ^= (x << 17) & 0x71D67FFFEDA60000
            x ^= (x << 37) & 0xFFF7EEE000000000
            yield x ^ (x >> 43)

def rotation_matrix(rotation, seed, block):
    """
    The orthogonal matrix, R, of Weed's SeededRotation: "apply" is v @ R.
    """
    R = np.eye(block)
    rng = mt19937_64(seed)
    if rotation == ROTATIONS['hadamard']:
        signs = np.array([-1.0 if next(rng) >> 63 else 1.0
                          for _ in range(block)])
        H = np.ones((1, 1))
        while len(H) < block:
            H = np.block([[H, H], [H, -H]])
        R = signs[:, None] * H / np.sqrt(block)
    elif rotation:
        # Pairs of values are complex amplitudes, and each index bit of those
        # is a qubit, with a random unitary of its own.
        z = R[:, 0::2] + 1j * R[:, 1::2]
        is_haar = rotation == ROTATIONS['haar']
        if not is_haar:
            z = z * np.exp([2j * np.pi * ((next(rng) >> 11) / 2.0**53)
                            for _ in range(block // 2)])
        s = 1
        while s < (block // 2):
            p = (next(rng) >> 11) / 2.0**53 if is_haar else 0.5
            phi, lam = ((next(rng) >> 11) / 2.0**53 for _ in range(2))
            phi, lam = 2 * np.pi * phi, 2 * np.pi * lam
            c, n = np.sqrt(1 - p), np.sqrt(p)
            z = z.reshape(block, -1, 2, s)
            x, y = z[:, :, 0], z[:, :, 1]
            z = np.stack([c * x - np.exp(1j * lam) * n * y,
                          np.exp(1j * phi) * n * x
                          + np.exp(1j * (phi + lam)) * c * y], axis=2)
            s *= 2
        z = z.reshape(block, -1)
        R = np.stack([z.real, z.imag], axis=2).reshape(block, block)
    return R

def quantize_weight(weight, bits, rotation, seed):
    """
    Compress (out_features, in_features) weights, as Weed's QuantizedLinear.

    Returns (scales, codes): float32, (out_features, blocks), and the packed
    bytes, (out_features, blocks * QUANT_BLOCK * bits / 8).
    """
    out_f, in_f = weight.shape
    blocks = -(-in_f // QUANT_BLOCK)
    R = rotation_matrix(rotation, seed, QUANT_BLOCK).astype(np.float32)
    half = 1 << (bits - 1)
    scales = np.empty((out_f, blocks), np.float32)
    codes = np.empty((out_f, blocks * QUANT_BLOCK * bits // 8), np.uint8)
    # (In parts, to save memory)
    for i in range(0, out_f, 4096):
        w = np.asarray(weight[i:i + 4096], np.float32)
        w = np.pad(w, ((0, 0), (0, blocks * QUANT_BLOCK - in_f)))
        w = w.reshape(len(w), blocks, QUANT_BLOCK) @ R
        rms = np.sqrt(np.mean(w * w, axis=2, keepdims=True))
        # (Blocks of zeros are left with a scale of 0.)
        step = np.where(rms > 0, rms * QUANT_STEPS[bits], 1)
        q = np.clip(np.floor(w / step), -half, half - 1)
        # The least-squares scale, given the codes
        scales[i:i + 4096] = (np.sum((q + 0.5) * w, axis=2)
                              / np.sum((q + 0.5) ** 2, axis=2))
        q = q.astype(np.int8).view(np.uint8).reshape(len(w), -1)
        if bits == 4:
            q = (q[:, 0::2] & 15) | (q[:, 1::2] << 4)
        codes[i:i + 4096] = q
    return scales, codes

def write_quantized_linear(f, weight: np.ndarray, bias=None, label=''):
    """weight from HF: (out_features, in_features)"""
    global WEIGHT_SEED
    out_f, in_f = weight.shape
    if DEBUG:
        print(f" QUANTIZED_LINEAR @{f.tell():>10d}  in={in_f} out={out_f}  {label}")
    scales, codes = quantize_weight(weight, WEIGHT_QUANT_BITS, WEIGHT_ROTATION,
                                    WEIGHT_SEED)
    write_module_type(f, ModuleType.QUANTIZED_LINEAR_T)
    write_tcapint(f, in_f)
    write_tcapint(f, out_f)
    write_symint(f, WEIGHT_QUANT_BITS)
    write_symint(f, WEIGHT_ROTATION)
    w_uint64(f, WEIGHT_SEED)
    f.write(scales.data)
    f.write(codes.data)
    has_bias = bias is not None
    write_bool(f, has_bias)
    if has_bias:
        write_parameter(f, bias, label=f'{label}.bias')
    # A different rotation for the next matrix
    WEIGHT_SEED += 1

def write_linear(f, weight: np.ndarray, bias=None, label='', quantize=True):
    """weight from HF: (out_features, in_features) — Weed expects (in_features, out_features)."""
    if WEIGHT_QUANT_BITS and quantize:
        write_quantized_linear(f, weight, bias, label)
        return
    weight = weight.T   # (in_features, out_features)
    in_f, out_f = weight.shape
    if DEBUG:
        print(f" LINEAR @{f.tell():>10d}  in={in_f} out={out_f}  {label}")
    write_module_type(f, ModuleType.LINEAR_T)
    write_tcapint(f, in_f)
    write_tcapint(f, out_f)
    write_parameter(f, weight, label=f'{label}.weight')
    has_bias = bias is not None
    write_bool(f, has_bias)
    if has_bias:
        write_parameter(f, bias, label=f'{label}.bias')

def write_layernorm(f, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5, label=''):
    features = gamma.shape[0]
    if DEBUG:
        print(f" LAYERNORM @{f.tell():>10d}  features={features}  {label}")
    write_module_type(f, ModuleType.LAYERNORM_T)
    write_tcapint(f, features)
    write_real(f, eps)
    # Weed stores gamma/beta as [1, 1, features] (3D) — first two strides are 1
    write_parameter(f, gamma.reshape(1, 1, features), label=f'{label}.gamma')
    write_parameter(f, beta.reshape(1, 1, features),  label=f'{label}.beta')

def write_gelu(f):
    write_module_type(f, ModuleType.GELU_T)

def write_embedding(f, weight: np.ndarray, label=''):
    """weight shape: (num_embeddings, embedding_dim)"""
    num_emb, emb_dim = weight.shape
    if DEBUG:
        print(f" EMBEDDING @{f.tell():>10d}  num_emb={num_emb} emb_dim={emb_dim}  {label}")
    write_module_type(f, ModuleType.EMBEDDING_T)
    write_tcapint(f, num_emb)
    write_tcapint(f, emb_dim)
    write_parameter(f, weight, label=f'{label}.weight')

def write_learned_positional_encoding(f, weight: np.ndarray, label=''):
    """
    weight from HF: (max_len, d_model)
    Weed stores pos_encoding as shape [1, max_len, d_model] (3D) with
    column-major strides [1, 1, max_len] — matching LearnedPositionalEncoding
    constructor: Parameter(init, {1U, max_len, d_model}, dtag)
    """
    max_len, d_model = weight.shape
    if DEBUG:
        print(f" LEARNEDPOS @{f.tell():>10d}  max_len={max_len} d_model={d_model}  {label}")
    write_module_type(f, ModuleType.LEARNED_POSITIONAL_ENCODING_T)
    write_tcapint(f, max_len)
    write_tcapint(f, d_model)
    # Reshape to [1, max_len, d_model] to match Weed's internal representation
    weight_3d = weight.reshape(1, max_len, d_model)
    write_parameter(f, weight_3d, label=f'{label}.weight')

def write_reshape(f, shape, label=''):
    """Write a Reshape module. Use -1 for dynamic/inferred dimensions."""
    if DEBUG:
        print(f" RESHAPE @{f.tell():>10d}  shape={shape}  {label}")
    write_module_type(f, ModuleType.RESHAPE_T)
    write_tcapint(f, len(shape))
    for s in shape:
        write_symint(f, s)  # symint allows -1 for dynamic dims

# KV cache quantization bits (TurboQuant-based), set from the CLI.
# 0 stores keys and values exactly; anything else is lossy.
KV_QUANT_BITS = 0

# Longest sequence for Qwen3.5 (and later) and Qwen3-VL models, set from the CLI
MAX_SEQ_LEN = 40960

def head_permutations(num_heads, num_kv_heads, head_dim):
    """
    Map the HF attention-head layout onto Weed's.

    HF (row-major) splits the projection output into heads as
        feature = head * head_dim + j
    Weed is column-major, so MultiHeadAttention's reshape of (B, T, features)
    to (B, T, heads, head_dim) splits it as
        feature = head + heads * j
    Both are self-consistent, but pretrained weights have to be re-ordered from
    one to the other, or every head mixes features from all the HF heads.

    For grouped-query attention, HF pairs query head h with key/value head
    (h // groups), while Weed pairs query head h' with key/value head
    (h' % num_kv_heads), so the query heads are re-ordered to match, as well.

    Returns (q_perm, kv_perm): weed_feature -> hf_feature index arrays, for the
    Q (and attention output) features and for the K/V features.
    """
    if num_heads % num_kv_heads:
        raise ValueError("num_heads must be divisible by num_kv_heads")
    groups = num_heads // num_kv_heads
    q_perm = np.empty(num_heads * head_dim, dtype=np.int64)
    for d in range(num_heads * head_dim):
        wh, j = d % num_heads, d // num_heads
        hf_head = (wh % num_kv_heads) * groups + (wh // num_kv_heads)
        q_perm[d] = hf_head * head_dim + j
    kv_perm = np.empty(num_kv_heads * head_dim, dtype=np.int64)
    for d in range(num_kv_heads * head_dim):
        kv_perm[d] = (d % num_kv_heads) * head_dim + (d // num_kv_heads)
    return q_perm, kv_perm

def rotary_permutation(head_dim, rotary_dim):
    """
    HF rotates the pairs (i, i + rotary_dim / 2) of the first rotary_dim
    features of a head, and Weed always pairs (i, i + head_dim / 2). So, for
    partial rotary embeddings, re-order the features of queries and keys.

    Returns weed_feature -> hf_feature, for one head.
    """
    half, rot = head_dim // 2, rotary_dim // 2
    rest = np.arange(rotary_dim, head_dim)
    return np.concatenate([np.arange(rot), rest[:half - rot],
                           np.arange(rot, rotary_dim), rest[half - rot:]])

def write_multihead_attention(f, W_q, b_q, W_k, b_k, W_v, b_v, W_o, b_o,
                               d_model, num_heads, num_kv_heads, head_dim=None,
                               rope_params=None, mask_val=-1e9, label='attn',
                               q_norm=None, k_norm=None, W_gate=None,
                               write_indexer=None):
    """
    W_* are in HF Linear convention: (out_features, in_features).

    q_norm and k_norm are the optional (head_dim,) RMSNorm weights of Qwen3.
    Every head shares them, so they need no re-ordering by head.

    W_gate is the optional projection of Qwen3.5 that gates the output.

    write_indexer(f) writes the optional token indexer of Qwen4.
    """
    if head_dim is None:
        head_dim = d_model // num_heads

    # Re-order head features from the HF layout to the Weed layout.
    q_perm, kv_perm = head_permutations(num_heads, num_kv_heads, head_dim)
    qr_perm, kr_perm = q_perm, kv_perm
    rotary_dim = (rope_params or {}).get('rotary_dim', head_dim)
    if rotary_dim != head_dim:
        order = rotary_permutation(head_dim, rotary_dim)
        # Within each head, keep the head, and re-order its features.
        def reorder(perm, heads):
            return perm[np.arange(heads * head_dim) % heads
                        + heads * order.repeat(heads)]
        qr_perm = reorder(q_perm, num_heads)
        kr_perm = reorder(kv_perm, num_kv_heads)
        if q_norm is not None:
            q_norm, k_norm = q_norm[order], k_norm[order]
    W_q = W_q[qr_perm, :]
    W_k = W_k[kr_perm, :]
    W_v = W_v[kv_perm, :]
    W_o = W_o[:, q_perm]
    if b_q is not None:
        b_q = b_q[qr_perm]
    if b_k is not None:
        b_k = b_k[kr_perm]
    if b_v is not None:
        b_v = b_v[kv_perm]

    has_qk_norm = q_norm is not None
    write_module_type(f, ModuleType.MULTIHEAD_ATTENTION_INDEXED_T
                      if write_indexer is not None else
                      ModuleType.MULTIHEAD_ATTENTION_GATED_T
                      if W_gate is not None else
                      ModuleType.MULTIHEAD_ATTENTION_QK_NORM_T if has_qk_norm
                      else ModuleType.MULTIHEAD_ATTENTION_T)
    write_real(f, mask_val)
    write_symint(f, d_model)
    write_symint(f, num_heads)
    write_symint(f, num_kv_heads)
    write_symint(f, head_dim)
    write_bool(f, True)  # use_kv_cache — always True for converted models
    write_symint(f, KV_QUANT_BITS)  # TurboQuant-based KV cache quantization
    write_linear(f, W_q, b_q, label=f'{label}.W_q')
    write_linear(f, W_k, b_k, label=f'{label}.W_k')
    write_linear(f, W_v, b_v, label=f'{label}.W_v')
    write_linear(f, W_o, b_o, label=f'{label}.W_o')
    has_rope = rope_params is not None
    write_bool(f, has_rope)
    if has_rope:
        write_rope(f, **rope_params)
    if W_gate is not None:
        write_bool(f, has_qk_norm)
        write_linear(f, W_gate[q_perm, :], None, label=f'{label}.W_gate')
    if has_qk_norm:
        write_rmsnorm(f, q_norm, label=f'{label}.q_norm')
        write_rmsnorm(f, k_norm, label=f'{label}.k_norm')
    if write_indexer is not None:
        write_indexer(f)

def write_transformer_encoder_layer(f, tensors, layer_idx, config, mask_val):
    d_model   = config['d_model']
    d_ff      = config['d_ff']
    num_heads = config['num_heads']
    arch      = config.get('arch', 'gpt2')

    if arch == 'gpt2':
        pfx = f'h.{layer_idx}'
        # GPT-2 fuses Q,K,V into one matrix: (3*d_model, d_model)
        c_attn_w = tensors[f'{pfx}.attn.c_attn.weight']   # (d_model, 3*d_model)
        c_attn_b = tensors.get(f'{pfx}.attn.c_attn.bias')
        c_proj_w = tensors[f'{pfx}.attn.c_proj.weight']
        c_proj_b = tensors.get(f'{pfx}.attn.c_proj.bias')

        # GPT-2 uses Conv1D which stores weights as (in, out) natively.
        # We transpose to (out, in) here to match standard HF Linear convention,
        # then write_linear will transpose again to (in, out) for Weed.
        # Net effect: two transposes = back to original (in, out) GPT-2 layout,
        # which is what Weed expects.
        W_qkv = c_attn_w.T  # (3*d_model, d_model) — now (out, in) HF convention
        W_q = W_qkv[:d_model, :]
        W_k = W_qkv[d_model:2*d_model, :]
        W_v = W_qkv[2*d_model:, :]

        b_q = b_k = b_v = None
        if c_attn_b is not None:
            b_q = c_attn_b[:d_model]
            b_k = c_attn_b[d_model:2*d_model]
            b_v = c_attn_b[2*d_model:]

        W_o = c_proj_w.T   # (d_model, d_model) — now (out, in) HF convention
        b_o = c_proj_b

        ff1_w = tensors[f'{pfx}.mlp.c_fc.weight'].T    # (d_ff, d_model)
        ff1_b = tensors.get(f'{pfx}.mlp.c_fc.bias')
        ff2_w = tensors[f'{pfx}.mlp.c_proj.weight'].T  # (d_model, d_ff)
        ff2_b = tensors.get(f'{pfx}.mlp.c_proj.bias')

        ln1_g = tensors[f'{pfx}.ln_1.weight']
        ln1_b = tensors[f'{pfx}.ln_1.bias']
        ln2_g = tensors[f'{pfx}.ln_2.weight']
        ln2_b = tensors[f'{pfx}.ln_2.bias']
        ln_eps = config.get('layer_norm_epsilon', 1e-5)

    elif arch == 'bert':
        pfx = f'encoder.layer.{layer_idx}'
        W_q = tensors[f'{pfx}.attention.self.query.weight']
        b_q = tensors.get(f'{pfx}.attention.self.query.bias')
        W_k = tensors[f'{pfx}.attention.self.key.weight']
        b_k = tensors.get(f'{pfx}.attention.self.key.bias')
        W_v = tensors[f'{pfx}.attention.self.value.weight']
        b_v = tensors.get(f'{pfx}.attention.self.value.bias')
        W_o = tensors[f'{pfx}.attention.output.dense.weight']
        b_o = tensors.get(f'{pfx}.attention.output.dense.bias')

        ff1_w = tensors[f'{pfx}.intermediate.dense.weight']
        ff1_b = tensors.get(f'{pfx}.intermediate.dense.bias')
        ff2_w = tensors[f'{pfx}.output.dense.weight']
        ff2_b = tensors.get(f'{pfx}.output.dense.bias')

        ln1_g = tensors[f'{pfx}.attention.output.LayerNorm.weight']
        ln1_b = tensors[f'{pfx}.attention.output.LayerNorm.bias']
        ln2_g = tensors[f'{pfx}.output.LayerNorm.weight']
        ln2_b = tensors[f'{pfx}.output.LayerNorm.bias']
        ln_eps = config.get('layer_norm_eps', 1e-12)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    write_module_type(f, ModuleType.TRANSFORMER_ENCODER_LAYER_T)
    write_tcapint(f, d_model)
    write_tcapint(f, d_ff)
    write_tcapint(f, num_heads)
    write_multihead_attention(f, W_q, b_q, W_k, b_k, W_v, b_v, W_o, b_o,
                               d_model, num_heads, num_heads, None, None,
                               mask_val)
    write_linear(f, ff1_w, ff1_b)
    write_linear(f, ff2_w, ff2_b)
    write_layernorm(f, ln1_g, ln1_b, ln_eps)
    write_layernorm(f, ln2_g, ln2_b, ln_eps)
    write_gelu(f)  # activation — adjust if arch uses ReLU etc.

def write_qwen_transformer_layer(f, tensors, layer_idx, config, mask_val):
    """
    Qwen decoder layer. Key differences from GPT-2/BERT:
    - Separate q_proj, k_proj, v_proj (GQA: k/v heads may be fewer)
    - SwiGLU FFN: gate_proj + up_proj → silu(gate) * up → down_proj
    - RMSNorm instead of LayerNorm (no beta/bias — we write zeros)
    - Rotary embeddings are baked into weights; no explicit pos encoding module
    - Qwen3 has an RMSNorm on the queries and keys of each head, and no biases
    - Qwen3.5 has linear attention in most layers, and an output gate and
      partial rotary embeddings in the others
    """
    d_model      = config['d_model']
    num_heads    = config['num_heads']
    num_kv_heads = config['num_kv_heads']
    pfx          = f'model.layers.{layer_idx}'

    # Qwen3.5 and later store these norms as the difference from 1.
    shift = 1.0 if config.get('is_hybrid') else 0.0
    if config.get('hc_count'):
        write_hyper_decoder_layer(f, tensors, pfx, config, shift)
        return
    write_module_type(f, ModuleType.QWEN_DECODER_LAYER_T)
    write_tcapint(f, d_model)
    write_tcapint(f, num_heads)
    write_tcapint(f, num_kv_heads)
    write_qwen_mixer(f, tensors, pfx, config, shift)
    write_qwen_mlp(f, tensors, pfx, config)
    for name in ('input_layernorm', 'post_attention_layernorm'):
        write_rmsnorm(f, tensors[f'{pfx}.{name}.weight'] + shift,
                      config.get('layer_norm_eps', 1e-6),
                      label=f'{pfx}.{name}')

def write_qwen_mixer(f, tensors, pfx, config, shift):
    if f'{pfx}.linear_attn.in_proj_qkv.weight' in tensors:
        write_gated_delta_net(f, tensors, f'{pfx}.linear_attn', config)
    else:
        write_qwen_attention(f, tensors, f'{pfx}.self_attn', config, shift)

def write_qwen_mlp(f, tensors, pfx, config):
    if config.get('num_experts'):
        write_mixture_of_experts(f, tensors, f'{pfx}.mlp', config)
    else:
        write_swiglu(f, tensors[f'{pfx}.mlp.gate_proj.weight'],
                     tensors[f'{pfx}.mlp.up_proj.weight'],
                     tensors[f'{pfx}.mlp.down_proj.weight'],
                     label=f'{pfx}.mlp')

def write_hyper_decoder_layer(f, tensors, pfx, config, shift):
    """
    Qwen4 decoder layer: like the one of Qwen3.5, but with several residual
    streams, and features of word groups from a large table in some layers
    """
    write_module_type(f, ModuleType.HYPER_DECODER_LAYER_T)
    has_ngram = f'{pfx}.ple.key_proj.weight' in tensors
    write_bool(f, has_ngram)
    if has_ngram:
        write_ngram_layer(f, tensors, f'{pfx}.ple', config, shift)
    write_hyper_connection(f, tensors, f'{pfx}.attn_hyper_connection', config,
                           shift)
    write_qwen_mixer(f, tensors, pfx, config, shift)
    write_hyper_connection(f, tensors, f'{pfx}.mlp_hyper_connection', config,
                           shift)
    write_qwen_mlp(f, tensors, pfx, config)

def write_hyper_connection(f, tensors, pfx, config, shift):
    if DEBUG:
        print(f" HYPER_CONNECTION @{f.tell():>10d}  {pfx}")
    write_module_type(f, ModuleType.HYPER_CONNECTION_T)
    write_tcapint(f, config['d_model'])
    write_tcapint(f, config['hc_count'])
    write_real(f, config['layer_norm_eps'])
    write_parameter(f, tensors[f'{pfx}.hc_norm.weight'] + shift,
                    label=f'{pfx}.hc_norm')
    for name in ('input_mix_weight_down', 'input_mix_weight_up'):
        write_linear(f, tensors[f'{pfx}.{name}.weight'], None,
                     label=f'{pfx}.{name}')
    inject = tensors.get(f'{pfx}.block_inject_weight.weight')
    write_bool(f, inject is not None)
    if inject is not None:
        write_linear(f, inject, None, label=f'{pfx}.block_inject_weight',
                     quantize=False)

def write_ngram_layer(f, tensors, pfx, config, shift):
    if DEBUG:
        print(f" NGRAM_LAYER @{f.tell():>10d}  {pfx}")
    e = f'{pfx}.ple_embedding'
    conv = tensors[f'{pfx}.conv1d.weight']
    write_module_type(f, ModuleType.NGRAM_LAYER_T)
    write_tcapint(f, config['d_model'])
    write_tcapint(f, config['hc_count'])
    write_tcapint(f, config['ngram_size'])
    write_tcapint(f, config['heads_per_ngram'])
    write_symint(f, config['eos_token_id'])
    write_tcapint(f, conv.shape[2])
    write_real(f, config['layer_norm_eps'])
    for name in ('layer_multipliers', 'ngram_heads_vocab_sizes',
                 'ngram_heads_offsets'):
        values = tensors[f'{e}.{name}']
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{e}.{name} must have integers")
        for v in values:
            write_symint(f, v)
    for name in ('key_proj', 'value_proj'):
        write_linear(f, tensors[f'{pfx}.{name}.weight'], None,
                     label=f'{pfx}.{name}')
    for name in ('norm_key', 'norm_query', 'norm_conv'):
        write_parameter(f, tensors[f'{pfx}.{name}.weight'] + shift,
                        label=f'{pfx}.{name}')
    # (features, 1, kernel size) -> (kernel size, features)
    write_parameter(f, conv[:, 0, :].T, label=f'{pfx}.conv1d')
    # (This can be cut into parts, to be put together in numeric order.)
    parts = sorted((k for k in tensors
                    if k.startswith(f'{e}.ngram_embedding.')),
                   key=lambda k: [int(n) for n in re.findall(r'\d+', k)])
    write_row_table(f, tensors, parts)

def quantize_rows(rows):
    """8 bits for each element, and one scale for each row"""
    scales = np.abs(rows).max(axis=1, keepdims=True) / 127
    codes = np.rint(rows / np.where(scales > 0, scales, 1)).astype(np.int8)
    out = np.empty((len(rows), 4 + rows.shape[1]), np.uint8)
    out[:, :4] = scales.astype('<f4').view(np.uint8)
    out[:, 4:] = codes.view(np.uint8)
    return out

def write_row_table(f, tensors, parts):
    """
    Weed's RowTable, which stays in the model file: parts are the names of
    (rows, features) tensors.
    """
    is_bfloat16 = getattr(tensors, 'is_bfloat16', lambda k: False)
    bits = (8 if WEIGHT_QUANT_BITS else
            16 if all(is_bfloat16(k) for k in parts) else 32)
    count_at = f.tell()
    write_tcapint(f, 0)  # rows: not known yet
    dim, rows = None, 0
    for i, k in enumerate(parts):
        if len(parts) > 1:
            print(f"  Lookup table: part {i + 1} of {len(parts)}", end='\r',
                  flush=True)
        part = tensors[k]
        if dim is None:
            dim = part.shape[1]
            write_tcapint(f, dim)
            write_symint(f, bits)
        elif part.shape[1] != dim:
            raise ValueError(f"{k} doesn't match the other parts")
        rows += len(part)
        for j in range(0, len(part), 1 << 16):
            v = part[j:j + (1 << 16)]
            if bits == 8:
                v = quantize_rows(v)
            elif bits == 16:
                # (Exact, since these were bfloat16: the upper half of a float)
                v = np.ascontiguousarray(v).view('<u2')[:, 1::2]
            f.write(np.ascontiguousarray(v).data)
    if len(parts) > 1:
        print()
    end = f.tell()
    f.seek(count_at)
    write_tcapint(f, rows)
    f.seek(end)

def write_token_indexer(f, tensors, pfx, config, shift):
    write_tcapint(f, config['indexer_n_heads'])
    write_tcapint(f, config['indexer_head_dim'])
    write_tcapint(f, config['indexer_budget'])
    write_tcapint(f, config['indexer_compress_ratio'])
    write_real(f, config['layer_norm_eps'])
    write_linear(f, tensors[f'{pfx}.index_qk_proj.weight'], None,
                 label=f'{pfx}.index_qk_proj')
    for name in ('q_layernorm', 'k_layernorm'):
        write_parameter(f, tensors[f'{pfx}.{name}.weight'] + shift,
                        label=f'{pfx}.{name}')

def write_qwen_attention(f, tensors, pfx, config, shift):
    """Attention with keys and values for every token"""
    num_heads = config['num_heads']
    head_dim = config.get('head_dim', 128)

    W_q = tensors[f'{pfx}.q_proj.weight']
    b_q = tensors.get(f'{pfx}.q_proj.bias')
    W_gate = None
    if config.get('is_hybrid'):
        # For each head: head_dim query features, and then its output gate
        W = W_q.reshape(num_heads, 2, head_dim, -1)
        W_q = W[:, 0].reshape(num_heads * head_dim, -1)
        W_gate = W[:, 1].reshape(num_heads * head_dim, -1)
    norms = [tensors.get(f'{pfx}.{n}_norm.weight') for n in 'qk']
    if norms[0] is not None:
        norms = [n + shift for n in norms]
    write_indexer = None
    if f'{pfx}.indexer.index_qk_proj.weight' in tensors:
        def write_indexer(f):
            write_token_indexer(f, tensors, f'{pfx}.indexer', config, shift)
    write_multihead_attention(
        f, W_q, b_q,
        tensors[f'{pfx}.k_proj.weight'], tensors.get(f'{pfx}.k_proj.bias'),
        tensors[f'{pfx}.v_proj.weight'], tensors.get(f'{pfx}.v_proj.bias'),
        tensors[f'{pfx}.o_proj.weight'], tensors.get(f'{pfx}.o_proj.bias'),
        config['d_model'], num_heads,
        head_dim=head_dim,
        num_kv_heads=config['num_kv_heads'],
        rope_params={
            'head_dim': head_dim,
            'max_seq_len': config.get('max_position_embeddings', 2048),
            'base': config.get('rope_theta', 10000.0),
            'rotary_dim': config.get('rotary_dim', head_dim),
        },
        mask_val=config.get('mask_val', -1e9),
        q_norm=norms[0], k_norm=norms[1], W_gate=W_gate,
        write_indexer=write_indexer)

def write_gated_delta_net(f, tensors, pfx, config):
    """The linear attention of Qwen3.5 and later"""
    if DEBUG:
        print(f" GATED_DELTA_NET @{f.tell():>10d}  {pfx}")
    write_module_type(f, ModuleType.GATED_DELTA_NET_SIGMOID_T
                      if config.get('output_gate_type') == 'sigmoid'
                      else ModuleType.GATED_DELTA_NET_T)
    write_tcapint(f, config['d_model'])
    write_tcapint(f, config['linear_num_key_heads'])
    write_tcapint(f, config['linear_num_value_heads'])
    write_tcapint(f, config['linear_key_head_dim'])
    write_tcapint(f, config['linear_value_head_dim'])
    write_tcapint(f, config['linear_conv_kernel_dim'])
    write_real(f, config['layer_norm_eps'])
    write_bool(f, True)  # use_cache
    # (Projections b and a are tiny, and errors in them would add up over many
    # tokens, so they keep full precision.)
    for name in ('in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a',
                 'out_proj'):
        write_linear(f, tensors[f'{pfx}.{name}.weight'], None,
                     label=f'{pfx}.{name}',
                     quantize=name not in ('in_proj_b', 'in_proj_a'))
    # (features, 1, kernel size) -> (kernel size, features)
    write_parameter(f, tensors[f'{pfx}.conv1d.weight'][:, 0, :].T,
                    label=f'{pfx}.conv1d')
    write_parameter(f, tensors[f'{pfx}.dt_bias'], label=f'{pfx}.dt_bias')
    write_parameter(f, tensors[f'{pfx}.A_log'], label=f'{pfx}.A_log')
    write_parameter(f, tensors[f'{pfx}.norm.weight'], label=f'{pfx}.norm')

def write_rmsnorm(f, gamma: np.ndarray, eps: float = 1e-6, label=''):
    hidden_size = gamma.shape[0]
    if DEBUG:
        print(f" RMSNORM @{f.tell():>10d}  hidden_size={hidden_size}  {label}")
    write_module_type(f, ModuleType.RMS_NORM_T)
    write_symint(f, -1)          # axis = -1
    write_tcapint(f, hidden_size)
    # weight: shape [hidden_size], stride [1], initialised to gamma
    write_parameter(f, gamma.reshape(hidden_size), label=f'{label}.weight')

def write_rope(f, head_dim: int, max_seq_len: int = 2048,
               base: float = 10000.0, rotary_dim=None, label=''):
    if DEBUG:
        print(f" ROPE @{f.tell():>10d}  head_dim={head_dim}  "
              f"max_seq_len={max_seq_len}  base={base}  {label}")
    is_partial = rotary_dim not in (None, head_dim)
    write_module_type(f, ModuleType.PARTIAL_ROPE_T if is_partial
                      else ModuleType.ROPE_T)
    write_tcapint(f, head_dim)
    write_tcapint(f, max_seq_len)
    write_real(f, base)
    if is_partial:
        write_tcapint(f, rotary_dim)

def write_swiglu(f, gate_w: np.ndarray, up_w: np.ndarray,
                 down_w: np.ndarray, label=''):
    hidden_size        = gate_w.shape[1]   # (d_ff, d_model) → in = d_model
    intermediate_size  = gate_w.shape[0]   # out = d_ff
    if DEBUG:
        print(f" SWIGLU @{f.tell():>10d}  "
              f"hidden={hidden_size} intermediate={intermediate_size}  {label}")
    write_module_type(f, ModuleType.SWIGLU_T)
    write_tcapint(f, hidden_size)
    write_tcapint(f, intermediate_size)
    write_linear(f, gate_w, None, label=f'{label}.gate_proj')
    write_linear(f, up_w,   None, label=f'{label}.up_proj')
    write_linear(f, down_w, None, label=f'{label}.down_proj')

def write_mixture_of_experts(f, tensors, pfx, config):
    """The sparse feed-forward part of a Qwen MoE layer"""
    if DEBUG:
        print(f" MIXTURE_OF_EXPERTS @{f.tell():>10d}  {pfx}")
    has_shared = f'{pfx}.shared_expert_gate.weight' in tensors
    write_module_type(f, ModuleType.MIXTURE_OF_EXPERTS_SHARED_T if has_shared
                      else ModuleType.MIXTURE_OF_EXPERTS_T)
    write_tcapint(f, config['d_model'])
    write_tcapint(f, config['experts_per_token'])
    write_bool(f, config['is_moe_normalized'])
    write_tcapint(f, config['num_experts'])
    # (The router is tiny, and it decides everything else.)
    write_linear(f, tensors[f'{pfx}.gate.weight'], None, label=f'{pfx}.gate',
                 quantize=False)
    # (Some checkpoints merge all of the experts of a layer.)
    merged = f'{pfx}.experts.gate_up_proj' in tensors
    if merged:
        gate_up = tensors[f'{pfx}.experts.gate_up_proj']
        down = tensors[f'{pfx}.experts.down_proj']
        # (The original Qwen3-VL checkpoints have these transposed.)
        if gate_up.shape[1:] != (2 * down.shape[2], down.shape[1]):
            gate_up = gate_up.transpose(0, 2, 1)
            down = down.transpose(0, 2, 1)
    for i in range(config['num_experts']):
        e = f'{pfx}.experts.{i}'
        if merged:
            gate_w, up_w = np.split(gate_up[i], 2)
            write_swiglu(f, gate_w, up_w, down[i], label=e)
        else:
            write_swiglu(f, tensors[f'{e}.gate_proj.weight'],
                         tensors[f'{e}.up_proj.weight'],
                         tensors[f'{e}.down_proj.weight'], label=e)
    if has_shared:
        write_linear(f, tensors[f'{pfx}.shared_expert_gate.weight'], None,
                     label=f'{pfx}.shared_expert_gate', quantize=False)
        e = f'{pfx}.shared_expert'
        write_swiglu(f, tensors[f'{e}.gate_proj.weight'],
                     tensors[f'{e}.up_proj.weight'],
                     tensors[f'{e}.down_proj.weight'], label=e)

# (The names with "_text" are for checkpoints without the vision part.)
QWEN4_TYPES = ('qwen4', 'qwen4_text', 'qwen4_moe', 'qwen4_moe_text',
               'qwen4_exp', 'qwen4_exp_text')
QWEN_HYBRID_TYPES = ('qwen3_5', 'qwen3_5_text', 'qwen3_5_moe',
                     'qwen3_5_moe_text') + QWEN4_TYPES
QWEN_VL_TYPES = ('qwen3_vl', 'qwen3_vl_text', 'qwen3_vl_moe',
                 'qwen3_vl_moe_text')
QWEN_MODEL_TYPES = (('qwen2', 'qwen3', 'qwen3_moe') + QWEN_HYBRID_TYPES
                    + QWEN_VL_TYPES)

# Every tensor that write_qwen_model() writes to the Weed file
QWEN_TENSOR_PATTERN = re.compile(
    r'model\.embed_tokens\.weight'
    r'|model\.layers\.\d+\.('
    r'self_attn\.[qkvo]_proj\.(weight|bias)'
    r'|self_attn\.[qk]_norm\.weight'
    r'|mlp\.(experts\.\d+\.)?(gate|up|down)_proj\.weight'
    r'|mlp\.gate\.weight'
    r'|mlp\.experts\.(gate_up|down)_proj'
    r'|mlp\.shared_expert\.(gate|up|down)_proj\.weight'
    r'|mlp\.shared_expert_gate\.weight'
    r'|linear_attn\.(in_proj_(qkv|z|b|a)|out_proj|conv1d|norm)\.weight'
    r'|linear_attn\.(A_log|dt_bias)'
    r'|(input|post_attention)_layernorm\.weight)'
    r'|model\.norm\.weight'
    r'|lm_head\.weight')

# The same, for only the parts that Qwen4 adds
QWEN4_TENSOR_PATTERN = re.compile(
    r'model\.(layers\.\d+\.(attn|mlp)_hyper_connection|hyper_connection_mixer)'
    r'\.(hc_norm|input_mix_weight_(down|up)|block_inject_weight)\.weight'
    r'|model\.layers\.\d+\.('
    r'self_attn\.indexer\.(index_qk_proj|[qk]_layernorm)\.weight'
    r'|ple\.(key_proj|value_proj|norm_key|norm_query|norm_conv|conv1d)\.weight'
    r'|ple\.ple_embedding\.(layer_multipliers|ngram_heads_(vocab_sizes|offsets)'
    r'|ngram_embedding\.(shard_\d+\.)?weight))')

def check_qwen_model_type(model_type):
    """
    Weed covers the Qwen2 (and Qwen2.5), Qwen3 (also Qwen3-VL), Qwen3.5 (also
    3.6 and 3.8), and Qwen4 designs, all but the first also with a mixture of
    experts. Other Qwen families add parts that it lacks.
    """
    if ('qwen' in model_type) and (model_type not in QWEN_MODEL_TYPES):
        sys.exit(f"ERROR: model_type '{model_type}' is not supported. Weed "
                 "can only represent the text part of Qwen2, Qwen2.5, Qwen3, "
                 "Qwen3-VL, Qwen3.5, Qwen3.6, Qwen3.8 and Qwen4 models "
                 "(model_type 'qwen2', 'qwen3', 'qwen3_moe', 'qwen3_vl', "
                 "'qwen3_vl_moe', 'qwen3_5', 'qwen3_5_moe', 'qwen4', "
                 "'qwen4_moe' or 'qwen4_exp'). Nothing was written.")

def check_qwen_experts(raw_config):
    """
    Refuse a mixture of experts in only some of the layers (which no released
    Qwen3 model has).
    """
    if ((raw_config.get('decoder_sparse_step', 1) != 1)
            or raw_config.get('mlp_only_layers')):
        sys.exit("ERROR: a model with experts in only some of its layers is "
                 "not supported. Nothing was written.")

def check_qwen_hybrid(raw_config):
    """
    Refuse options of the Qwen3.5 and Qwen4 designs that Weed doesn't have.
    """
    for key, allowed in (('hidden_act', ('silu',)),
                         ('output_gate_type', ('silu', 'swish', 'sigmoid',
                                               None)),
                         ('attention_bias', (False,)),
                         ('attn_output_gate', (True,)),
                         ('indexer_kv_heads', (1,))):
        if raw_config.get(key, allowed[0]) not in allowed:
            sys.exit(f"ERROR: {key} '{raw_config[key]}' is not supported. "
                     "Nothing was written.")

class TextTensors(Mapping):
    """
    The language model in a checkpoint that can also have vision, or extra
    layers to predict several tokens at once (which only make generation
    faster).
    """
    def __init__(self, tensors):
        self.tensors = tensors
        self.names = {}
        skipped = 0
        for k in tensors:
            if k.startswith(('mtp.', 'model.visual.')):
                skipped += 1
                continue
            self.names[k.replace('model.language_model.', 'model.', 1)] = k
        if skipped:
            print(f"Only the language model is converted: skipping {skipped} "
                  "tensors for images and multi-token prediction.")

    def __getitem__(self, key):
        return self.tensors[self.names[key]]

    def is_bfloat16(self, key):
        return self.tensors.is_bfloat16(self.names[key])

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)

def check_qwen_rope(raw_config):
    """
    Weed's RoPE has no frequency scaling (like YaRN), so refuse a model that
    needs it.
    """
    # (Newer transformers versions call this "rope_parameters", and always
    # write it, with the type "default" when there is no scaling.)
    rope = raw_config.get('rope_scaling') or raw_config.get('rope_parameters')
    rope_type = (rope or {}).get('rope_type', (rope or {}).get('type'))
    if rope_type not in (None, 'default'):
        sys.exit(f"ERROR: RoPE scaling of type '{rope_type}' is not supported "
                 "by Weed. Nothing was written.")

def check_qwen_tensors(tensors, model_type, n_layer):
    """
    Refuse a checkpoint with tensors that write_qwen_model() would ignore,
    since the converted model would have the wrong outputs. The same goes for
    one with missing (or, for Qwen2, unexpected) query and key norms.
    """
    extra = sorted(k for k in tensors
                   if not QWEN_TENSOR_PATTERN.fullmatch(k)
                   and not (model_type in QWEN4_TYPES
                            and QWEN4_TENSOR_PATTERN.fullmatch(k))
                   # Rotary tables, which Weed recomputes on load
                   and not k.endswith('.rotary_emb.inv_freq'))
    if extra:
        shown = ', '.join(extra[:4]) + (', ...' if len(extra) > 4 else '')
        sys.exit(f"ERROR: this checkpoint has {len(extra)} tensor(s) that "
                 f"Weed's Qwen layers can't represent: {shown}. "
                 "Nothing was written.")
    norms = sum(1 for k in tensors if k.endswith(('.q_norm.weight',
                                                  '.k_norm.weight')))
    # (Linear attention has none.)
    linear = sum(1 for k in tensors if k.endswith('.linear_attn.A_log'))
    expected = 0 if model_type == 'qwen2' else 2 * (n_layer - linear)
    if norms != expected:
        sys.exit(f"ERROR: this checkpoint has {norms} query and key norms, "
                 f"but a '{model_type}' model of {n_layer} layers has "
                 f"{expected}. Nothing was written.")

def write_qwen_model(f, tensors, config):
    n_layer     = config['n_layer']
    d_model     = config['d_model']
    eps         = config.get('layer_norm_eps', 1e-6)
    mask_val   = config['mask_val']

    # embed + reshape + layers + norm + lm_head
    n_modules = 1 + 1 + n_layer + 1 + 1
    write_module_type(f, ModuleType.SEQUENTIAL_T)
    write_tcapint(f, n_modules)

    write_embedding(f, tensors['model.embed_tokens.weight'],
                    label='embed_tokens')
    write_reshape(f, [1, -1, d_model], label='unsqueeze_batch')

    for i in range(n_layer):
        write_qwen_transformer_layer(f, tensors, i, config, mask_val)

    # (Qwen3.5 stores this as the difference from 1.)
    shift = 1.0 if config.get('is_hybrid') else 0.0
    if config.get('hc_count'):
        write_hyper_connection(f, tensors, 'model.hyper_connection_mixer',
                               config, shift)
    else:
        write_rmsnorm(f, tensors['model.norm.weight'] + shift, eps,
                      label='model.norm')

    lm_w = tensors['lm_head.weight' if 'lm_head.weight' in tensors
                   else 'model.embed_tokens.weight']
    write_linear(f, lm_w, None, label='lm_head')


# ---------------------------------------------------------------------------
# Top-level sequential model writers per architecture
# ---------------------------------------------------------------------------
def strip_key_prefix(tensors, probe, prefixes):
    """
    Checkpoints saved from a model with a head (like GPT2LMHeadModel) prefix
    every base-model key (with "transformer."), while others (like the original
    "gpt2" repository) do not. Return the tensors with base-model keys bare.
    """
    if probe in tensors:
        return tensors
    for pfx in prefixes:
        if (pfx + probe) in tensors:
            return {(k[len(pfx):] if k.startswith(pfx) else k): v
                    for k, v in tensors.items()}
    raise KeyError(f"Can't find '{probe}' in the checkpoint (use --list_keys "
                   "to inspect the tensor names)")

def write_gpt2_model(f, tensors, config):
    tensors   = strip_key_prefix(tensors, 'wte.weight', ['transformer.'])
    n_layer   = config['n_layer']
    d_model   = config['d_model']
    mask_val   = config['mask_val']

    # token_emb + reshape + pos_emb + N layers + final_ln + lm_head
    n_modules = 3 + n_layer + 2
    write_module_type(f, ModuleType.SEQUENTIAL_T)
    write_tcapint(f, n_modules)

    # Token embedding: [seq_len] → [seq_len, emb_dim]
    write_embedding(f, tensors['wte.weight'], label='wte')

    # Reshape to 3D [1, seq_len, emb_dim] so LearnedPositionalEncoding
    # receives (B, T, d_model) as it expects via sh[1] = T
    write_reshape(f, [1, -1, d_model], label='unsqueeze_batch')

    # Learned positional encoding
    write_learned_positional_encoding(f, tensors['wpe.weight'], label='wpe')

    # Transformer layers
    cfg = dict(config, arch='gpt2')
    for i in range(n_layer):
        write_transformer_encoder_layer(f, tensors, i, cfg, mask_val)

    # Final layer norm
    write_layernorm(f, tensors['ln_f.weight'], tensors['ln_f.bias'],
                    config.get('layer_norm_epsilon', 1e-5), label='ln_f')

    # LM head (weight-tied to token embedding in standard GPT-2)
    lm_w = tensors.get('lm_head.weight', tensors['wte.weight'])
    write_linear(f, lm_w, None, label='lm_head')

def write_bert_model(f, tensors, config):
    # Weed can't represent BERT yet. BERT needs post-LayerNorm encoder blocks
    # (TransformerEncoderLayer is pre-LayerNorm), bidirectional attention
    # (MultiHeadAttention always applies a causal mask), token-type embeddings
    # summed with the word embeddings, and a LayerNorm over the embeddings.
    # Writing a file anyway would only produce a model with the wrong outputs.
    raise NotImplementedError(
        "BERT conversion is not supported: Weed's TransformerEncoderLayer is "
        "a causal, pre-LayerNorm block, and BERT is bidirectional and "
        "post-LayerNorm (with token-type embeddings and an embedding "
        "LayerNorm).")

# ---------------------------------------------------------------------------
# Config normalisation — map HF config.json fields to unified keys
# ---------------------------------------------------------------------------
def normalise_hybrid_config(raw):
    """
    The settings that only Qwen3.5 and later (and, in part, Qwen3-VL) have
    """
    # The whole context (262144 tokens or more) would take a lot of memory. This
    # is the size of the KV cache, unless set_max_kv_seq_len() changes it.
    length = {'max_position_embeddings': min(
        raw.get('max_position_embeddings', 32768), MAX_SEQ_LEN)}
    model_type = raw.get('model_type')
    if model_type in QWEN_VL_TYPES:
        return {**length, 'is_moe_normalized': True}
    if model_type not in QWEN_HYBRID_TYPES:
        return {}
    extra = {}
    if model_type in QWEN4_TYPES:
        eos = raw.get('eos_token_id')
        # (These are the defaults of the reference implementation.)
        extra = {
            'eos_token_id': eos[0] if isinstance(eos, list) else eos,
            **{k: raw.get(k, v) for k, v in (
                ('hc_count', 4), ('ngram_size', 3), ('heads_per_ngram', 8),
                ('indexer_n_heads', 4), ('indexer_head_dim', 256),
                ('indexer_budget', 2048), ('indexer_compress_ratio', 4))},
        }
    rope = raw.get('rope_parameters') or {}
    fraction = rope.get('partial_rotary_factor',
                        raw.get('partial_rotary_factor', 0.25))
    return {
        'is_hybrid': True,
        'is_moe_normalized': raw.get('norm_topk_prob', True),
        'output_gate_type': raw.get('output_gate_type'),
        **length,
        **extra,
        'rotary_dim': int(raw['head_dim'] * fraction),
        **{k: raw[k] for k in ('linear_num_key_heads',
                               'linear_num_value_heads',
                               'linear_key_head_dim', 'linear_value_head_dim',
                               'linear_conv_kernel_dim')},
    }

def normalise_config(raw, arch, mask_val):
    if arch == 'gpt2':
        return {
            'arch':                 'gpt2',
            'mask_val':             mask_val,
            'n_layer':              raw['n_layer'],
            'd_model':              raw['n_embd'],
            'd_ff':                 raw.get('n_inner') or 4 * raw['n_embd'],
            'num_heads':            raw['n_head'],
            'layer_norm_epsilon':   raw.get('layer_norm_epsilon', 1e-5),
            'activation_function':  raw.get('activation_function', 'gelu_new'),
        }
    elif arch == 'bert':
        return {
            'arch':                 'bert',
            'mask_val':             mask_val,
            'n_layer':              raw['num_hidden_layers'],
            'd_model':              raw['hidden_size'],
            'd_ff':                 raw['intermediate_size'],
            'num_heads':            raw['num_attention_heads'],
            'layer_norm_eps':       raw.get('layer_norm_eps', 1e-12),
        }
    elif arch == 'qwen':
        return {
            'arch':                    'qwen',
            'n_layer':                 raw['num_hidden_layers'],
            'd_model':                 raw['hidden_size'],
            # (Not in the configuration of every mixture of experts)
            'd_ff':                    raw.get('intermediate_size'),
            'mask_val':                mask_val,
            'num_heads':               raw['num_attention_heads'],
            'num_kv_heads':            raw.get('num_key_value_heads',
                                               raw['num_attention_heads']),
            'head_dim':                raw.get('head_dim',
                                               raw['hidden_size'] // raw['num_attention_heads']),
            'layer_norm_eps':          raw.get('rms_norm_eps', 1e-6),
            # (0 for a dense model. The key depends on the transformers version.)
            'num_experts':             raw.get('num_experts',
                                               raw.get('num_local_experts', 0)),
            'experts_per_token':       raw.get('num_experts_per_tok', 0),
            'is_moe_normalized':       raw.get('norm_topk_prob', False),
            # (Newer transformers versions nest this under "rope_parameters".)
            'rope_theta':              raw.get('rope_theta',
                                               (raw.get('rope_parameters') or {})
                                               .get('rope_theta', 10000.0)),
            'max_position_embeddings': raw.get('max_position_embeddings', 2048),
            # (These come last, since they override some of the above.)
            **normalise_hybrid_config(raw),
        }
    else:
        raise ValueError(f"Unsupported arch: {arch}")

# Safetensors loader — returns a mapping of key → np.ndarray (float32)
# ---------------------------------------------------------------------------
class LazyTensors(Mapping):
    """
    Reads each tensor from disk when it is used, so that the whole checkpoint
    never has to fit in memory. All but integers become float32.
    """
    def __init__(self):
        self.files = {}  # key -> open safetensors file

    def __getitem__(self, key):
        t = self.files[key].get_tensor(key)
        if 'bfloat16' in str(t.dtype):
            t = t.astype(ml_dtypes.bfloat16, copy=False)
        if np.issubdtype(t.dtype, np.integer):
            return t
        return t.astype(np.float32)

    def is_bfloat16(self, key):
        return self.files[key].get_slice(key).get_dtype() == 'BF16'

    def __iter__(self):
        return iter(self.files)

    def __len__(self):
        return len(self.files)

def load_safetensors(model_dir: Path):
    # If a sharding index exists, use it to find the actual shard files.
    index_path = model_dir / 'model.safetensors.index.json'
    if index_path.exists():
        with open(index_path) as f:
            index = json.load(f)
        # weight_map: { tensor_name: shard_filename }
        shard_files = sorted(set(index['weight_map'].values()))
        st_files = [model_dir / s for s in shard_files]
        print(f"Sharded model: {len(st_files)} shard(s) via index.")
    else:
        # Single-file or unindexed multi-file: load every .safetensors file
        # that is NOT an index file (some tools emit foo.safetensors.index.json
        # with a .safetensors extension by mistake).
        st_files = sorted(
            p for p in model_dir.glob('*.safetensors')
            if 'index' not in p.name.lower()
        )
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    tensors = LazyTensors()
    for st_path in st_files:
        print(f"  Opening {st_path.name} ...")
        try:
            st = safe_open(str(st_path), framework='numpy')
            for key in st.keys():
                dtype = st.get_slice(key).get_dtype()
                if (dtype == 'BF16') and not HAS_ML_DTYPES:
                    raise RuntimeError(f"{key} is bfloat16")
                tensors.files[key] = st
        except Exception as e:
            # (A model with missing weights would be useless.)
            hint = ("" if HAS_ML_DTYPES else
                    " (Models in bfloat16 need: pip install ml_dtypes)")
            sys.exit(f"ERROR: can't read {st_path.name}: {e}.{hint} "
                     "Nothing was written.")

    if not tensors:
        raise RuntimeError("No tensors loaded — check model directory contents.")

    print(f"Found {len(tensors)} tensors in {len(st_files)} safetensors file(s).")
    return tensors

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Convert HuggingFace safetensors model to Weed binary format.')
    parser.add_argument('--list_keys', required=False, action='store_true',
                        help='List tensor shapes and types')
    parser.add_argument('--model_dir', required=True,
                        help='Directory containing model.safetensors and config.json')
    parser.add_argument('--output', default='model.weed',
                        help='Output filename (default: model.weed)')
    parser.add_argument('--arch', default='auto',
                        choices=['auto', 'gpt2', 'bert', 'qwen'],
                        help='Model architecture (default: auto-detect from config.json)')
    parser.add_argument('--mask_val', type=float, default=-1e9,
                    help='Causal attention mask value (default: -1e9 for HF models)')
    parser.add_argument('--kv_quant_bits', type=int, default=0,
                        help='KV cache quantization bits (default: 0, which '
                             'stores keys and values exactly; e.g. 4 saves '
                             'memory, but it is lossy, and outputs will no '
                             'longer match the reference implementation)')
    parser.add_argument('--max_seq_len', type=int, default=40960,
                        help='Longest sequence, for Qwen3.5 and later, '
                             'and for Qwen3-VL (default: 40960)')
    parser.add_argument('--weight_quant_bits', type=int, default=0,
                        choices=[0, 4, 8],
                        help='Weight quantization bits (default: 0, for '
                             'float32). 8 is nearly lossless, at about a '
                             'quarter of the size. 4 is clearly lossy. '
                             'Quantized models are only for inference '
                             '(weed_to_weed.py converts them back)')
    parser.add_argument('--quant_rotation', default='unitary',
                        choices=list(ROTATIONS),
                        help='How weights are randomized before quantization: '
                             'by seeded, random phases and local unitaries '
                             '(default), by random signs and a Hadamard '
                             'transform, or by Haar-random local unitaries '
                             '(less reliable). All of them are stored as '
                             'nothing but a seed')
    parser.add_argument('--quant_seed', type=int, default=0,
                        help='Seed for randomizing the weights (default: 0)')
    parser.add_argument('--debug', action='store_true',
                        help='Print file offsets and shapes for every parameter written')
    args = parser.parse_args()

    global DEBUG, KV_QUANT_BITS, MAX_SEQ_LEN
    global WEIGHT_QUANT_BITS, WEIGHT_ROTATION, WEIGHT_SEED
    if args.debug:
        DEBUG = True
    if (args.kv_quant_bits < 0) or (args.kv_quant_bits > 16):
        parser.error("--kv_quant_bits must be between 0 and 16")
    KV_QUANT_BITS = args.kv_quant_bits
    MAX_SEQ_LEN = args.max_seq_len
    if not 0 <= args.quant_seed < (1 << 63):
        parser.error("--quant_seed must be between 0 and 2^63 - 1")
    WEIGHT_QUANT_BITS = args.weight_quant_bits
    WEIGHT_ROTATION = ROTATIONS[args.quant_rotation]
    WEIGHT_SEED = args.quant_seed

    model_dir = Path(args.model_dir)

    if args.list_keys:
        tensors = load_safetensors(model_dir)
        for k, v in sorted(tensors.items()):
            print(f"  {k:60s} {str(v.shape):30s} {v.dtype}")
        return

    # Load config.json
    config_path = model_dir / 'config.json'
    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    with open(config_path) as cf:
        raw_config = json.load(cf)

    # Auto-detect architecture
    arch = args.arch
    model_type = (raw_config.get('model_type') or '').lower()
    if arch == 'auto':
        if 'gpt2' in model_type:
            arch = 'gpt2'
        elif 'bert' in model_type:
            arch = 'bert'
        elif 'qwen' in model_type:
            arch = 'qwen'
        else:
            print(f"Could not auto-detect architecture from model_type='{model_type}'.")
            print("Known types: gpt2, bert, qwen")
            print("Use --list_keys to inspect tensor names and --arch to specify manually.")
            sys.exit(1)

    print(f"Architecture: {arch}")
    if arch == 'bert':
        write_bert_model(None, None, None)  # raises: not supported
    if arch == 'qwen':
        check_qwen_model_type(model_type)
        # (Models that also have vision nest these settings.)
        raw_config = raw_config.get('text_config', raw_config)
        if model_type in QWEN_HYBRID_TYPES:
            check_qwen_hybrid(raw_config)
        check_qwen_rope(raw_config)
        if model_type in ('qwen3_moe', 'qwen3_vl_moe'):
            check_qwen_experts(raw_config)
    config = normalise_config(raw_config, arch, args.mask_val)
    if (arch == 'gpt2') and (config['activation_function'] != 'gelu_new'):
        print(f"WARNING: activation_function is "
              f"'{config['activation_function']}', but Weed's GeLU module is "
              "the tanh approximation ('gelu_new'): outputs will differ.")
    print(f"Config: {json.dumps(config, indent=2)}")

    tensors = load_safetensors(model_dir)
    if arch == 'qwen':
        if model_type in QWEN_HYBRID_TYPES + QWEN_VL_TYPES:
            tensors = TextTensors(tensors)
        check_qwen_tensors(tensors, model_type, config['n_layer'])

    output_path = Path(args.output)
    # (An interrupted conversion never leaves a partial file under this name.)
    part_path = Path(args.output + '.part')
    with open(part_path, 'wb') as f:
        if arch == 'gpt2':
            write_gpt2_model(f, tensors, config)
        elif arch == 'bert':
            write_bert_model(f, tensors, config)
        elif arch == 'qwen':
            write_qwen_model(f, tensors, config)

    os.replace(part_path, output_path)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Written: {output_path}  ({size_mb:.1f} MB)")

if __name__ == '__main__':
    main()
