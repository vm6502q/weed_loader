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

Supported architectures: gpt2, qwen (Qwen2, Qwen2.5 and Qwen3 dense text models)
"""

import argparse
import json
import os
import re
import struct
import sys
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
def write_linear(f, weight: np.ndarray, bias=None, label=''):
    """weight from HF: (out_features, in_features) — Weed expects (in_features, out_features)."""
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

def write_multihead_attention(f, W_q, b_q, W_k, b_k, W_v, b_v, W_o, b_o,
                               d_model, num_heads, num_kv_heads, head_dim=None,
                               rope_params=None, mask_val=-1e9, label='attn',
                               q_norm=None, k_norm=None):
    """
    W_* are in HF Linear convention: (out_features, in_features).

    q_norm and k_norm are the optional (head_dim,) RMSNorm weights of Qwen3.
    Every head shares them, so they need no re-ordering.
    """
    if head_dim is None:
        head_dim = d_model // num_heads

    # Re-order head features from the HF layout to the Weed layout.
    q_perm, kv_perm = head_permutations(num_heads, num_kv_heads, head_dim)
    W_q = W_q[q_perm, :]
    W_k = W_k[kv_perm, :]
    W_v = W_v[kv_perm, :]
    W_o = W_o[:, q_perm]
    if b_q is not None:
        b_q = b_q[q_perm]
    if b_k is not None:
        b_k = b_k[kv_perm]
    if b_v is not None:
        b_v = b_v[kv_perm]

    has_qk_norm = q_norm is not None
    write_module_type(f, ModuleType.MULTIHEAD_ATTENTION_QK_NORM_T if has_qk_norm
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
    if has_qk_norm:
        write_rmsnorm(f, q_norm, label=f'{label}.q_norm')
        write_rmsnorm(f, k_norm, label=f'{label}.k_norm')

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
    Qwen2 or Qwen3 decoder layer. Key differences from GPT-2/BERT:
    - Separate q_proj, k_proj, v_proj (GQA: k/v heads may be fewer)
    - SwiGLU FFN: gate_proj + up_proj → silu(gate) * up → down_proj
    - RMSNorm instead of LayerNorm (no beta/bias — we write zeros)
    - Rotary embeddings are baked into weights; no explicit pos encoding module
    - Qwen3 has an RMSNorm on the queries and keys of each head, and no biases
    """
    d_model      = config['d_model']
    d_ff         = config['d_ff']
    num_heads    = config['num_heads']
    num_kv_heads = config['num_kv_heads']
    eps          = config.get('layer_norm_eps', 1e-6)
    rope_base    = config.get('rope_theta', 10000.0)
    max_seq_len  = config.get('max_position_embeddings', 2048)
    mask_val     = config.get('mask_val', -1e9)
    head_dim     = config.get('head_dim', 128)
    pfx          = f'model.layers.{layer_idx}'

    W_q = tensors[f'{pfx}.self_attn.q_proj.weight']
    b_q = tensors.get(f'{pfx}.self_attn.q_proj.bias')
    W_k = tensors[f'{pfx}.self_attn.k_proj.weight']
    b_k = tensors.get(f'{pfx}.self_attn.k_proj.bias')
    W_v = tensors[f'{pfx}.self_attn.v_proj.weight']
    b_v = tensors.get(f'{pfx}.self_attn.v_proj.bias')
    W_o = tensors[f'{pfx}.self_attn.o_proj.weight']
    b_o = tensors.get(f'{pfx}.self_attn.o_proj.bias')

    gate_w = tensors[f'{pfx}.mlp.gate_proj.weight']
    up_w   = tensors[f'{pfx}.mlp.up_proj.weight']
    down_w = tensors[f'{pfx}.mlp.down_proj.weight']

    ln1_g = tensors[f'{pfx}.input_layernorm.weight']
    ln2_g = tensors[f'{pfx}.post_attention_layernorm.weight']

    write_module_type(f, ModuleType.QWEN_DECODER_LAYER_T)
    write_tcapint(f, d_model)
    write_tcapint(f, num_heads)
    write_tcapint(f, num_kv_heads)
    write_multihead_attention(f, W_q, b_q, W_k, b_k, W_v, b_v, W_o, b_o,
                           d_model, num_heads,
                           head_dim=head_dim,
                           num_kv_heads=num_kv_heads,
                           rope_params={
                               'head_dim': head_dim,
                               'max_seq_len': max_seq_len,
                               'base': rope_base,
                           },
                           mask_val=mask_val,
                           q_norm=tensors.get(f'{pfx}.self_attn.q_norm.weight'),
                           k_norm=tensors.get(f'{pfx}.self_attn.k_norm.weight'))
    write_swiglu(f, gate_w, up_w, down_w, label=f'{pfx}.mlp')
    write_rmsnorm(f, ln1_g, eps, label=f'{pfx}.input_layernorm')
    write_rmsnorm(f, ln2_g, eps, label=f'{pfx}.post_attention_layernorm')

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
               base: float = 10000.0, label=''):
    if DEBUG:
        print(f" ROPE @{f.tell():>10d}  head_dim={head_dim}  "
              f"max_seq_len={max_seq_len}  base={base}  {label}")
    write_module_type(f, ModuleType.ROPE_T)
    write_tcapint(f, head_dim)
    write_tcapint(f, max_seq_len)
    write_real(f, base)
    # cos/sin tables are recomputed on load — nothing else to write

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

QWEN_MODEL_TYPES = ('qwen2', 'qwen3')

# Every tensor that write_qwen_model() writes to the Weed file
QWEN_TENSOR_PATTERN = re.compile(
    r'model\.embed_tokens\.weight'
    r'|model\.layers\.\d+\.('
    r'self_attn\.[qkvo]_proj\.(weight|bias)'
    r'|self_attn\.[qk]_norm\.weight'
    r'|mlp\.(gate|up|down)_proj\.weight'
    r'|(input|post_attention)_layernorm\.weight)'
    r'|model\.norm\.weight'
    r'|lm_head\.weight')

def check_qwen_model_type(model_type):
    """
    Weed's Qwen decoder layer covers the Qwen2 (and Qwen2.5) and dense Qwen3
    designs. Other Qwen families add parts that it lacks, like experts, vision,
    or the linear attention of Qwen3.5.
    """
    if ('qwen' in model_type) and (model_type not in QWEN_MODEL_TYPES):
        sys.exit(f"ERROR: model_type '{model_type}' is not supported. Weed "
                 "can only represent Qwen2, Qwen2.5 and dense Qwen3 text "
                 "models (model_type 'qwen2' or 'qwen3'). Nothing was "
                 "written.")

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
                   # Rotary tables, which Weed recomputes on load
                   and not k.endswith('.rotary_emb.inv_freq'))
    if extra:
        shown = ', '.join(extra[:4]) + (', ...' if len(extra) > 4 else '')
        sys.exit(f"ERROR: this checkpoint has {len(extra)} tensor(s) that "
                 f"Weed's Qwen layers can't represent: {shown}. "
                 "Nothing was written.")
    norms = sum(1 for k in tensors if k.endswith(('.q_norm.weight',
                                                  '.k_norm.weight')))
    expected = 2 * n_layer if model_type == 'qwen3' else 0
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

    write_rmsnorm(f, tensors['model.norm.weight'], eps, label='model.norm')

    lm_w = tensors.get('lm_head.weight',
                        tensors['model.embed_tokens.weight'])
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
            'd_ff':                    raw['intermediate_size'],
            'mask_val':                mask_val,
            'num_heads':               raw['num_attention_heads'],
            'num_kv_heads':            raw.get('num_key_value_heads',
                                               raw['num_attention_heads']),
            'head_dim':                raw.get('head_dim',
                                               raw['hidden_size'] // raw['num_attention_heads']),
            'layer_norm_eps':          raw.get('rms_norm_eps', 1e-6),
            # (Newer transformers versions nest this under "rope_parameters".)
            'rope_theta':              raw.get('rope_theta',
                                               (raw.get('rope_parameters') or {})
                                               .get('rope_theta', 10000.0)),
            'max_position_embeddings': raw.get('max_position_embeddings', 2048),
        }
    else:
        raise ValueError(f"Unsupported arch: {arch}")

# ---------------------------------------------------------------------------
# Safetensors loader — returns dict of key → np.ndarray (float32)
# ---------------------------------------------------------------------------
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

    tensors = {}
    for st_path in st_files:
        print(f"  Loading {st_path.name} ...")
        try:
            with safe_open(str(st_path), framework='numpy') as f:
                for key in f.keys():
                    t = f.get_tensor(key)
                    if 'bfloat16' in str(t.dtype):
                        if not HAS_ML_DTYPES:
                            raise RuntimeError(f"{key} is bfloat16")
                        tensors[key] = t.astype(ml_dtypes.bfloat16, copy=False).astype(np.float32)
                    else:
                        tensors[key] = t.astype(np.float32)
        except Exception as e:
            # (A model with missing weights would be useless.)
            hint = ("" if HAS_ML_DTYPES else
                    " (Models in bfloat16 need: pip install ml_dtypes)")
            sys.exit(f"ERROR: can't read {st_path.name}: {e}.{hint} "
                     "Nothing was written.")

    if not tensors:
        raise RuntimeError("No tensors loaded — check model directory contents.")

    print(f"Loaded {len(tensors)} tensors from {len(st_files)} safetensors file(s).")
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
    parser.add_argument('--debug', action='store_true',
                        help='Print file offsets and shapes for every parameter written')
    args = parser.parse_args()

    global DEBUG, KV_QUANT_BITS
    if args.debug:
        DEBUG = True
    if (args.kv_quant_bits < 0) or (args.kv_quant_bits > 16):
        parser.error("--kv_quant_bits must be between 0 and 16")
    KV_QUANT_BITS = args.kv_quant_bits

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
        check_qwen_rope(raw_config)
    config = normalise_config(raw_config, arch, args.mask_val)
    if (arch == 'gpt2') and (config['activation_function'] != 'gelu_new'):
        print(f"WARNING: activation_function is "
              f"'{config['activation_function']}', but Weed's GeLU module is "
              "the tanh approximation ('gelu_new'): outputs will differ.")
    print(f"Config: {json.dumps(config, indent=2)}")

    tensors = load_safetensors(model_dir)
    if arch == 'qwen':
        check_qwen_tensors(tensors, model_type, config['n_layer'])

    output_path = Path(args.output)
    with open(output_path, 'wb') as f:
        if arch == 'gpt2':
            write_gpt2_model(f, tensors, config)
        elif arch == 'bert':
            write_bert_model(f, tensors, config)
        elif arch == 'qwen':
            write_qwen_model(f, tensors, config)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Written: {output_path}  ({size_mb:.1f} MB)")

if __name__ == '__main__':
    main()
