#!/usr/bin/env python3
"""
check_hf_parity.py — Check Weed inference against the HuggingFace reference.

(C) Daniel Strano and the Qrack contributors 2026.

This file was produced almost in its entirety, verbatim, by (Anthropic) Claude.

Use of this source code is governed by an MIT-style license that can be
found in the LICENSE file or at https://opensource.org/licenses/MIT.

For each model, this converts the checkpoint with hf_to_weed.py, runs the same
token IDs through Weed and through the HuggingFace (PyTorch) implementation,
and compares the logits at every position, three ways:
  1. the whole sequence in one pass,
  2. a prompt, then one token at a time through the KV cache (as in text
     generation), and
  3. several tokens at a time, continuing from a non-empty KV cache.

Usage:
    # Small randomly-initialized GPT-2, Qwen2, Qwen3 and Qwen3.5 (also MoE) models (nothing to download)
    python3 check_hf_parity.py

    # A real checkpoint directory (config.json + model.safetensors)
    python3 check_hf_parity.py --model_dir ./gpt2

Needs: pip install torch transformers safetensors numpy
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

try:
    import numpy as np
    import torch
    import transformers
    from safetensors.numpy import save_file
except ImportError:
    print("Missing dependencies. Install with:")
    print("    pip install torch transformers safetensors numpy")
    sys.exit(1)

try:
    from weed_loader.weed_module import WeedModule
    from weed_loader.weed_tensor import WeedTensor
    from weed_loader.dtype import DType
except ImportError:
    print("weed_loader not found. Ensure it is installed or on PYTHONPATH.")
    sys.exit(1)

HF_TO_WEED = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          'hf_to_weed.py')


# ---------------------------------------------------------------------------
# Reference models
# ---------------------------------------------------------------------------
def randomize(model, scale):
    """
    The default initialization (std 0.02, unit norms, zero biases) is too tame
    to expose a wrong attention layout, so spread the weights out.
    """
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1 and ('ln_' in name or 'norm' in name) \
                    and name.endswith('weight'):
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
            elif 'bias' in name:
                p.copy_(0.2 * torch.randn_like(p))
            else:
                p.mul_(scale)


def make_random_qwen3(out_dir, seed):
    torch.manual_seed(seed)
    # (Like real Qwen3 models, head_dim isn't hidden_size over heads.)
    config = transformers.Qwen3Config(
        vocab_size=97, hidden_size=48, intermediate_size=80,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=64, rms_norm_eps=1e-6,
        attention_dropout=0.0, tie_word_embeddings=False)
    model = transformers.Qwen3ForCausalLM(config).eval()
    randomize(model, 6.0)
    save_checkpoint(model, config, out_dir)
    return model


def make_random_qwen3_moe(out_dir, seed):
    torch.manual_seed(seed)
    config = transformers.Qwen3MoeConfig(
        vocab_size=97, hidden_size=48, intermediate_size=80,
        moe_intermediate_size=24, num_experts=8, num_experts_per_tok=3,
        norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[],
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=64, rms_norm_eps=1e-6,
        attention_dropout=0.0, tie_word_embeddings=False)
    model = transformers.Qwen3MoeForCausalLM(config).eval()
    randomize(model, 6.0)
    # (Newer transformers versions merge the experts in memory, but files keep
    # the original tensor names, which save_pretrained() restores.)
    model.save_pretrained(out_dir)
    return model


def make_random_qwen3_vl(out_dir, seed, experts=False):
    # (Only the text part)
    torch.manual_seed(seed)
    settings = dict(
        vocab_size=97, hidden_size=48, intermediate_size=80,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=64, rms_norm_eps=1e-6,
        attention_dropout=0.0, tie_word_embeddings=False,
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0,
                         'mrope_section': [4, 2, 2]})
    vision = dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2,
                  out_hidden_size=48, deepstack_visual_indexes=[0])
    if experts:
        settings.update(moe_intermediate_size=20, num_experts=8,
                        num_experts_per_tok=3, decoder_sparse_step=1)
        model = transformers.Qwen3VLMoeForConditionalGeneration(
            transformers.Qwen3VLMoeConfig(text_config=settings,
                                       vision_config=vision)).eval()
    else:
        model = transformers.Qwen3VLForConditionalGeneration(
            transformers.Qwen3VLConfig(text_config=settings,
                                       vision_config=vision)).eval()
    randomize(model, 6.0)
    model.save_pretrained(out_dir)
    return model


def make_random_qwen3_vl_moe(out_dir, seed):
    return make_random_qwen3_vl(out_dir, seed, experts=True)


def make_random_qwen4_moe(out_dir, seed):
    torch.manual_seed(seed)
    config = transformers.Qwen4MoeTextConfig(
        vocab_size=97, hidden_size=48, num_hidden_layers=5,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=6,
        linear_key_head_dim=8, linear_value_head_dim=12,
        moe_intermediate_size=24, shared_expert_intermediate_size=20,
        num_experts=8, num_experts_per_tok=3, output_gate_type='sigmoid',
        hc_count=3, hc_lowrank=20, ple_layer_ids=[2], ple_embed_dim=32,
        heads_per_ngram=2, ngram_vocab_size_base=500, split_ngram_parts=12,
        make_ngram_vocab_size_divisible_by=24, eos_token_id=5,
        # A budget this small hides some of the earlier tokens from most tokens.
        # (With fewer heads, several groups can have a score of exactly 0, and
        # it isn't defined which of those are chosen.)
        indexer_n_heads=8, indexer_head_dim=12, indexer_budget=4,
        indexer_compress_ratio=2,
        max_position_embeddings=64, rms_norm_eps=1e-6, attention_dropout=0.0,
        tie_word_embeddings=False,
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0,
                         'partial_rotary_factor': 0.5,
                         'mrope_section': [2, 1, 1]})
    model = transformers.Qwen4MoeForCausalLM(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith('A_log'):
                p.copy_(torch.rand_like(p) * 2 - 2)
            elif p.dim() == 1:
                p.add_(0.3 * torch.randn_like(p))
            elif 'conv1d' in name:
                p.copy_(0.3 * torch.randn_like(p))
            else:
                p.mul_(6.0)
    model.save_pretrained(out_dir)
    return model


def make_random_qwen3_5(out_dir, seed, experts=False):
    torch.manual_seed(seed)
    settings = dict(
        vocab_size=97, hidden_size=48, intermediate_size=80,
        num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, linear_num_key_heads=2, linear_num_value_heads=6,
        linear_key_head_dim=8, linear_value_head_dim=12,
        max_position_embeddings=64, rms_norm_eps=1e-6, attention_dropout=0.0,
        tie_word_embeddings=False,
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0,
                         'partial_rotary_factor': 0.5,
                         'mrope_section': [2, 1, 1]})
    if experts:
        config = transformers.Qwen3_5MoeTextConfig(
            moe_intermediate_size=24, shared_expert_intermediate_size=20,
            num_experts=8, num_experts_per_tok=3, **settings)
        model = transformers.Qwen3_5MoeForCausalLM(config).eval()
    else:
        config = transformers.Qwen3_5TextConfig(**settings)
        model = transformers.Qwen3_5ForCausalLM(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith('A_log'):
                p.copy_(torch.rand_like(p) * 2 - 2)
            elif p.dim() == 1:
                p.add_(0.3 * torch.randn_like(p))
            elif 'conv1d' not in name:
                p.mul_(6.0)
    model.save_pretrained(out_dir)
    return model


def make_random_qwen3_5_moe(out_dir, seed):
    return make_random_qwen3_5(out_dir, seed, experts=True)


def save_checkpoint(model, config, out_dir, strip_prefix=None, skip=()):
    sd = {}
    for k, v in model.state_dict().items():
        if any(k.endswith(s) for s in skip):
            continue
        if strip_prefix and k.startswith(strip_prefix):
            k = k[len(strip_prefix):]
        sd[k] = v.detach().numpy().astype(np.float32)
    save_file(sd, os.path.join(out_dir, 'model.safetensors'))
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump(config.to_dict(), f)


def make_random_gpt2(out_dir, seed):
    torch.manual_seed(seed)
    config = transformers.GPT2Config(
        vocab_size=97, n_positions=40, n_embd=48, n_layer=3, n_head=4,
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = transformers.GPT2LMHeadModel(config).eval()
    randomize(model, 6.0)
    # Same key layout as the "gpt2" repository: no "transformer." prefix, and
    # no separate (tied) lm_head or attention mask buffers.
    save_checkpoint(model, config, out_dir, strip_prefix='transformer.',
                    skip=('.attn.bias', '.masked_bias', 'lm_head.weight'))
    return model


def make_random_qwen(out_dir, seed):
    torch.manual_seed(seed)
    config = transformers.Qwen2Config(
        vocab_size=97, hidden_size=48, intermediate_size=80,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64, rms_norm_eps=1e-6, attention_dropout=0.0,
        tie_word_embeddings=False)
    model = transformers.Qwen2ForCausalLM(config).eval()
    randomize(model, 6.0)
    save_checkpoint(model, config, out_dir)
    return model


# ---------------------------------------------------------------------------
# Weed
# ---------------------------------------------------------------------------
def weed_forward(model, ids):
    """Returns logits as a (len(ids), vocab_size) array."""
    t = WeedTensor(data=list(ids), shape=[len(ids)], stride=[1],
                   dtype=DType.INT, offset=0)
    r = model.forward(t)
    shape = list(r.shape)
    size = int(np.prod(shape))
    # Weed tensors are column-major
    out = np.array(r.data[:size]).reshape(shape, order='F')
    return out.reshape(-1, shape[-1])


def weed_chunked(model, ids, chunks):
    model.reset_kv_cache()
    rows = []
    start = 0
    for n in chunks:
        out = weed_forward(model, ids[start:start + n])
        if out.shape[0] != n:
            raise RuntimeError(f"Weed returned {out.shape[0]} positions for "
                               f"{n} tokens")
        rows.append(out)
        start += n
    model.reset_kv_cache()
    return np.concatenate(rows, 0)


def hf_logits(hf_model, ids):
    with torch.no_grad():
        return hf_model(torch.tensor([ids])).logits[0].float().numpy()


def check(name, ref, model_dir, ids, tol):
    scale = float(np.abs(ref).mean())

    weed_file = os.path.join(model_dir, 'parity_check.weed')
    subprocess.run([sys.executable, HF_TO_WEED, '--model_dir', model_dir,
                    '--output', weed_file],
                   check=True, stdout=subprocess.DEVNULL)
    model = WeedModule(weed_file)

    T = len(ids)
    k = max(1, T // 3)
    runs = [
        ('whole sequence', [T]),
        ('prompt, then token by token', [k] + [1] * (T - k)),
        ('several tokens at a time', [k, T - 2 * k, k]),
    ]

    ok = True
    print(f"{name}: {T} tokens, mean |logit| = {scale:.3g}")
    for label, chunks in runs:
        out = weed_chunked(model, ids, chunks)
        err = float(np.abs(out - ref).max())
        agree = float(np.mean(out.argmax(-1) == ref.argmax(-1)))
        passed = (err <= tol * max(scale, 1.0)) and (agree == 1.0)
        ok = ok and passed
        print(f"  {'PASS' if passed else 'FAIL'}  {label:30s} "
              f"max |Weed - HF| = {err:.3g}, "
              f"next-token agreement = {100 * agree:.0f}%")

    del model
    os.remove(weed_file)
    return ok


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Check Weed inference against the HuggingFace reference.')
    parser.add_argument('--model_dir', default=None,
                        help='HuggingFace checkpoint directory (default: use '
                             'small randomly-initialized GPT-2 and Qwen models)')
    parser.add_argument('--num_tokens', type=int, default=12,
                        help='Length of the random token sequence')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--tol', type=float, default=2e-3,
                        help='Allowed max logit error, relative to the mean '
                             'logit magnitude')
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    ok = True

    if args.model_dir is not None:
        hf_model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model_dir).eval()
        vocab = hf_model.config.get_text_config().vocab_size
        ids = rng.integers(0, vocab, size=args.num_tokens).tolist()
        ref = hf_logits(hf_model, ids)
        del hf_model  # Don't hold two copies of a large model.
        ok = check(args.model_dir, ref, args.model_dir, ids, args.tol)
    else:
        for name, make in (('GPT-2 (random weights)', make_random_gpt2),
                           ('Qwen2 (random weights)', make_random_qwen),
                           ('Qwen3 (random weights)', make_random_qwen3),
                           ('Qwen3 MoE (random weights)',
                            make_random_qwen3_moe),
                           ('Qwen3.5 (random weights)', make_random_qwen3_5),
                           ('Qwen3.5 MoE (random weights)',
                            make_random_qwen3_5_moe),
                           ('Qwen3-VL text (random weights)',
                            make_random_qwen3_vl),
                           ('Qwen3-VL MoE text (random weights)',
                            make_random_qwen3_vl_moe),
                           ('Qwen4 MoE (random weights)',
                            make_random_qwen4_moe)):
            with tempfile.TemporaryDirectory() as d:
                hf_model = make(d, args.seed)
                vocab = hf_model.config.get_text_config().vocab_size
                ids = rng.integers(0, vocab, size=args.num_tokens).tolist()
                ref = hf_logits(hf_model, ids)
                ok = check(name, ref, d, ids, args.tol) and ok

    print("All checks passed." if ok else "Some checks FAILED.")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
