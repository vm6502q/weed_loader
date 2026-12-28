"""
Check which Qwen checkpoints hf_to_weed.py converts, and which it refuses.

Uses tiny random checkpoints: no downloads, and no Weed build.

Usage:
    python3 -m unittest discover tests

Needs: pip install safetensors numpy
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, 'scripts'))
import hf_to_weed

HF_TO_WEED = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          os.pardir, 'scripts', 'hf_to_weed.py')

VOCAB, D_MODEL, D_FF, LAYERS, HEADS, KV_HEADS = 11, 16, 24, 2, 4, 2
HEAD_DIM = D_MODEL // HEADS


def qwen2_tensors():
    rng = np.random.default_rng(0)

    def rand(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    kv = KV_HEADS * HEAD_DIM
    t = {
        'model.embed_tokens.weight': rand(VOCAB, D_MODEL),
        'model.norm.weight': rand(D_MODEL),
        'lm_head.weight': rand(VOCAB, D_MODEL),
    }
    for i in range(LAYERS):
        p = f'model.layers.{i}'
        for name, out in (('q', D_MODEL), ('k', kv), ('v', kv)):
            t[f'{p}.self_attn.{name}_proj.weight'] = rand(out, D_MODEL)
            t[f'{p}.self_attn.{name}_proj.bias'] = rand(out)
        t[f'{p}.self_attn.o_proj.weight'] = rand(D_MODEL, D_MODEL)
        t[f'{p}.mlp.gate_proj.weight'] = rand(D_FF, D_MODEL)
        t[f'{p}.mlp.up_proj.weight'] = rand(D_FF, D_MODEL)
        t[f'{p}.mlp.down_proj.weight'] = rand(D_MODEL, D_FF)
        t[f'{p}.input_layernorm.weight'] = rand(D_MODEL)
        t[f'{p}.post_attention_layernorm.weight'] = rand(D_MODEL)
    return t


def qwen3_tensors():
    t = {k: v for k, v in qwen2_tensors().items()
         if not k.endswith('_proj.bias')}
    for i in range(LAYERS):
        for name in ('q_norm', 'k_norm'):
            t[f'model.layers.{i}.self_attn.{name}.weight'] = np.ones(
                HEAD_DIM, dtype=np.float32)
    return t


def qwen3_moe_tensors(experts=3):
    t = {k: v for k, v in qwen3_tensors().items() if '.mlp.' not in k}
    rng = np.random.default_rng(3)
    for i in range(LAYERS):
        p = f'model.layers.{i}.mlp'
        shapes = {f'{p}.gate.weight': (experts, D_MODEL)}
        for e in range(experts):
            for name in ('gate', 'up'):
                shapes[f'{p}.experts.{e}.{name}_proj.weight'] = (D_FF, D_MODEL)
            shapes[f'{p}.experts.{e}.down_proj.weight'] = (D_MODEL, D_FF)
        for k, shape in shapes.items():
            t[k] = rng.standard_normal(shape).astype(np.float32)
    return t


class QwenConversionTest(unittest.TestCase):
    def convert(self, model_type, tensors, *extra_args, **extra_config):
        """Returns (exit code, stderr, output file bytes or None)."""
        with tempfile.TemporaryDirectory() as d:
            save_file(tensors, os.path.join(d, 'model.safetensors'))
            with open(os.path.join(d, 'config.json'), 'w') as f:
                json.dump({
                    'model_type': model_type,
                    'vocab_size': VOCAB,
                    'hidden_size': D_MODEL,
                    'intermediate_size': D_FF,
                    'num_hidden_layers': LAYERS,
                    'num_attention_heads': HEADS,
                    'num_key_value_heads': KV_HEADS,
                    **extra_config,
                }, f)
            out = os.path.join(d, 'out.weed')
            r = subprocess.run(
                [sys.executable, HF_TO_WEED, '--model_dir', d,
                 '--output', out, *extra_args],
                capture_output=True, text=True)
            data = None
            if os.path.exists(out):
                with open(out, 'rb') as f:
                    data = f.read()
            return r.returncode, r.stderr, data

    def assert_refused(self, result, message):
        code, err, data = result
        self.assertEqual(code, 1, err)
        self.assertIn(message, err)
        self.assertNotIn('Traceback', err)
        self.assertIsNone(data, 'a refused model must not leave a file')

    def test_qwen2_is_converted(self):
        tensors = qwen2_tensors()
        code, err, data = self.convert('qwen2', tensors)
        self.assertEqual(code, 0, err)
        # Every weight is in the file (which also holds some metadata).
        self.assertGreater(len(data), sum(t.nbytes for t in tensors.values()))

    def test_qwen2_with_tied_embeddings_is_converted(self):
        tensors = qwen2_tensors()
        del tensors['lm_head.weight']
        code, err, _ = self.convert('qwen2', tensors)
        self.assertEqual(code, 0, err)

    def test_qwen3_is_converted_with_its_norms(self):
        tensors = qwen3_tensors()
        rng = np.random.default_rng(1)
        for k in tensors:
            if k.endswith(('q_norm.weight', 'k_norm.weight')):
                tensors[k] = rng.standard_normal(HEAD_DIM).astype(np.float32)
        code, err, data = self.convert('qwen3', tensors)
        self.assertEqual(code, 0, err)
        for k, v in tensors.items():
            if k.endswith(('q_norm.weight', 'k_norm.weight')):
                self.assertIn(v.tobytes(), data, k)

    def test_quantized_weights_are_converted(self):
        tensors = qwen3_tensors()
        sizes = []
        for bits in ('0', '8', '4'):
            code, err, data = self.convert('qwen3', tensors,
                                           '--weight_quant_bits', bits)
            self.assertEqual(code, 0, err)
            sizes.append(len(data))
        self.assertGreater(sizes[1], sizes[2])

    def test_qwen3_without_its_norms_is_refused(self):
        self.assert_refused(self.convert('qwen3', qwen2_tensors()),
                            '0 query and key norms')

    def test_qwen3_moe_is_converted(self):
        tensors = qwen3_moe_tensors()
        config = {'num_experts': 3, 'num_experts_per_tok': 2,
                  'norm_topk_prob': True}
        code, err, data = self.convert('qwen3_moe', tensors, **config)
        self.assertEqual(code, 0, err)
        self.assertGreater(len(data), sum(t.nbytes for t in tensors.values()))
        # The router keeps full precision in a quantized model.
        code, err, data = self.convert('qwen3_moe', tensors,
                                       '--weight_quant_bits', '8', **config)
        self.assertEqual(code, 0, err)
        for i in range(LAYERS):
            router = tensors[f'model.layers.{i}.mlp.gate.weight']
            self.assertIn(router.tobytes(), data)

    def test_experts_in_some_layers_are_refused(self):
        self.assert_refused(
            self.convert('qwen3_moe', qwen3_moe_tensors(), num_experts=3,
                         num_experts_per_tok=2, decoder_sparse_step=2),
            'only some of its layers')

    def test_rope_scaling_is_refused(self):
        self.assert_refused(
            self.convert('qwen2', qwen2_tensors(),
                         rope_scaling={'rope_type': 'yarn', 'factor': 4.0}),
            "RoPE scaling of type 'yarn'")

    def test_other_qwen_families_are_refused(self):
        for model_type in ('qwen', 'qwen2_moe', 'qwen2_vl', 'qwen4_moe',
                           'qwen3_5'):
            with self.subTest(model_type):
                self.assert_refused(
                    self.convert(model_type, qwen2_tensors()),
                    f"model_type '{model_type}' is not supported")

    def test_unknown_tensors_are_refused(self):
        tensors = qwen2_tensors()
        tensors['model.layers.0.self_attn.extra.weight'] = np.ones(
            4, dtype=np.float32)
        self.assert_refused(self.convert('qwen2', tensors),
                            'model.layers.0.self_attn.extra.weight')

    def test_qwen2_with_unexpected_norms_is_refused(self):
        self.assert_refused(self.convert('qwen2', qwen3_tensors()),
                            '4 query and key norms')



class WeightQuantizationTest(unittest.TestCase):
    def test_rotation_matches_weed(self):
        # The same constants are in Weed's test_seeded_rotation_is_portable.
        R = hf_to_weed.rotation_matrix(hf_to_weed.ROTATIONS['unitary'], 1, 8)
        np.testing.assert_allclose(R[0], [0.3332949, 0.3727124, -0.4977139, 0.0477586, -0.3957912, -0.3055312,
                                          0.4806060, -0.1379052], atol=1e-6)

    def test_rotations_are_orthogonal(self):
        for name, t in hf_to_weed.ROTATIONS.items():
            R = hf_to_weed.rotation_matrix(t, 5, 64)
            np.testing.assert_allclose(R @ R.T, np.eye(64), atol=1e-12,
                                       err_msg=name)

    def test_weights_survive(self):
        w = np.random.default_rng(2).standard_normal((7, 100))
        w = w.astype(np.float32)
        w[3] = 0
        for name, t in hf_to_weed.ROTATIONS.items():
            R = hf_to_weed.rotation_matrix(t, 5, 64)
            for bits, limit in ((4, 0.13), (8, 0.012)):
                scales, codes = hf_to_weed.quantize_weight(w, bits, t, 5)
                self.assertEqual(codes.shape, (7, 128 * bits // 8))
                if bits == 4:
                    codes = np.stack([codes & 15, codes >> 4], axis=2)
                    q = ((codes.reshape(7, -1) ^ 8).astype(int) - 8)
                else:
                    q = codes.view(np.int8)
                v = (q.reshape(7, 2, 64) + 0.5) * scales[:, :, None]
                v = (v @ R.T).reshape(7, 128)[:, :100]
                error = np.linalg.norm(v - w) / np.linalg.norm(w)
                self.assertLess(error, limit, (name, bits))
                self.assertTrue((v[3] == 0).all())


if __name__ == '__main__':
    unittest.main()
