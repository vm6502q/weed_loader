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


def qwen3_5_tensors(prefix='model.language_model.'):
    """Layer 0 has linear attention, and layer 1 has gated full attention."""
    rng = np.random.default_rng(4)
    shapes = {f'{prefix}embed_tokens.weight': (VOCAB, D_MODEL),
              f'{prefix}norm.weight': (D_MODEL,),
              'lm_head.weight': (VOCAB, D_MODEL),
              'model.visual.patch_embed.proj.weight': (3, 3),
              'mtp.norm.weight': (D_MODEL,)}
    for i in range(LAYERS):
        p = f'{prefix}layers.{i}'
        shapes.update({f'{p}.input_layernorm.weight': (D_MODEL,),
                       f'{p}.post_attention_layernorm.weight': (D_MODEL,),
                       f'{p}.mlp.gate_proj.weight': (D_FF, D_MODEL),
                       f'{p}.mlp.up_proj.weight': (D_FF, D_MODEL),
                       f'{p}.mlp.down_proj.weight': (D_MODEL, D_FF)})
    a = f'{prefix}layers.0.linear_attn'
    shapes.update({f'{a}.in_proj_qkv.weight': (32, D_MODEL),  # 8 + 8 + 16
                   f'{a}.in_proj_z.weight': (16, D_MODEL),
                   f'{a}.in_proj_b.weight': (4, D_MODEL),
                   f'{a}.in_proj_a.weight': (4, D_MODEL),
                   f'{a}.out_proj.weight': (D_MODEL, 16),
                   f'{a}.conv1d.weight': (32, 1, 4),
                   f'{a}.dt_bias': (4,), f'{a}.A_log': (4,),
                   f'{a}.norm.weight': (4,)})
    a = f'{prefix}layers.1.self_attn'
    shapes.update({f'{a}.q_proj.weight': (HEADS * HEAD_DIM * 2, D_MODEL),
                   f'{a}.k_proj.weight': (KV_HEADS * HEAD_DIM, D_MODEL),
                   f'{a}.v_proj.weight': (KV_HEADS * HEAD_DIM, D_MODEL),
                   f'{a}.o_proj.weight': (D_MODEL, HEADS * HEAD_DIM),
                   f'{a}.q_norm.weight': (HEAD_DIM,),
                   f'{a}.k_norm.weight': (HEAD_DIM,)})
    return {k: rng.standard_normal(v).astype(np.float32)
            for k, v in shapes.items()}


def qwen3_5_config(**extra):
    """The settings of the text part are nested, next to those for vision."""
    return {'vision_config': {}, 'text_config': {
        'model_type': 'qwen3_5_text', 'vocab_size': VOCAB,
        'hidden_size': D_MODEL, 'intermediate_size': D_FF,
        'num_hidden_layers': LAYERS, 'num_attention_heads': HEADS,
        'num_key_value_heads': KV_HEADS, 'head_dim': HEAD_DIM,
        'linear_num_key_heads': 2, 'linear_num_value_heads': 4,
        'linear_key_head_dim': 4, 'linear_value_head_dim': 4,
        'linear_conv_kernel_dim': 4, 'rms_norm_eps': 1e-6,
        'max_position_embeddings': 262144,
        'rope_parameters': {'rope_type': 'default', 'rope_theta': 1e7,
                            'partial_rotary_factor': 0.5}, **extra}}


def qwen4_tensors(streams=3, rank=5):
    """Like Qwen3.5, with a lookup table for layer 0"""
    rng = np.random.default_rng(5)
    prefix = 'model.language_model.'
    t = {k: v for k, v in qwen3_5_tensors(prefix).items()
         if 'layernorm' not in k and k != f'{prefix}norm.weight'}
    width = streams * D_MODEL
    shapes = {}
    for name in ('layers.0.attn_hyper_connection',
                 'layers.0.mlp_hyper_connection',
                 'layers.1.attn_hyper_connection',
                 'layers.1.mlp_hyper_connection', 'hyper_connection_mixer'):
        shapes.update({f'{name}.hc_norm.weight': (width,),
                       f'{name}.input_mix_weight_down.weight': (rank, width),
                       f'{name}.input_mix_weight_up.weight': (width, rank)})
        if name.startswith('layers'):
            shapes[f'{name}.block_inject_weight.weight'] = (streams, width)
    shapes.update({'layers.1.self_attn.indexer.index_qk_proj.weight':
                   (3 * 8, D_MODEL),
                   'layers.1.self_attn.indexer.q_layernorm.weight': (8,),
                   'layers.1.self_attn.indexer.k_layernorm.weight': (8,),
                   'layers.0.ple.key_proj.weight': (width, 8),
                   'layers.0.ple.value_proj.weight': (D_MODEL, 8),
                   'layers.0.ple.norm_key.weight': (width,),
                   'layers.0.ple.norm_query.weight': (width,),
                   'layers.0.ple.norm_conv.weight': (width,),
                   'layers.0.ple.conv1d.weight': (width, 1, 4)})
    # (Twelve parts, so that alphabetic order would be wrong)
    for i in range(12):
        shapes['layers.0.ple.ple_embedding.ngram_embedding'
               f'.shard_{i}.weight'] = (2, 2)
    t.update({prefix + k: rng.standard_normal(v).astype(np.float32)
              for k, v in shapes.items()})
    for name, v in (('layer_multipliers', [2**62 + 1, 3, 5]),
                    ('ngram_heads_vocab_sizes', [5, 5, 7, 7]),
                    ('ngram_heads_offsets', [0, 5, 10, 17])):
        t[f'{prefix}layers.0.ple.ple_embedding.{name}'] = np.array(v, np.int64)
    return t


def qwen4_config(**extra):
    config = qwen3_5_config(
        model_type='qwen4_moe_text', output_gate_type='sigmoid', hc_count=3,
        heads_per_ngram=2, ngram_size=3, eos_token_id=[9, 8],
        indexer_n_heads=2, indexer_head_dim=8, indexer_budget=4,
        indexer_compress_ratio=2, **extra)
    return config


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

    def test_qwen3_5_is_converted(self):
        tensors = qwen3_5_tensors()
        code, err, data = self.convert('qwen3_5', tensors, **qwen3_5_config())
        self.assertEqual(code, 0, err)
        # These norms are stored as the difference from 1, except for the one
        # in the linear attention.
        p = 'model.language_model.layers.0.'
        norm = tensors[p + 'input_layernorm.weight']
        self.assertIn((norm + 1).tobytes(), data)
        self.assertIn(tensors[p + 'linear_attn.norm.weight'].tobytes(), data)
        self.assertNotIn(
            tensors['model.visual.patch_embed.proj.weight'].tobytes(), data)

    def test_qwen3_5_length_is_limited(self):
        raw = qwen3_5_config()['text_config']
        config = hf_to_weed.normalise_config(raw, 'qwen', -1e9)
        self.assertEqual(config['max_position_embeddings'],
                         hf_to_weed.MAX_SEQ_LEN)

    def test_qwen3_5_unsupported_options_are_refused(self):
        self.assert_refused(
            self.convert('qwen3_5', qwen3_5_tensors(),
                         **qwen3_5_config(output_gate_type='tanh')),
            "output_gate_type 'tanh'")

    def test_qwen4_is_converted(self):
        tensors = qwen4_tensors()
        code, err, data = self.convert('qwen4_moe', tensors, **qwen4_config())
        self.assertEqual(code, 0, err)
        p = 'model.language_model.layers.0.'
        norm = tensors[p + 'attn_hyper_connection.hc_norm.weight']
        self.assertIn((norm + 1).tobytes(), data)
        ple = p + 'ple.ple_embedding.'
        # Integers stay exact, and the parts of the table are in order.
        multipliers = tensors[ple + 'layer_multipliers']
        self.assertNotEqual(int(float(multipliers[0])), int(multipliers[0]))
        self.assertIn(multipliers.tobytes(), data)
        table = np.concatenate([
            tensors[f'{ple}ngram_embedding.shard_{i}.weight']
            for i in range(12)])
        header = np.array([24, 2, 32], np.int64).tobytes()
        self.assertIn(header + table.tobytes(), data)
        # With 8 bits, the table has a scale for each row.
        code, err, data = self.convert('qwen4_moe', tensors,
                                       '--weight_quant_bits', '8',
                                       **qwen4_config())
        self.assertEqual(code, 0, err)
        at = data.index(np.array([24, 2, 8], np.int64).tobytes()) + 24
        rows = np.frombuffer(data[at:at + 24 * 6], np.uint8).reshape(24, 6)
        scales = rows[:, :4].copy().view('<f4')
        restored = scales * rows[:, 4:].copy().view(np.int8)
        np.testing.assert_allclose(restored, table,
                                   atol=np.abs(table).max() / 250)

    def test_qwen4_unsupported_options_are_refused(self):
        self.assert_refused(
            self.convert('qwen4_moe', qwen4_tensors(),
                         **qwen4_config(indexer_kv_heads=2)),
            "indexer_kv_heads '2'")

    def test_qwen4_parts_in_older_models_are_refused(self):
        self.assert_refused(
            self.convert('qwen3_5', qwen4_tensors(), **qwen3_5_config()),
            "can't represent")

    def test_bfloat16_table_stays_exact(self):
        table = np.array([[1.5, -2.0], [0.0, 3.140625]], np.float32)

        class Tensors(dict):
            def is_bfloat16(self, key):
                return True

        with tempfile.TemporaryFile() as f:
            hf_to_weed.write_row_table(f, Tensors(a=table), ['a'])
            f.seek(0)
            data = f.read()
        self.assertEqual(data[:24], np.array([2, 2, 16], np.int64).tobytes())
        upper = np.frombuffer(data[24:], '<u2').astype(np.uint32) << 16
        np.testing.assert_array_equal(upper.view(np.float32).reshape(2, 2),
                                      table)

    def test_qwen3_vl_text_is_converted(self):
        tensors = {k.replace('model.', 'model.language_model.', 1): v
                   for k, v in qwen3_tensors().items()}
        tensors['model.visual.patch_embed.proj.weight'] = np.ones(
            (3, 3), np.float32)
        config = {'model_type': 'qwen3_vl_text', 'hidden_size': D_MODEL,
                  'num_hidden_layers': LAYERS, 'num_attention_heads': HEADS,
                  'num_key_value_heads': KV_HEADS, 'head_dim': HEAD_DIM,
                  'max_position_embeddings': 262144}
        code, err, data = self.convert('qwen3_vl', tensors,
                                       text_config=config)
        self.assertEqual(code, 0, err)
        # It is the same as Qwen3, except for the maximum length.
        code, err, text = self.convert(
            'qwen3', qwen3_tensors(), head_dim=HEAD_DIM,
            max_position_embeddings=hf_to_weed.MAX_SEQ_LEN)
        self.assertEqual(code, 0, err)
        self.assertEqual(data, text)

    def test_transposed_experts_are_converted(self):
        # The original checkpoints of Qwen3-VL store these the other way.
        results = []
        for order in ((0, 1, 2), (0, 2, 1)):
            rng = np.random.default_rng(6)
            gate_up = rng.standard_normal((3, 12, D_MODEL)).astype(np.float32)
            down = rng.standard_normal((3, D_MODEL, 6)).astype(np.float32)
            tensors = {'m.gate.weight': np.ones((3, D_MODEL), np.float32),
                       'm.experts.gate_up_proj': gate_up.transpose(order),
                       'm.experts.down_proj': down.transpose(order)}
            with tempfile.TemporaryFile() as f:
                hf_to_weed.write_mixture_of_experts(f, tensors, 'm', {
                    'd_model': D_MODEL, 'experts_per_token': 2,
                    'is_moe_normalized': True, 'num_experts': 3})
                f.seek(0)
                results.append(f.read())
        self.assertEqual(results[0], results[1])

    def test_partial_rotary_permutation(self):
        # Pairs (0, 2) and (1, 3) of HF become pairs (0, 4) and (1, 5).
        self.assertEqual(hf_to_weed.rotary_permutation(8, 4).tolist(),
                         [0, 1, 4, 5, 2, 3, 6, 7])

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
        for model_type in ('qwen', 'qwen2_moe', 'qwen2_vl', 'qwen3_next'):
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


class ChatFormatTest(unittest.TestCase):
    def test_formats(self):
        try:
            import weed_qwen_chat as chat
        except (ImportError, OSError, SystemExit) as e:
            self.skipTest(f'needs Weed and tokenizers: {e}')
        self.assertEqual(chat.chat_format('', False), ('', ''))
        self.assertEqual(chat.chat_format("{{- '<think>\\n' }}", False),
                         ('', '<think>\n'))
        start, answer = chat.chat_format('Reasoning effort is set to ', True)
        self.assertIn('effort is set to off.', start)
        self.assertEqual(answer, '<think></think>')


if __name__ == '__main__':
    unittest.main()
