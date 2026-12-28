"""
Check conversion between .weed formats, and fine-tuning in between.

Uses a tiny random checkpoint: no downloads, but this needs a Weed build (from
WEED_SHARED_LIB_PATH, or installed). It is skipped without one.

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

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_hf_to_weed import (D_FF, D_MODEL, HEADS, KV_HEADS, LAYERS, VOCAB,
                             qwen3_tensors)

try:
    from weed_loader.dtype import DType
    from weed_loader.weed_module import WeedModule
    from weed_loader.weed_tensor import WeedTensor
    HAS_WEED = True
except (OSError, AttributeError):
    HAS_WEED = False

IDS = [1, 5, 2, 8, 3, 9, 0, 4]
# 7 in each layer, and the head
MATRICES = 7 * LAYERS + 1


@unittest.skipUnless(HAS_WEED, "needs a Weed build")
class WeedToWeedTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name
        tensors = {k: (v if v.ndim == 1 else 0.3 * v)
                   for k, v in qwen3_tensors().items()}
        save_file(tensors, self.path('model.safetensors'))
        with open(self.path('config.json'), 'w') as f:
            json.dump({
                'model_type': 'qwen3', 'vocab_size': VOCAB,
                'hidden_size': D_MODEL, 'intermediate_size': D_FF,
                'num_hidden_layers': LAYERS, 'num_attention_heads': HEADS,
                'num_key_value_heads': KV_HEADS}, f)
        self.run_script('hf_to_weed.py', '--model_dir', self.dir, '--output',
                        self.path('float.weed'))

    def path(self, name):
        return os.path.join(self.dir, name)

    def run_script(self, script, *args, code=0):
        env = dict(os.environ, PYTHONPATH=ROOT)
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, 'scripts', script), *args],
            capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, code, r.stdout + r.stderr)
        return r.stdout

    def convert(self, src, dst, *args):
        self.run_script('weed_to_weed.py', '--input', self.path(src),
                        '--output', self.path(dst), *args)

    def read(self, name):
        with open(self.path(name), 'rb') as f:
            return f.read()

    def logits(self, model):
        if isinstance(model, str):
            model = WeedModule(self.path(model))
        r = model.forward(WeedTensor(data=IDS, shape=[len(IDS)], stride=[1],
                                     dtype=DType.INT, offset=0))
        model.reset_kv_cache()
        return np.array(r.data)

    def assert_close(self, a, b, limit):
        self.assertLess(np.linalg.norm(a - b) / np.linalg.norm(b), limit)

    def test_round_trip(self):
        self.convert('float.weed', 'q8.weed', '--weight_quant_bits', '8',
                     '--quant_seed', '3')
        self.convert('q8.weed', 'restored.weed')
        self.assertLess(len(self.read('q8.weed')),
                        len(self.read('float.weed')))
        self.assertEqual(len(self.read('restored.weed')),
                         len(self.read('float.weed')))
        q8 = self.logits('q8.weed')
        self.assert_close(q8, self.logits('float.weed'), 0.05)
        self.assert_close(self.logits('restored.weed'), q8, 1e-4)

    def test_same_layout_as_hf_to_weed(self):
        for bits in ('8', '4'):
            args = ('--weight_quant_bits', bits, '--quant_seed', '3')
            self.run_script('hf_to_weed.py', '--model_dir', self.dir,
                            '--output', self.path('hf.weed'), *args)
            self.convert('float.weed', 'weed.weed', *args)
            self.assertEqual(len(self.read('weed.weed')),
                             len(self.read('hf.weed')))
            self.assert_close(self.logits('weed.weed'),
                              self.logits('hf.weed'), 0.01)

    def test_unchanged_format_is_unchanged(self):
        args = ('--weight_quant_bits', '8', '--quant_seed', '3')
        self.convert('float.weed', 'a.weed', *args)
        self.convert('a.weed', 'b.weed', *args)
        self.assertEqual(self.read('a.weed'), self.read('b.weed'))
        self.convert('float.weed', 'c.weed')
        self.assertEqual(self.read('c.weed'), self.read('float.weed'))

    def test_every_default_seed_is_new(self):
        a, b = (WeedModule(self.path('float.weed')) for _ in range(2))
        self.assertEqual(a.quantize(), MATRICES)
        self.assertEqual(b.quantize(), MATRICES)
        a.save(self.path('a.weed'))
        b.save(self.path('b.weed'))
        self.assertNotEqual(self.read('a.weed'), self.read('b.weed'))

    def test_training_needs_and_survives_conversion(self):
        m = WeedModule(self.path('float.weed'))
        m.quantize(8, seed=3)
        with self.assertRaises(RuntimeError):
            m.train_step(IDS[:-1], IDS[1:], 1e-3, 'adam')
        self.assertEqual(m.dequantize(), MATRICES)
        self.assertEqual(m.dequantize(), 0)
        losses = [m.train_step(IDS[:-1], IDS[1:], 1e-3, 'adam')
                  for _ in range(20)]
        self.assertLess(losses[-1], 0.9 * losses[0])
        m.quantize(8)
        self.assertEqual(m.dequantize(), MATRICES)
        # (Adam starts again, on the new parameters.)
        self.assertLess(m.train_step(IDS[:-1], IDS[1:], 0.0, 'adam'),
                        losses[0] - 0.8 * (losses[0] - losses[-1]))

    def test_bad_arguments(self):
        m = WeedModule(self.path('float.weed'))
        with self.assertRaises(ValueError):
            m.quantize(5)
        with self.assertRaises(ValueError):
            m.quantize(8, 'other')
        self.run_script('weed_to_weed.py', '--input', self.path('float.weed'),
                        '--output', self.path('float.weed'), code=2)


if __name__ == '__main__':
    unittest.main()
