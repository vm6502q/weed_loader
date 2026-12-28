#!/usr/bin/env python3
"""
weed_to_weed.py — Convert the weights of a .weed model to another format.

(C) Daniel Strano and the Qrack contributors 2026.

This file was produced almost in its entirety, verbatim, by (Anthropic) Claude.

Use of this source code is governed by an MIT-style license that can be
found in the LICENSE file or at https://opensource.org/licenses/MIT.

Usage:
    # Restore full precision, to fine-tune a quantized model
    python3 weed_to_weed.py --input model-q8.weed --output model.weed

    # Quantize a (fine-tuned) model
    python3 weed_to_weed.py --input tuned.weed --output tuned-q8.weed --weight_quant_bits 8

Restoring full precision doesn't recover what was rounded away: the restored
model has the same outputs as the quantized one. So, if you still have the
original full-precision model, it is the better one to fine-tune.
"""

import argparse
import os
import sys

try:
    from weed_loader.weed_module import WeedModule
except ImportError:
    print("weed_loader not found. Ensure it is installed or on PYTHONPATH.")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description='Convert the weights of a .weed model to another format.')
    parser.add_argument('--input', required=True,
                        help='Path to .weed model file')
    parser.add_argument('--output', required=True,
                        help='Path for the converted model')
    parser.add_argument('--weight_quant_bits', type=int, default=0,
                        choices=[0, 4, 8],
                        help='Weight quantization bits (default: 0, for '
                             'float32, which can be fine-tuned). 8 is nearly '
                             'lossless, at about a quarter of the size. 4 is '
                             'clearly lossy')
    parser.add_argument('--quant_rotation', default='unitary',
                        choices=['none', 'unitary', 'hadamard', 'haar'],
                        help='How weights are randomized before quantization '
                             '(default: unitary; see hf_to_weed.py)')
    parser.add_argument('--quant_seed', type=int, default=None,
                        help='Seed for randomizing the weights (default: a new '
                             'random seed). Never reuse the seed that a model '
                             'had before it was fine-tuned: this rounds most '
                             'of the training away')
    args = parser.parse_args()

    if (args.quant_seed is not None) and not 0 <= args.quant_seed < (1 << 63):
        parser.error("--quant_seed must be between 0 and 2^63 - 1")
    if os.path.exists(args.output) and os.path.samefile(args.input,
                                                        args.output):
        parser.error("--output must not be the --input file")

    print(f"Loading model from: {args.input}")
    model = WeedModule(args.input)

    if args.weight_quant_bits:
        n = model.quantize(args.weight_quant_bits, args.quant_rotation,
                           args.quant_seed)
        print(f"Converted {n} matrices to {args.weight_quant_bits} bits.")
    else:
        n = model.dequantize()
        print(f"Restored {n} matrices to float32.")
        if not n:
            print("(The model was not quantized.)")

    # (An interrupted conversion never leaves a partial file under this name.)
    part = args.output + '.part'
    try:
        model.save(part)
        os.replace(part, args.output)
    except BaseException:
        if os.path.exists(part):
            os.remove(part)
        raise

    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"Written: {args.output}  ({size_mb:.1f} MB)")

if __name__ == '__main__':
    main()
