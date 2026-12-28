#!/usr/bin/env python3
"""
check_hf_training.py — Check fine-tuning in Weed against PyTorch.

(C) Daniel Strano and the Qrack contributors 2026.

This file was produced almost in its entirety, verbatim, by (Anthropic) Claude.

Use of this source code is governed by an MIT-style license that can be
found in the LICENSE file or at https://opensource.org/licenses/MIT.

For small, randomly-initialized models of every supported Qwen design (nothing
to download), this checks three things:
  1. the gradient of every parameter, from one SGD step in Weed and in PyTorch,
  2. the loss over several Adam steps, and
  3. that the tuned model gives the same loss after it is saved and loaded.

Usage:
    python3 check_hf_training.py
    python3 check_hf_training.py --only qwen3_5 qwen4_moe --num_tokens 30

Needs: pip install torch transformers safetensors numpy
"""

import argparse
import contextlib
import io
import os
import struct
import sys
import tempfile

import check_hf_parity as parity
import hf_to_weed
import numpy as np
import torch
from weed_loader.weed_module import WeedModule

DESIGNS = {
    'qwen2': parity.make_random_qwen,
    'qwen3': parity.make_random_qwen3,
    'qwen3_moe': parity.make_random_qwen3_moe,
    'qwen3_5': parity.make_random_qwen3_5,
    'qwen3_5_moe': parity.make_random_qwen3_5_moe,
    'qwen3_vl': parity.make_random_qwen3_vl,
    'qwen3_vl_moe': parity.make_random_qwen3_vl_moe,
    'qwen4_moe': parity.make_random_qwen4_moe,
}


def convert(model_dir, path):
    """
    Convert a checkpoint, and return (name, count of elements) for each
    parameter, in order.
    """
    found = []
    write_parameter = hf_to_weed.write_parameter

    def spy(f, arr, offset=0, label=''):
        write_parameter(f, arr, offset, label)
        found.append((label or 'parameter', arr.size))

    argv = sys.argv
    hf_to_weed.write_parameter = spy
    sys.argv = ['hf_to_weed.py', '--model_dir', model_dir, '--output', path]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            hf_to_weed.main()
    finally:
        hf_to_weed.write_parameter = write_parameter
        sys.argv = argv
    return found


def read(path, places):
    with open(path, 'rb') as f:
        data = f.read()
    # (Training can add dimensions of size 1 to a parameter, so offsets differ
    # between files. Look for the start of each storage, as in write_storage().)
    dense = (hf_to_weed.StorageType.REAL_CPU_DENSE,
             hf_to_weed.StorageType.REAL_GPU_DENSE)
    out, end = [], 12
    for label, n in places:
        size = struct.pack('<Q', n)
        while True:
            # (Its type and its device ID come before the size.)
            end = data.find(size, end)
            if end < 0:
                raise RuntimeError(f"{label} is missing from {path}")
            if struct.unpack_from('<I', data, end - 12)[0] in dense:
                break
            end += 1
        start = end + len(size)
        end = start + 4 * n
        out.append(np.frombuffer(data, '<f4', n, start).astype(np.float64))
    return out


def hf_loss(model, ids):
    logits = model(torch.tensor([ids[:-1]])).logits[0]
    return torch.nn.functional.cross_entropy(logits, torch.tensor(ids[1:]))


def check(name, make, seed, num_tokens, steps, tol):
    with tempfile.TemporaryDirectory() as d:
        first, tuned = os.path.join(d, 'a.weed'), os.path.join(d, 'b.weed')
        model = make(d, seed)
        places = convert(d, first)
        rng = np.random.default_rng(seed)
        vocab = model.config.get_text_config().vocab_size
        ids = rng.integers(0, vocab, size=num_tokens + 1).tolist()

        # Weed doesn't train the lookup table of Qwen4.
        params = [p for n, p in model.named_parameters()
                  if not is_table(n, p)]
        start = [p.detach().clone() for p in params]

        # 1. Gradients: with SGD, the change is the gradient times the rate.
        rate = 0.5
        weed = WeedModule(first)
        weed_loss = weed.train_step(ids[:-1], ids[1:], rate, 'sgd')
        weed.save(tuned)
        del weed
        before, after = read(first, places), read(tuned, places)
        loss = hf_loss(model, ids)
        loss.backward()
        ok = abs(weed_loss - loss.item()) <= tol * max(1.0, loss.item())
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p -= rate * p.grad
        ref_dir = os.path.join(d, 'ref')
        os.mkdir(ref_dir)
        save(model, name, ref_dir)
        convert(ref_dir, os.path.join(ref_dir, 'c.weed'))
        ref = read(os.path.join(ref_dir, 'c.weed'), places)
        total = np.sqrt(sum(((b - r) ** 2).sum() for b, r in zip(before, ref)))
        worst, idle = (0.0, ''), 0
        for (label, _), b, a, r in zip(places, before, after, ref):
            size = np.sqrt(((b - r) ** 2).sum())
            err = np.sqrt(((a - r) ** 2).sum())
            # (A change is only known to the precision of the parameter.)
            slack = 1e-7 * np.sqrt((b ** 2).sum()) + 1e-6 * total
            idle += (size == 0.0)
            worst = max(worst, (err / (size + slack / tol), label))
        ok = ok and (worst[0] <= tol)
        print(f"{name}: loss {weed_loss:.5f} in Weed, {loss.item():.5f} in "
              f"PyTorch")
        print(f"  {'PASS' if ok else 'FAIL'}  gradients of {len(places)} "
              f"parameters ({idle} without any): largest relative error "
              f"{worst[0]:.2g} ({worst[1]})")

        # 2. Adam
        with torch.no_grad():
            for p, s in zip(params, start):
                p.copy_(s)
                p.grad = None
        adam = torch.optim.Adam(params, lr=1e-3)
        weed = WeedModule(first)
        ours, theirs = [], []
        for _ in range(steps):
            ours.append(weed.train_step(ids[:-1], ids[1:], 1e-3, 'adam'))
            loss = hf_loss(model, ids)
            adam.zero_grad()
            loss.backward()
            adam.step()
            theirs.append(loss.item())
        err = max(abs(a - b) for a, b in zip(ours, theirs))
        # (Rounding errors grow with each step.)
        passed = err <= 10 * tol * max(1.0, theirs[0])
        ok = ok and passed
        print(f"  {'PASS' if passed else 'FAIL'}  {steps} Adam steps: loss "
              f"{ours[0]:.4f} to {ours[-1]:.4f} in Weed, to {theirs[-1]:.4f} "
              f"in PyTorch (largest difference {err:.2g})")

        # 3. The tuned model, from a file, without gradients
        weed.save(tuned)
        last = weed.train_step(ids[:-1], ids[1:], 0.0, 'sgd')
        del weed
        logits = torch.tensor(parity.weed_forward(WeedModule(tuned), ids[:-1]))
        saved = torch.nn.functional.cross_entropy(
            logits, torch.tensor(ids[1:])).item()
        passed = abs(saved - last) <= tol
        ok = ok and passed
        print(f"  {'PASS' if passed else 'FAIL'}  saved and loaded: loss "
              f"{saved:.4f}, expected {last:.4f}")
    return ok


def is_table(name, p):
    return 'ngram' in name and 'embed' in name and p.dim() == 2


def save(model, name, out_dir):
    if name in ('qwen2', 'qwen3'):
        parity.save_checkpoint(model, model.config, out_dir)
    else:
        model.save_pretrained(out_dir)


def main():
    parser = argparse.ArgumentParser(
        description='Check fine-tuning in Weed against PyTorch.')
    parser.add_argument('--only', nargs='+', choices=list(DESIGNS),
                        default=list(DESIGNS), help='Designs to check')
    parser.add_argument('--num_tokens', type=int, default=20)
    parser.add_argument('--steps', type=int, default=10,
                        help='Count of Adam steps (default: 10)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--tol', type=float, default=1e-3,
                        help='Allowed relative error (default: 1e-3)')
    args = parser.parse_args()

    ok = True
    for name in args.only:
        ok = check(name, DESIGNS[name], args.seed, args.num_tokens, args.steps,
                   args.tol) and ok
    print("All checks passed." if ok else "Some checks FAILED.")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
