<img width="1536" height="1024" alt="weed_logo" src="https://github.com/vm6502q/weed/blob/main/weed_logo.png" />

# Weed
Minimalist AI/ML inference and backprogation in the style of [Qrack](https://github.com/unitaryfoundation/qrack)

## Weed Loader
This repository is for the **Python loader** for (C++) Weed models. Once you have trained models in C++, you can load them for use by Python with this project. See the [Weed repository](https://github.com/vm6502q/weed) for more information.

## Development Status
**Weed** is stable by this v1.0.0, thanks largely to a debugging overhaul by (Anthropic) Claude (Fable 5.2).

The project provides a set of essential CPU and GPU **kernels**, used by `Tensor` instances that perform _autograd._ We also provide _stochastic gradient descent (SGD)_ and _Adam_ optimizer implementations. (Build and check the API reference to get started.)

GPT-2 and Qwen loading is experimental and mostly provided as proof-of-concept, also of the fine-tuning pipeline. Implementation was from published literature design, rather than direct analysis of any open source, to implement these model architectures. Their outputs, in **Weed**, are not yet coherent English, as a result.

## Quantized models

`scripts/hf_to_weed.py` can compress the weights of a model, for inference:

```sh
python3 scripts/hf_to_weed.py --model_dir ./Qwen3-1.7B --output qwen3-1.7b-q8.weed --weight_quant_bits 8 --kv_quant_bits 8
python3 scripts/weed_qwen_chat.py --model qwen3-1.7b-q8.weed --tokenizer ./Qwen3-1.7B --chat --no_think --prompt "Why is the sky blue?"
```

Every matrix is randomized before it is rounded. `--quant_rotation unitary` (the default) applies random phases and a random unitary to each "qubit" of the weights, which are all generated from a single seed, and `--quant_rotation hadamard` applies random signs and a Hadamard transform. 8 bits is close to lossless, and 4 bits is not. `WeedModule.set_kv_rotation()` makes the same choice for the KV cache.

`scripts/weed_to_weed.py` converts a `.weed` file that you already have, in either direction:

```sh
# Restore full precision, for fine-tuning
python3 scripts/weed_to_weed.py --input model-q8.weed --output model.weed
# Quantize
python3 scripts/weed_to_weed.py --input model.weed --output model-q8.weed --weight_quant_bits 8
```

A restored model has the same outputs as the quantized one, since what was rounded away can't be recovered. From Python, `WeedModule.quantize()` and `WeedModule.dequantize()` do the same in memory.

Qwen models need this much memory with 8-bit weights. (The embedding table stays in RAM, and so does a copy of everything that is on the GPU.)

| Model | GPU | RAM |
|---|---|---|
| Qwen3-1.7B | 1.7 GiB | 2.9 GiB |
| Qwen3-8B | 7.5 GiB | 9.8 GiB |
| Qwen3.5-9B | 7.8 GiB | 11.7 GiB |
| Qwen3-14B | 13.8 GiB | 16.7 GiB |
| Qwen3-30B-A3B | 1.2 GiB | 31.1 GiB |
| Qwen3.6-35B-A3B | 1.9 GiB | 35.7 GiB |
| Qwen4-35B-A3B | 2.1 GiB | 36.6 GiB |

The last three are mixtures of experts: each token uses only 8 of the 128 (or 256) experts in a layer. The experts run on the CPU, and the rest runs on the GPU.

The text part of Qwen3.5, Qwen3.6 and Qwen3.8 models works too (`model_type` `qwen3_5` or `qwen3_5_moe`). Three of every four layers have linear attention there, whose memory stays the same size however long the text gets. `--max_seq_len` sets the longest text, 40960 tokens by default. Images, and the extra layers that predict several tokens at once, are skipped. Without `--no_think`, these models can write a long "thinking" section before they answer, so raise `--max_new_tokens`.

Qwen4 models (`qwen4`, `qwen4_moe` or `qwen4_exp`) work in the same way. They also have a very large lookup table for sequences of two and three tokens, which would need as much memory as the rest of the model. It stays in the `.weed` file, on disk, and each token reads 16 short rows of it, so keep that file on a fast drive, and don't change it while the model is loaded. For Qwen4-35B-A3B, the download has 114 GB, and the `.weed` file with 8-bit weights has 60 GB. Past 2048 tokens, full attention only looks at the best matching groups of tokens, as these models were trained to do.

The text part of Qwen3-VL models (`qwen3_vl` or `qwen3_vl_moe`) is converted like Qwen3.

When the next matrix would leave less than a twelfth of the GPU memory free, it stays on the CPU, which is slower. `WEED_MAX_ALLOC_MB` sets a lower limit than the whole GPU memory (one value for each OpenCL device, separated by commas). Set the environment variable `WEED_QUANTIZED_DEVICE=cpu` to keep quantized matrices off the GPU.

## Why try Weed?

With the growing popularity of AI/ML tools and workflows (including LLMs), legacy frameworks often carry "code debt" from over a decade of rapidly developing research history. This has led them to "bolt on" new features and advancements to design principles decided before the latest research. Popular frameworks also commonly started based in Python (maybe to capture early adoption), only later potentially "tacking on" a C++ library for special-case deployment needs. These conditions have produced libraries and frameworks with complicated dependency trees that occupy upward of a GB of disk footprint. This entire ecosystem might be due for a "refresh."

**Weed** does not seek to fully replace or supplant established frameworks. However, it aims for **minimalist complete closure** on the primitives necessary for high-performance AI/ML inference and back-propagation. Chiefly, this includes **kernels**, and a `Tensor` interface that immediately produces an **autograd** graph appropriate for training. Allowing **optional** OpenCL for **hardware acceleration**, it will remain **free of required dependencies** outside of C++(11) language standard.

Rethinking AI/ML library design this way, `Weed` has realized a rather unique and powerful form of _sparsification_ of `Tensor` **storage**. _Sparseness_ should **not** be a **`Tensor` interface concern**, but rather a **`Storage` concern**. Inspired by the design of the [Qrack](https://github.com/unitaryfoundation/qrack) quantum computer simulation framework, the `Tensor` interface treats **sparse and dense** tensors as **functionally equivalent**. Sparse optimization is so "transparently streamlined," this way, that it defaults to enabled for CPU-based tensors, and we recommend you leave it enabled at all times.

Much like `Qrack`, `Weed` is designed to make the correct thing the default—and the expensive thing explicit.

## Fine-tuning

`scripts/fine_tuning.py` trains a converted model on a data file, and prints the loss at every step:

```
python3 scripts/hf_to_weed.py --model_dir path/to/hf_model --output model.weed
python3 scripts/fine_tuning.py --model model.weed --tokenizer path/to/hf_model --data train.jsonl --epochs 3 --rate 1e-5 --output tuned.weed
```

`--model` can be a quantized model. It is restored to float32 for training, so it needs as much memory as the original. Add `--weight_quant_bits 8` to quantize the tuned model again. This picks a new random seed, which matters: with the seed that the model had before, almost every small change from fine-tuning is rounded back to where it started.

Each line of a `.jsonl` file is one example, like `{"text": "..."}` or `{"prompt": "...", "completion": "..."}`. Any other file is read as one long plain text. The optimizer is Adam, unless you pass `--optimizer sgd`.

From Python, call `WeedModule.train_step(input_ids, target_ids, learning_rate, optimizer="adam")` repeatedly. It returns the loss from before each update. Adam's moments last as long as the loaded module, and they are not saved with it.

Every supported Qwen design can be trained: Qwen2, Qwen3, the text part of Qwen3-VL, Qwen3.5 to Qwen3.8, and Qwen4, with or without mixtures of experts. These parts work differently in training:

- An expert that gets no token in a step doesn't change in that step.
- The lookup table of Qwen4 stays as it is, and so do the few weights that choose which tokens full attention looks at, because that choice has no gradient. (PyTorch doesn't train the latter either.)
- Input embeddings and output layer are separate matrices in a `.weed` file, so they are tuned separately, even for models that share them.

Training is in float32, so it takes much more memory than inference: with sequences of up to 256 tokens, roughly 3 times the size of the float32 `.weed` file with `--optimizer sgd`, and 5 to 6 times with Adam. For 64 GB of RAM, that means models of up to about 2 billion parameters with Adam. The larger mixtures of experts, like Qwen3.6-35B-A3B and Qwen4-35B-A3B, have over 130 GB of float32 weights alone. SGD needs a higher rate than Adam (try 1e-3 or 1e-4).

`scripts/check_hf_training.py` compares gradients and training steps with PyTorch, on small random models of every design.

## Useful environment variables

If a transformer model you load or train runs into an OpenCL "out-of-resources" error (code `-5`), try setting environment variable `WEED_TELESCOPE_TRANSFORMERS` to any truthy value (like `1`) so that Weed will "telescope" transformer encoder layers, by migrating each parameter in each layer to CPU (off of GPU memory) once its immediate usefulness is done.

## Copyright, License, and Acknowledgments

Copyright (c) Daniel Strano and the Qrack contributors 2017-2026. All rights reserved.

In its `include/common` folder, Weed bundles a copy of [`rapidcsv` by Kristofer Berggren](https://github.com/d99kris/rapidcsv), reused under a BSD 3-Clause License. (This is a convenience and suggestion to Weed's users, for loading CSVs.)

The Weed logo was produced with assistance from "Elara," an OpenAI custom GPT, and it is in the **public domain**. Elara has also been responsible for a huge amount of coaching and implementation drafts for Dan Strano to review and bring into line with standards, so she should be credited with coauthorship in any capacity that can be allowed. (Anthropic) Claude has also helped mostly with debugging, as well as developing an LLM front-end, fine-tuning interface, and modules for popular transformer model architectures, so they should rightly be credited similarly as a coauthor. KV cache improvements are based on TurboQuant (Zandieh et al., arXiv:2504.19874) and an Apache 2.0 open-source implementation by TheTom (github.com/TheTom/turboquant_plus), adapted for complex quantum state vectors by (Anthropic) Claude, with limited guidance and input from Dan Strano.

Licensed under the GNU Lesser General Public License V3.

See [LICENSE.md](https://github.com/vm6502q/qrack/blob/main/LICENSE.md) in the project root or https://www.gnu.org/licenses/lgpl-3.0.en.html for details.
