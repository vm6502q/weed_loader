import argparse
import json
import os
import random
import shutil
import sys

try:
    from tokenizers import Tokenizer
except ImportError:
    print("Missing dependency: pip install tokenizers")
    sys.exit(1)

try:
    from weed_loader.weed_module import WeedModule
    from weed_loader.weed_tensor import WeedTensor
    from weed_loader.dtype import DType
except ImportError:
    print("weed_loader not found. Ensure it is installed or on PYTHONPATH.")
    sys.exit(1)

def load_tokenizer(tokenizer_dir: str) -> Tokenizer:
    """Load the tokenizer from a HuggingFace model directory."""
    # Try tokenizer.json first (fast tokenizer). Qwen4 repositories have it in
    # a subdirectory.
    for sub in ('', 'tokenizer-compat'):
        tok_json = os.path.join(tokenizer_dir, sub, 'tokenizer.json')
        if os.path.exists(tok_json):
            return Tokenizer.from_file(tok_json)
    # Fall back to pretrained name if directory doesn't have tokenizer.json
    return Tokenizer.from_pretrained(tokenizer_dir)

def load_texts(path: str) -> list:
    """
    Load training examples. Each line of a .jsonl file is one example, with
    either a "text" key, or "prompt" and "completion" keys. Any other file is
    plain text, and it is one long example.
    """
    with open(path, encoding='utf-8') as f:
        if not path.endswith('.jsonl'):
            return [f.read()]
        texts = []
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if 'text' in row:
                texts.append(row['text'])
            elif 'prompt' in row and 'completion' in row:
                texts.append(row['prompt'] + row['completion'])
            else:
                raise ValueError(f"{path}, line {n}: expected \"text\", or "
                                 "\"prompt\" and \"completion\"")
        return texts

def make_sequences(tokenizer: Tokenizer, texts: list, max_len: int) -> list:
    """Tokenize, and split anything with over max_len training pairs."""
    sequences = []
    for text in texts:
        ids = tokenizer.encode(text).ids
        # Input is seq[:-1], and targets are seq[1:], so consecutive pieces
        # share one token, and every token (but the first) is a target once.
        for i in range(0, len(ids) - 1, max_len):
            sequences.append(ids[i:i + max_len + 1])
    return sequences

def main():
    parser = argparse.ArgumentParser(
        description='Fine tuning with Weed inference engine.')
    parser.add_argument('--model', required=True,
                        help='Path to .weed model file')
    parser.add_argument('--tokenizer', required=True,
                        help='HuggingFace model dir containing tokenizer.json, '
                             'or HF repo id (e.g. gpt2)')
    parser.add_argument('--data',
                        help='Training data: .jsonl with "text", or "prompt" '
                             'and "completion", on each line, or a plain text '
                             'file')
    parser.add_argument('--prompt',
                        help='Input prompt (instead of --data)')
    parser.add_argument('--completion',
                        help='Target for next tokens after input prompt')
    parser.add_argument('--output',
                        help='Path for the tuned model (default: overwrite '
                             '--model, after a backup to <model>.bak)')
    parser.add_argument('--optimizer', choices=['adam', 'sgd'], default='adam',
                        help='Optimizer (default: adam)')
    parser.add_argument('--rate', type=float, default=1e-5,
                        help='Learning rate (default: 1e-5)')
    parser.add_argument('--epochs', type=int, default=1,
                        help='Passes over the training data (default: 1)')
    parser.add_argument('--max_len', type=int, default=256,
                        help='Longest training sequence, in tokens. Longer '
                             'examples are split. (default: 256)')
    parser.add_argument('--weight_quant_bits', type=int, default=0,
                        choices=[0, 4, 8],
                        help='Quantize the tuned model to this many bits '
                             '(default: 0, for float32)')
    parser.add_argument('--seed', type=int, default=0,
                        help='Seed for the order of examples (default: 0)')
    args = parser.parse_args()

    if args.data:
        if args.prompt is not None or args.completion is not None:
            parser.error("Use either --data, or --prompt and --completion")
        texts = load_texts(args.data)
    elif args.prompt is not None and args.completion is not None:
        texts = [args.prompt + args.completion]
    else:
        parser.error("Either --data, or --prompt and --completion, is required")
    if args.epochs < 1 or args.max_len < 1:
        parser.error("--epochs and --max_len must be at least 1")

    print(f"Loading tokenizer from: {args.tokenizer}")
    tokenizer = load_tokenizer(args.tokenizer)

    sequences = make_sequences(tokenizer, texts, args.max_len)
    if not sequences:
        parser.error("The training data has no example of at least 2 tokens")
    pairs = sum(len(s) - 1 for s in sequences)
    print(f"Training data: {len(sequences)} sequences ({pairs} training pairs)")

    print(f"Loading model from: {args.model}")
    model = WeedModule(args.model)
    print("Model loaded.")
    restored = model.dequantize()
    if restored:
        print(f"Restored {restored} quantized matrices to float32, to train "
              "them.")

    rng = random.Random(args.seed)
    steps = args.epochs * len(sequences)
    step = 0
    print(f"Training for {steps} steps...")
    for epoch in range(args.epochs):
        rng.shuffle(sequences)
        total = 0.0
        for ids in sequences:
            loss = model.train_step(ids[:-1], ids[1:], args.rate, args.optimizer)
            total += loss * (len(ids) - 1)
            step += 1
            print(f"step {step}/{steps}  loss {loss:.4f}", flush=True)
        print(f"epoch {epoch + 1}/{args.epochs}  mean loss {total / pairs:.4f}")
    print("Training complete.")

    output = args.output or args.model
    if os.path.exists(output) and os.path.samefile(output, args.model):
        backup = args.model + ".bak"
        if os.path.exists(backup):
            # This is from an earlier run, so it is closer to the original.
            print(f"Keeping existing backup: {backup}")
        else:
            print(f"Backing up model to: {backup}")
            shutil.copy2(args.model, backup)

    if args.weight_quant_bits:
        # (With a new seed. The original one would round the training away.)
        model.quantize(args.weight_quant_bits)
        print(f"Quantized the tuned model to {args.weight_quant_bits} bits.")

    print(f"Saving model to: {output}")
    model.save(output)
    print("Saved.")

if __name__ == '__main__':
    main()
