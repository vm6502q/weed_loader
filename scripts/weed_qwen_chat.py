#!/usr/bin/env python3
"""
weed_qwen_chat.py — Minimal Qwen text generation using Weed inference.

(C) Daniel Strano and the Qrack contributors 2026.

This file was produced almost in its entirety, verbatim, by (Anthropic) Claude.

Use of this source code is governed by an MIT-style license that can be
found in the LICENSE file or at https://opensource.org/licenses/MIT.

Usage:
    python3 weed_qwen_chat.py --model <path_to.weed> --tokenizer <hf_model_dir>
    python3 weed_qwen_chat.py --model qwen.weed --tokenizer ./Qwen2-0.5B --prompt "Hello"
    python3 weed_qwen_chat.py --model qwen3.weed --tokenizer ./Qwen3-1.7B --chat --no_think --prompt "Why is the sky blue?"
"""

import argparse
import random
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# Tokenizer — uses HuggingFace tokenizers (no PyTorch required)
# ---------------------------------------------------------------------------
try:
    from tokenizers import Tokenizer
except ImportError:
    print("Missing dependency: pip install tokenizers")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Weed imports
# ---------------------------------------------------------------------------
try:
    from weed_loader.weed_module import WeedModule
    from weed_loader.weed_tensor import WeedTensor
    from weed_loader.dtype import DType
except ImportError:
    print("weed_loader not found. Ensure it is installed or on PYTHONPATH.")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------
def top_p_sample(logits: np.ndarray, top_p: float = 0.9,
                 temperature: float = 1.0) -> int:
    """Nucleus (top-p) sampling."""
    scaled = logits / temperature
    probs = np.exp(scaled - scaled.max())
    probs /= probs.sum()
    # Sorting the whole vocabulary would be slow. The likely tokens are nearly
    # always enough.
    order = np.flatnonzero(probs >= 1e-4 * probs.max())
    if probs[order].sum() < top_p:
        order = np.arange(len(probs))
    order = order[np.argsort(-probs[order])]
    cumulative = np.cumsum(probs[order])
    # The fewest tokens that add up to at least top_p
    n = min(int(np.searchsorted(cumulative, top_p)) + 1, len(order))
    r = random.random() * cumulative[n - 1]
    return int(order[min(int(np.searchsorted(cumulative[:n], r)), n - 1)])


def greedy(logits: np.ndarray) -> int:
    return int(np.argmax(logits))


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def last_position_logits(result) -> np.ndarray:
    """
    Logits for the last sequence position of a model output.

    result.data is flat and column-major; result.shape gives the layout:
    [1, seq_len, vocab_size], [seq_len, vocab_size] or [vocab_size].
    """
    shape = list(result.shape)
    if len(shape) not in (1, 2, 3):
        raise RuntimeError(f"Unexpected output shape: {shape}")
    seq_len = shape[-2] if len(shape) > 1 else 1

    # logit[0, t, v] = data[t + v * seq_len]
    return np.asarray(result.data)[seq_len - 1:seq_len * shape[-1]:seq_len]


# Prompts are passed in pieces of this many tokens, since the output of a pass
# has (vocabulary size) values for every one of its tokens.
PROMPT_CHUNK = 64


def generate(model: WeedModule,
             input_ids: list[int],
             max_new_tokens: int = 100,
             temperature: float = 1.0,
             top_p: float = 0.9,
             greedy_decode: bool = False,
             eos_token_ids: list[int] = (),
             on_token=None) -> list[int]:
    """
    Autoregressive generation loop for Qwen models.

    Qwen uses multiple EOS token IDs — both the base EOS and the
    end-of-turn token should stop generation. (See get_eos_token_ids().)

    on_token is an optional function to call with the list of new tokens, after
    each one. Timings are printed at the end.
    """
    tokens = list(input_ids)

    # Start from an empty KV cache, with room for the prompt and everything
    # that will be generated.
    model.reset_kv_cache()
    model.set_max_kv_seq_len(len(input_ids) + max_new_tokens)

    start = time.perf_counter()
    times = []
    try:
        # First, the prompt. Its predictions are only needed after the last
        # token, so the others aren't copied to Python.
        for i in range(0, len(input_ids) - 1, PROMPT_CHUNK):
            chunk = list(input_ids[i:min(i + PROMPT_CHUNK,
                                         len(input_ids) - 1)])
            model.forward(WeedTensor(data=chunk, shape=[len(chunk)],
                                     stride=[1], dtype=DType.INT, offset=0),
                          fetch=False)

        # After that, the KV cache holds every earlier token, so each pass is
        # given only the one new token. (Passing earlier tokens again would
        # append them to the cache a second time.)
        next_input = [input_ids[-1]]
        for _ in range(max_new_tokens):
            t = WeedTensor(data=next_input, shape=[len(next_input)],
                           stride=[1], dtype=DType.INT, offset=0)
            logits = last_position_logits(model.forward(t, as_list=False))

            if greedy_decode or temperature == 0.0:
                next_token = greedy(logits)
            else:
                next_token = top_p_sample(logits, top_p=top_p,
                                          temperature=temperature)

            tokens.append(next_token)
            times.append(time.perf_counter() - start)
            if on_token:
                on_token(tokens[len(input_ids):])

            if next_token in eos_token_ids:
                break

            next_input = [next_token]
    finally:
        model.reset_kv_cache()  # always reset, even on exception

    if times:
        line = (f"\n[{len(input_ids)} prompt tokens and the first new token: "
                f"{times[0]:.2f} s")
        if len(times) > 1:
            each = (times[-1] - times[0]) / (len(times) - 1)
            line += (f"; then {each:.3f} s for each token, or "
                     f"{1 / each:.1f} tokens/s")
        print(line + "]")

    return tokens[len(input_ids):]  # return only newly generated tokens


# ---------------------------------------------------------------------------
# Tokenizer loader
# ---------------------------------------------------------------------------
def load_tokenizer(tokenizer_dir: str) -> Tokenizer:
    """Load Qwen tokenizer from a HuggingFace model directory."""
    import os
    tok_json = os.path.join(tokenizer_dir, 'tokenizer.json')
    if os.path.exists(tok_json):
        return Tokenizer.from_file(tok_json)
    return Tokenizer.from_pretrained(tokenizer_dir)


def find_tokenizer_dir(tokenizer_dir: str) -> str:
    """Qwen4 repositories have their tokenizer.json in a subdirectory."""
    import os
    compat = os.path.join(tokenizer_dir, 'tokenizer-compat')
    if (os.path.exists(os.path.join(compat, 'tokenizer.json')) and
            not os.path.exists(os.path.join(tokenizer_dir, 'tokenizer.json'))):
        return compat
    return tokenizer_dir


def get_eos_token_ids(tokenizer: Tokenizer) -> list[int]:
    """The end of a turn, and the end of a text (these ids vary by family)"""
    ids = [tokenizer.token_to_id(t) for t in ('<|im_end|>', '<|endoftext|>')]
    return [i for i in ids if i is not None]


def load_chat_template(tokenizer_dir: str) -> str:
    import os
    import json
    path = os.path.join(tokenizer_dir, 'chat_template.jinja')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            return f.read()
    path = os.path.join(tokenizer_dir, 'tokenizer_config.json')
    if not os.path.exists(path):
        return ''
    with open(path, encoding='utf-8') as f:
        return json.load(f).get('chat_template') or ''


def chat_format(template: str, no_think: bool) -> tuple[str, str]:
    """
    What the model's chat template puts before the first message, and at the
    start of an answer
    """
    if 'Reasoning effort is set to' in template:
        # Qwen4
        effort = 'off' if no_think else 'high'
        return (f"<|im_start|>system\nReasoning effort is set to {effort}."
                "<|im_end|>\n",
                "<think></think>" if no_think else "<think>")
    # (An empty thinking section is how Qwen's own templates turn it off.)
    if no_think:
        return "", "<think>\n\n</think>\n\n"
    # Since Qwen3.5, the template starts the "thinking" section of an answer.
    # (Qwen3 starts it by itself.)
    return "", "<think>\n" if "{{- '<think>\\n' }}" in template else ""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Qwen text generation with Weed inference engine.')
    parser.add_argument('--model', required=True,
                        help='Path to .weed model file')
    parser.add_argument('--tokenizer', required=True,
                        help='HuggingFace model dir containing tokenizer.json')
    parser.add_argument('--prompt', default=None,
                        help='Input prompt (default: "Hello")')
    parser.add_argument('--max_new_tokens', type=int, default=64)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--top_p', type=float, default=0.9)
    parser.add_argument('--greedy', action='store_true',
                        help='Use greedy decoding instead of sampling')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--chat', action='store_true',
                        help='Wrap prompt in Qwen chat template (<|im_start|> etc.)')
    parser.add_argument('--no_think', action='store_true',
                        help='With --chat, for Qwen3 and later: answer directly, without '
                             'a "thinking" section first')
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    tokenizer_dir = find_tokenizer_dir(args.tokenizer)
    print(f"Loading tokenizer from: {tokenizer_dir}")
    tokenizer = load_tokenizer(tokenizer_dir)
    eos_token_ids = get_eos_token_ids(tokenizer)
    chat_start, answer_start = chat_format(load_chat_template(tokenizer_dir),
                                           args.no_think)

    print(f"Loading model from: {args.model}")
    model = WeedModule(args.model)
    print("Model loaded.")

    def format_prompt(text: str, chat: bool) -> str:
        """Optionally wrap in Qwen chat template."""
        if not chat:
            return text
        return (f"{chat_start}"
                f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                f"<|im_start|>user\n{text}<|im_end|>\n"
                f"<|im_start|>assistant\n{answer_start}")

    interactive = args.prompt is None
    prompt = format_prompt('Hello' if interactive else args.prompt, args.chat)
    encoding = tokenizer.encode(prompt)
    input_ids = encoding.ids
    print(f"Prompt ({len(input_ids)} tokens): {prompt!r}")
    print()

    def stream(new_tokens: list[int], state={}):
        """Print the text that the newest token adds."""
        if len(new_tokens) == 1:
            state['shown'] = 0
        text = tokenizer.decode(new_tokens)
        # (A character can take several tokens. It is a "\ufffd" until then.)
        if not text.endswith('\ufffd'):
            print(text[state['shown']:], end='', flush=True)
            state['shown'] = len(text)

    print("=" * 60)
    new_tokens = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        greedy_decode=args.greedy,
        eos_token_ids=eos_token_ids,
        on_token=stream,
    )
    print("=" * 60)
    print(f"\n({len(new_tokens)} new tokens generated)")

    # Interactive mode if no prompt was specified on CLI
    if interactive:
        print("\nEntering interactive mode. Ctrl+C to exit.\n")
        while True:
            try:
                user_input = input("You: ")
            except (KeyboardInterrupt, EOFError):
                break
            if not user_input.strip():
                continue
            p = format_prompt(user_input, args.chat)
            enc = tokenizer.encode(p)
            print("Qwen: ", end='')
            generate(
                model=model,
                input_ids=enc.ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                greedy_decode=args.greedy,
                eos_token_ids=eos_token_ids,
                on_token=stream,
            )
            print()


if __name__ == '__main__':
    main()
