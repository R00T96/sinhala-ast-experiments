"""
H11 Step 1: Download NSINA Sinhala corpus and build a pure-Python n-gram LM.

No KenLM/CMake needed. We build a simple smoothed n-gram model in Python.
For ~1000 candidate scorings, pure Python is fast enough.
"""

import json
import math
import os
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
LM_DIR = Path(__file__).resolve().parent.parent / "results"
LM_DIR.mkdir(parents=True, exist_ok=True)

MAX_ORDER = 5  # 5-gram
MIN_COUNT = 2  # prune singletons


def download_corpus():
    """Download NSINA Sinhala news corpus from HuggingFace."""
    corpus_file = DATA_DIR / "nsina_sinhala_text.txt"
    if corpus_file.exists():
        print(f"Corpus already exists: {corpus_file}", flush=True)
        return corpus_file

    print("Downloading NSINA corpus from HuggingFace...", flush=True)
    from datasets import load_dataset

    ds = load_dataset("sinhala-nlp/NSINA", split="train")
    print(f"Downloaded {len(ds)} articles", flush=True)

    # Extract text field and write one article per line
    count = 0
    with open(corpus_file, "w", encoding="utf-8") as f:
        for item in ds:
            text = item.get("content", item.get("text", ""))
            if not text or len(text.strip()) < 10:
                continue
            # Clean: collapse whitespace, strip
            text = re.sub(r"\s+", " ", text).strip()
            f.write(text + "\n")
            count += 1
            if count % 50000 == 0:
                print(f"  Written {count} articles...", flush=True)

    print(f"Saved {count} articles to {corpus_file}", flush=True)
    return corpus_file


def tokenize(text):
    """Simple whitespace tokenizer for Sinhala. Strip punctuation."""
    text = re.sub(r'[.,!?;:"\'-]', "", text)
    return text.strip().split()


def build_ngram_counts(corpus_file, max_order=MAX_ORDER):
    """Build n-gram counts from corpus."""
    print(f"\nBuilding {max_order}-gram counts...", flush=True)
    counts = [Counter() for _ in range(max_order)]  # counts[0]=unigrams, etc.
    total_tokens = 0

    with open(corpus_file, encoding="utf-8") as f:
        for line_num, line in enumerate(f):
            tokens = tokenize(line)
            if not tokens:
                continue

            # Add BOS/EOS markers
            padded = ["<s>"] * (max_order - 1) + tokens + ["</s>"]
            total_tokens += len(tokens)

            for n in range(1, max_order + 1):
                for i in range(len(padded) - n + 1):
                    ngram = tuple(padded[i : i + n])
                    counts[n - 1][ngram] += 1

            if (line_num + 1) % 100000 == 0:
                print(
                    f"  Processed {line_num+1} lines, {total_tokens} tokens",
                    flush=True,
                )

    print(f"Total tokens: {total_tokens}", flush=True)
    for n in range(max_order):
        original = len(counts[n])
        if n > 0:  # prune higher-order n-grams with count < MIN_COUNT
            counts[n] = Counter(
                {k: v for k, v in counts[n].items() if v >= MIN_COUNT}
            )
        print(
            f"  {n+1}-grams: {original} total, {len(counts[n])} after pruning",
            flush=True,
        )

    return counts, total_tokens


class NgramLM:
    """Simple smoothed n-gram language model with stupid backoff."""

    def __init__(self, counts, total_tokens, max_order=MAX_ORDER):
        self.counts = counts
        self.total_tokens = total_tokens
        self.max_order = max_order
        self.vocab_size = len(counts[0])
        self.backoff_weight = 0.4  # stupid backoff weight

    def score_token(self, context, token):
        """Score a single token given context. Returns log10 probability."""
        for n in range(min(len(context) + 1, self.max_order), 0, -1):
            if n == 1:
                ngram = (token,)
                count = self.counts[0].get(ngram, 0)
                if count > 0:
                    return math.log10(count / self.total_tokens)
                else:
                    # Unknown word — uniform over vocab
                    return math.log10(1.0 / (self.total_tokens + self.vocab_size))
            else:
                ctx = tuple(context[-(n - 1) :])
                ngram = ctx + (token,)
                ngram_count = self.counts[n - 1].get(ngram, 0)
                ctx_count = self.counts[n - 2].get(ctx, 0)
                if ngram_count > 0 and ctx_count > 0:
                    return math.log10(ngram_count / ctx_count)
                # Back off
                continue

        # Fallback
        return math.log10(1.0 / (self.total_tokens + self.vocab_size))

    def score_sentence(self, text):
        """Score a sentence. Returns (total_log_prob, per_word_log_prob, num_words)."""
        tokens = tokenize(text)
        if not tokens:
            return float("-inf"), float("-inf"), 0

        context = ["<s>"] * (self.max_order - 1)
        total_lp = 0.0

        for token in tokens + ["</s>"]:
            lp = self.score_token(context, token)
            total_lp += lp
            context.append(token)

        num_words = len(tokens)
        per_word = total_lp / num_words if num_words > 0 else float("-inf")
        return total_lp, per_word, num_words

    def perplexity(self, text):
        """Compute perplexity of a sentence."""
        total_lp, _, num_words = self.score_sentence(text)
        if num_words == 0:
            return float("inf")
        return 10 ** (-total_lp / num_words)


def main():
    print("=" * 70, flush=True)
    print("H11: Build Sinhala N-gram Language Model", flush=True)
    print("=" * 70, flush=True)

    t0 = time.time()

    # Step 1: Download corpus
    corpus_file = download_corpus()

    # Step 2: Build n-gram counts
    counts, total_tokens = build_ngram_counts(corpus_file)

    # Step 3: Create LM
    lm = NgramLM(counts, total_tokens)

    # Step 4: Quick sanity check
    print("\nSanity check — scoring test sentences:", flush=True)
    test_sentences = [
        "ශ්‍රී ලංකාව",  # Sri Lanka
        "මම ගෙදර යනවා",  # I'm going home
        "asdfghjkl",  # garbage
    ]
    for sent in test_sentences:
        total, per_word, n = lm.score_sentence(sent)
        ppl = lm.perplexity(sent)
        print(
            f"  '{sent}': total={total:.2f}, per_word={per_word:.2f}, ppl={ppl:.1f}",
            flush=True,
        )

    # Step 5: Save model
    model_file = LM_DIR / "sinhala_5gram_lm.pkl"
    with open(model_file, "wb") as f:
        pickle.dump(
            {
                "counts": [dict(c) for c in counts],
                "total_tokens": total_tokens,
                "max_order": MAX_ORDER,
                "vocab_size": lm.vocab_size,
            },
            f,
        )

    model_size_mb = model_file.stat().st_size / 1e6
    elapsed = time.time() - t0
    print(f"\nModel saved to {model_file} ({model_size_mb:.1f} MB)", flush=True)
    print(f"Total time: {elapsed:.0f}s", flush=True)


if __name__ == "__main__":
    main()
