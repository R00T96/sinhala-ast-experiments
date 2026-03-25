"""
H11 Step 2: Rescore H9 sampling candidates using Sinhala n-gram LM.

Loads the pre-built 5-gram model and existing H9 candidates,
scores each candidate, and selects the best by LM score.
Also tries combined Whisper log-prob + LM score.
"""

import json
import math
import os
import pickle
import re
import sys
import time
from pathlib import Path

os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding="utf-8")

import jiwer

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
H9_RESULTS = ROOT / "experiments" / "H9_sampling_rescore" / "results"
H10_RESULTS = ROOT / "experiments" / "H10_model_rescore" / "results"
LM_DIR = Path(__file__).resolve().parent.parent / "results"


def norm(t):
    t = re.sub(r'[.,!?;:"\'-]', "", t)
    return re.sub(r"\s+", " ", t).strip()


def tokenize(text):
    text = re.sub(r'[.,!?;:"\'-]', "", text)
    return text.strip().split()


class NgramLM:
    """Load and use the pre-built n-gram LM."""

    def __init__(self, model_path):
        with open(model_path, "rb") as f:
            data = pickle.load(f)
        self.counts = [data["counts"][i] for i in range(len(data["counts"]))]
        # Convert dict keys back to tuples
        for i in range(len(self.counts)):
            if self.counts[i] and isinstance(list(self.counts[i].keys())[0], list):
                self.counts[i] = {tuple(k): v for k, v in self.counts[i].items()}
        self.total_tokens = data["total_tokens"]
        self.max_order = data["max_order"]
        self.vocab_size = data["vocab_size"]
        self.backoff_weight = 0.4

    def score_token(self, context, token):
        for n in range(min(len(context) + 1, self.max_order), 0, -1):
            if n == 1:
                ngram = (token,)
                count = self.counts[0].get(ngram, 0)
                if count > 0:
                    return math.log10(count / self.total_tokens)
                else:
                    return math.log10(1.0 / (self.total_tokens + self.vocab_size))
            else:
                ctx = tuple(context[-(n - 1) :])
                ngram = ctx + (token,)
                ngram_count = self.counts[n - 1].get(ngram, 0)
                ctx_count = self.counts[n - 2].get(ctx, 0)
                if ngram_count > 0 and ctx_count > 0:
                    return math.log10(ngram_count / ctx_count)
                continue
        return math.log10(1.0 / (self.total_tokens + self.vocab_size))

    def score_sentence(self, text):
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


def load_h10_scores():
    """Load H10 model log-prob scores if available."""
    h10_file = H10_RESULTS / "h10_model_rescore.json"
    if not h10_file.exists():
        return None
    with open(h10_file, encoding="utf-8") as f:
        return json.load(f)


def main():
    print("=" * 70, flush=True)
    print("H11: N-gram LM Rescoring of Sampling Candidates", flush=True)
    print("=" * 70, flush=True)

    # Load LM
    model_path = LM_DIR / "sinhala_5gram_lm.pkl"
    if not model_path.exists():
        print(f"ERROR: LM not found at {model_path}. Run build_ngram_lm.py first.", flush=True)
        return
    print(f"Loading LM from {model_path}...", flush=True)
    lm = NgramLM(model_path)
    print(f"LM loaded: {lm.max_order}-gram, {lm.vocab_size} vocab, {lm.total_tokens} tokens", flush=True)

    # Load H9 candidates
    candidates_file = H9_RESULTS / "h9_candidates.json"
    with open(candidates_file, encoding="utf-8") as f:
        h9_data = json.load(f)
    print(f"Loaded {len(h9_data)} samples with candidates", flush=True)

    # Load H10 model scores for combined scoring
    h10_data = load_h10_scores()
    h10_scores_map = {}
    if h10_data and "results" in h10_data:
        for r in h10_data["results"]:
            idx = r["index"]
            for s in r.get("scores", []):
                h10_scores_map[(idx, s["text"])] = s.get("normed_lp", 0)
        print(f"Loaded H10 model scores for {len(h10_scores_map)} candidates", flush=True)

    t0 = time.time()
    results = []

    for sample in h9_data:
        idx = sample["index"]
        ref = sample["reference"]
        greedy = sample["greedy"]
        candidates = sample.get("candidates", [greedy])

        # Score all candidates with LM
        scored = []
        for cand in candidates:
            total_lp, per_word_lp, n_words = lm.score_sentence(cand)
            model_lp = h10_scores_map.get((idx, cand), None)
            scored.append({
                "text": cand,
                "lm_total": round(total_lp, 4),
                "lm_perword": round(per_word_lp, 4),
                "n_words": n_words,
                "model_lp": model_lp,
            })

        # Selection strategies
        best_lm_total = max(scored, key=lambda x: x["lm_total"])
        best_lm_perword = max(scored, key=lambda x: x["lm_perword"])

        # Combined: LM per-word + model normed log-prob (if available)
        best_combined = greedy
        if any(s["model_lp"] is not None for s in scored):
            # Normalize both scores to [0,1] range within this sample, then combine
            lm_scores = [s["lm_perword"] for s in scored]
            model_scores = [s["model_lp"] for s in scored if s["model_lp"] is not None]

            if model_scores and max(lm_scores) != min(lm_scores):
                lm_min, lm_max = min(lm_scores), max(lm_scores)
                m_min, m_max = min(model_scores), max(model_scores)
                m_range = m_max - m_min if m_max != m_min else 1.0

                best_score = float("-inf")
                for s in scored:
                    if s["model_lp"] is not None:
                        lm_norm = (s["lm_perword"] - lm_min) / (lm_max - lm_min)
                        m_norm = (s["model_lp"] - m_min) / m_range
                        # Weight: try different LM weights
                        combined = 0.5 * lm_norm + 0.5 * m_norm
                        if combined > best_score:
                            best_score = combined
                            best_combined = s["text"]

        results.append({
            "index": idx,
            "reference": ref,
            "greedy": greedy,
            "lm_total": best_lm_total["text"],
            "lm_perword": best_lm_perword["text"],
            "combined": best_combined,
            "num_candidates": len(candidates),
            "scores": scored,
        })

    elapsed = time.time() - t0
    print(f"\nScoring complete: {elapsed:.1f}s ({elapsed/len(results):.3f}s/sample)", flush=True)

    # Evaluate all strategies
    refs = [r["reference"] for r in results]
    refs_norm = [norm(r) for r in refs]

    strategies = {
        "Greedy": [r["greedy"] for r in results],
        "LM total score": [r["lm_total"] for r in results],
        "LM per-word score": [r["lm_perword"] for r in results],
        "Combined (LM+model)": [r["combined"] for r in results],
        "Oracle": [],
    }

    # Compute oracle
    for r in results:
        best_wer = float("inf")
        best_text = r["greedy"]
        for s in r["scores"]:
            w = jiwer.wer([r["reference"]], [s["text"]])
            if w < best_wer:
                best_wer = w
                best_text = s["text"]
        strategies["Oracle"].append(best_text)

    print("\n" + "=" * 70, flush=True)
    print("RESULTS", flush=True)
    print("=" * 70, flush=True)
    print(f"{'Strategy':<25} {'WER(raw)':>9} {'WER(norm)':>10} {'CER':>7} {'Imp':>5} {'Deg':>5}", flush=True)
    print("-" * 62, flush=True)

    summary = {}
    for name, hyps in strategies.items():
        hyps_norm = [norm(h) for h in hyps]
        wer_raw = jiwer.wer(refs, hyps) * 100
        wer_n = jiwer.wer(refs_norm, hyps_norm) * 100
        cer = jiwer.cer(refs, hyps) * 100

        greedy_hyps = [r["greedy"] for r in results]
        improved = degraded = 0
        for j in range(len(results)):
            g = jiwer.wer([refs[j]], [greedy_hyps[j]])
            s = jiwer.wer([refs[j]], [hyps[j]])
            if s < g:
                improved += 1
            elif s > g:
                degraded += 1

        marker = ""
        if name not in ("Oracle", "Greedy") and wer_n < 9.77:
            marker = " ***"
        elif name not in ("Oracle", "Greedy") and wer_n < 10.11:
            marker = " *"

        print(f"{name:<25} {wer_raw:>8.2f}% {wer_n:>9.2f}% {cer:>6.2f}% {improved:>5} {degraded:>5}{marker}", flush=True)

        summary[name] = {
            "wer_raw": round(wer_raw, 2),
            "wer_norm": round(wer_n, 2),
            "cer_raw": round(cer, 2),
            "improved": improved,
            "degraded": degraded,
        }

    # Also try different LM weights for combined scoring
    if h10_scores_map:
        print("\n--- LM Weight Sweep (combined LM + model) ---", flush=True)
        print(f"{'Weight':>8} {'WER(norm)':>10}", flush=True)
        best_weight = 0.5
        best_wer = 100.0
        for lm_weight in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            hyps = []
            for r in results:
                scored = r["scores"]
                lm_scores = [s["lm_perword"] for s in scored]
                model_scores = [s["model_lp"] for s in scored if s["model_lp"] is not None]
                if not model_scores or max(lm_scores) == min(lm_scores):
                    hyps.append(r["greedy"])
                    continue
                lm_min, lm_max = min(lm_scores), max(lm_scores)
                m_min, m_max = min(model_scores), max(model_scores)
                m_range = m_max - m_min if m_max != m_min else 1.0
                best_s = float("-inf")
                best_t = r["greedy"]
                for s in scored:
                    if s["model_lp"] is not None:
                        lm_n = (s["lm_perword"] - lm_min) / (lm_max - lm_min)
                        m_n = (s["model_lp"] - m_min) / m_range
                        c = lm_weight * lm_n + (1 - lm_weight) * m_n
                        if c > best_s:
                            best_s = c
                            best_t = s["text"]
                hyps.append(best_t)
            hyps_norm = [norm(h) for h in hyps]
            w = jiwer.wer(refs_norm, hyps_norm) * 100
            marker = " <-- best" if w < best_wer else ""
            if w < best_wer:
                best_wer = w
                best_weight = lm_weight
            print(f"  {lm_weight:>5.1f}   {w:>9.2f}%{marker}", flush=True)

        summary["best_combined_weight"] = best_weight
        summary["best_combined_wer"] = round(best_wer, 2)
        print(f"\nBest weight: {best_weight}, WER: {best_wer:.2f}%", flush=True)

    # Save
    out_file = LM_DIR / "h11_ngram_rescore.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "summary": summary,
            "scoring_time_s": round(elapsed, 1),
            "lm_info": {
                "max_order": lm.max_order,
                "vocab_size": lm.vocab_size,
                "total_tokens": lm.total_tokens,
            },
            "results": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
