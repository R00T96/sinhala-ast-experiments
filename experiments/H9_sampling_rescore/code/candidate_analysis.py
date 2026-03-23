"""
H9 Follow-up: Analyze candidate selection strategies.

Test multiple heuristic selectors on existing H9 candidates
without any GPU or API calls. Pure Python analysis.

Strategies:
1. Greedy (baseline)
2. Shortest candidate
3. Longest candidate
4. Median-length candidate
5. Most similar to greedy (lowest edit distance)
6. LLM rescore (from H9)
7. Oracle (best possible)
"""

import json
import os
import re
import sys
from pathlib import Path

import jiwer

os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding="utf-8")

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def edit_distance(a, b):
    """Simple Levenshtein edit distance."""
    if len(a) < len(b):
        return edit_distance(b, a)
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (ca != cb)))
        prev = curr
    return prev[len(b)]


def norm(t):
    """Text normalization: strip punctuation + collapse whitespace."""
    t = re.sub(r'[.,!?;:"\'-]', '', t)
    return re.sub(r'\s+', ' ', t).strip()


def select_shortest(candidates, greedy):
    return min(candidates, key=len)


def select_longest(candidates, greedy):
    return max(candidates, key=len)


def select_median_length(candidates, greedy):
    sorted_by_len = sorted(candidates, key=len)
    return sorted_by_len[len(sorted_by_len) // 2]


def select_closest_to_greedy(candidates, greedy):
    if len(candidates) == 1:
        return candidates[0]
    # Pick the non-greedy candidate closest to greedy (if only greedy, return it)
    return min(candidates, key=lambda c: (edit_distance(c, greedy), c != greedy))


def select_farthest_from_greedy(candidates, greedy):
    return max(candidates, key=lambda c: edit_distance(c, greedy))


def select_most_common_chars(candidates, greedy):
    """Pick candidate whose character distribution is most 'average'."""
    if len(candidates) == 1:
        return candidates[0]
    # Build average character frequency across all candidates
    from collections import Counter
    all_chars = Counter()
    for c in candidates:
        all_chars.update(c)
    # Score each candidate by overlap with overall distribution
    def score(text):
        tc = Counter(text)
        return sum(min(tc[ch], all_chars[ch]) for ch in tc)
    return max(candidates, key=score)


def main():
    # Load H9 candidates
    cand_file = RESULTS_DIR / "h9_candidates.json"
    with open(cand_file, encoding="utf-8") as f:
        candidates = json.load(f)

    # Load H9 rescore results (for LLM selections)
    rescore_file = RESULTS_DIR / "h9_sampling_rescore.json"
    with open(rescore_file, encoding="utf-8") as f:
        rescore_data = json.load(f)
    llm_selections = {r["index"]: r["selected"] for r in rescore_data["results"]}

    strategies = {
        "Greedy": lambda cands, g: g,
        "Shortest": select_shortest,
        "Longest": select_longest,
        "Median length": select_median_length,
        "Closest to greedy": select_closest_to_greedy,
        "Farthest from greedy": select_farthest_from_greedy,
        "Common chars": select_most_common_chars,
        "LLM rescore (H9)": lambda cands, g: llm_selections.get(candidates.index(item), g),
        "Oracle": None,  # special
    }

    refs = [item["reference"] for item in candidates]
    refs_norm = [norm(r) for r in refs]

    print("=" * 80, flush=True)
    print("CANDIDATE SELECTION STRATEGY ANALYSIS", flush=True)
    print(f"Total samples: {len(candidates)}", flush=True)
    multi = [c for c in candidates if c["num_unique"] > 1]
    print(f"Multi-candidate: {len(multi)}, Single: {len(candidates) - len(multi)}", flush=True)
    print("=" * 80, flush=True)

    results = {}

    for name, selector in strategies.items():
        hyps = []
        for item in candidates:
            cands = item["candidates"]
            greedy = item["greedy"]
            ref = item["reference"]

            if name == "Oracle":
                best = min(cands, key=lambda c: jiwer.wer([ref], [c]))
                hyps.append(best)
            elif name == "LLM rescore (H9)":
                hyps.append(llm_selections.get(item["index"], greedy))
            else:
                hyps.append(selector(cands, greedy))

        hyps_norm = [norm(h) for h in hyps]
        wer_raw = jiwer.wer(refs, hyps) * 100
        wer_n = jiwer.wer(refs_norm, hyps_norm) * 100
        cer_raw = jiwer.cer(refs, hyps) * 100

        # Per-sample comparison vs greedy
        greedy_hyps = [item["greedy"] for item in candidates]
        improved = degraded = same = 0
        for i, item in enumerate(candidates):
            g_wer = jiwer.wer([refs[i]], [greedy_hyps[i]])
            s_wer = jiwer.wer([refs[i]], [hyps[i]])
            if s_wer < g_wer:
                improved += 1
            elif s_wer > g_wer:
                degraded += 1
            else:
                same += 1

        results[name] = {
            "wer_raw": round(wer_raw, 2),
            "wer_norm": round(wer_n, 2),
            "cer_raw": round(cer_raw, 2),
            "improved": improved,
            "degraded": degraded,
            "same": same,
        }

    # Print results table
    print(f"\n{'Strategy':<25} {'WER(raw)':>9} {'WER(norm)':>10} {'CER':>7} {'Imp':>5} {'Deg':>5} {'Same':>5}", flush=True)
    print("-" * 72, flush=True)
    for name, r in results.items():
        marker = ""
        if r["wer_raw"] < results["Greedy"]["wer_raw"] and name != "Oracle":
            marker = " *"
        print(f"{name:<25} {r['wer_raw']:>8.2f}% {r['wer_norm']:>9.2f}% {r['cer_raw']:>6.2f}% {r['improved']:>5} {r['degraded']:>5} {r['same']:>5}{marker}", flush=True)

    print(f"\n* = beats greedy", flush=True)

    # Save
    out_file = RESULTS_DIR / "h9_selection_analysis.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
