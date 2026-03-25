"""
Analyze the error patterns in the 13.5% WER Whisper-Sinhala output.
What types of errors remain? What's "polluting" the parameter space?
"""

import json
import os
from pathlib import Path
from collections import Counter

os.environ["PYTHONIOENCODING"] = "utf-8"

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
PREDICTIONS_FILE = RESULTS_DIR / "whisper_predictions.json"


def analyze_errors():
    with open(PREDICTIONS_FILE, encoding="utf-8") as f:
        predictions = json.load(f)

    import jiwer

    total = len(predictions)
    perfect = 0
    has_error = 0
    error_types = Counter()
    error_examples = []

    for p in predictions:
        ref = p["reference"]
        hyp = p["whisper_hyp"]

        if ref == hyp:
            perfect += 1
            continue

        has_error += 1

        # Compute per-sample WER
        wer = jiwer.wer([ref], [hyp])

        # Classify error types
        ref_words = ref.split()
        hyp_words = hyp.split()

        # Check for punctuation-only differences
        ref_stripped = ref.replace(".", "").replace(",", "").replace("?", "").replace("!", "").strip()
        hyp_stripped = hyp.replace(".", "").replace(",", "").replace("?", "").replace("!", "").strip()
        if ref_stripped == hyp_stripped:
            error_types["punctuation_only"] += 1
            error_examples.append({"type": "punctuation", "ref": ref, "hyp": hyp, "wer": round(wer*100, 1)})
            continue

        # Check for spacing differences
        if ref.replace(" ", "") == hyp.replace(" ", ""):
            error_types["spacing_only"] += 1
            error_examples.append({"type": "spacing", "ref": ref, "hyp": hyp, "wer": round(wer*100, 1)})
            continue

        # Check for single-character differences (likely vowel marks)
        import jiwer
        cer = jiwer.cer([ref], [hyp])
        if cer < 0.05:  # Less than 5% CER
            error_types["minor_char_error"] += 1
            error_examples.append({"type": "minor_char", "ref": ref, "hyp": hyp, "cer": round(cer*100, 1), "wer": round(wer*100, 1)})
            continue

        # Check for English/code-switch issues
        has_english_ref = any(c.isascii() and c.isalpha() for c in ref)
        has_english_hyp = any(c.isascii() and c.isalpha() for c in hyp)
        if has_english_ref or has_english_hyp:
            error_types["english_codeswitching"] += 1
            error_examples.append({"type": "english", "ref": ref, "hyp": hyp, "wer": round(wer*100, 1)})
            continue

        # Moderate errors
        if cer < 0.15:
            error_types["moderate_error"] += 1
        else:
            error_types["severe_error"] += 1

        error_examples.append({"type": "other", "ref": ref, "hyp": hyp, "cer": round(cer*100, 1), "wer": round(wer*100, 1)})

    # Summary
    print(f"Total samples: {total}")
    print(f"Perfect matches: {perfect} ({perfect/total*100:.1f}%)")
    print(f"Has errors: {has_error} ({has_error/total*100:.1f}%)")
    print(f"\nError type breakdown:")
    for etype, count in error_types.most_common():
        print(f"  {etype}: {count} ({count/has_error*100:.1f}% of errors)")

    print(f"\nExamples by type:")
    shown = Counter()
    for ex in error_examples:
        if shown[ex["type"]] < 3:
            print(f"\n  [{ex['type']}] WER={ex.get('wer', '?')}%")
            print(f"    REF: {ex['ref']}")
            print(f"    HYP: {ex['hyp']}")
            shown[ex["type"]] += 1

    # Save analysis
    analysis = {
        "total_samples": total,
        "perfect_matches": perfect,
        "perfect_pct": round(perfect/total*100, 1),
        "error_samples": has_error,
        "error_types": dict(error_types.most_common()),
        "examples": error_examples[:30],
    }
    out = RESULTS_DIR / "error_analysis.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    analyze_errors()
