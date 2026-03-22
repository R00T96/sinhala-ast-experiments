"""
H7b: LLM-based ASR Error Correction — Minimal Intervention Prompt

V1 failed because the LLM over-corrected: it rewrote colloquial Sinhala into formal,
translated English to Sinhala, and expanded abbreviations. WER went from 13.56% to 22.64%.

V2 uses a much more constrained prompt: ONLY fix character-level ASR errors.
"""

import json
import os
import time
from pathlib import Path

os.environ["PYTHONIOENCODING"] = "utf-8"

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_FILE = RESULTS_DIR / "whisper_predictions.json"
CORRECTED_FILE = RESULTS_DIR / "llm_corrected_v2.json"
FINAL_RESULTS_FILE = RESULTS_DIR / "h7b_llm_correction_v2.json"


SYSTEM_PROMPT = """You correct speech recognition errors in Sinhala text. You receive ASR output that may have minor character errors.

STRICT RULES — follow these exactly:
1. ONLY fix obvious character-level errors (wrong but similar-looking/sounding Sinhala characters)
2. NEVER add, remove, or rewrite words
3. NEVER change informal/colloquial forms to formal Sinhala
4. NEVER translate English words to Sinhala — keep English as-is
5. NEVER expand abbreviations or short forms
6. NEVER add or remove punctuation
7. NEVER change the sentence structure or meaning
8. If you're unsure whether something is an error, leave it unchanged
9. Output ONLY the text, nothing else

Examples of what to fix:
- සුරු → සුළු (similar-sounding character swap)
- ස්ට්‍යෂන් → ස්ටේෂන් (ASR garbled a common loanword)

Examples of what NOT to fix:
- සහෝ → DO NOT change to සහෝදරයා (that's rewriting, not correcting)
- සිරිලකට → DO NOT change to සිරිලංකාවට (that's formalization)
- "sinhala hindu new year" → DO NOT translate to Sinhala
- Missing period at end → DO NOT add it"""


def load_predictions():
    with open(PREDICTIONS_FILE, encoding="utf-8") as f:
        return json.load(f)


def run_correction(predictions):
    if CORRECTED_FILE.exists():
        print(f"V2 corrections already exist at {CORRECTED_FILE}, loading...")
        with open(CORRECTED_FILE, encoding="utf-8") as f:
            return json.load(f)

    import anthropic
    client = anthropic.Anthropic()

    corrected = []
    api_times = []
    tokens_used = 0

    for i, pred in enumerate(predictions):
        hyp = pred["whisper_hyp"]

        if not hyp or pred.get("error"):
            corrected.append({
                **pred,
                "llm_corrected": hyp,
                "llm_time_s": 0,
                "changed": False,
            })
            continue

        t1 = time.time()
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=256,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": f"Fix ASR errors only: {hyp}"}],
            )
            corrected_text = response.content[0].text.strip()

            # Strip any prefix the model might add
            for prefix in ["Fix ASR errors only: ", "Fixed: ", "Corrected: "]:
                if corrected_text.startswith(prefix):
                    corrected_text = corrected_text[len(prefix):]

            elapsed = time.time() - t1
            api_times.append(elapsed)
            tokens_used += response.usage.input_tokens + response.usage.output_tokens

            corrected.append({
                **pred,
                "llm_corrected": corrected_text,
                "llm_time_s": round(elapsed, 3),
                "changed": corrected_text != hyp,
            })

        except Exception as e:
            elapsed = time.time() - t1
            print(f"  API ERROR sample {i}: {e}")
            corrected.append({
                **pred,
                "llm_corrected": hyp,
                "llm_time_s": round(elapsed, 3),
                "changed": False,
                "api_error": str(e),
            })

        if (i + 1) % 25 == 0:
            avg_t = sum(api_times) / len(api_times) if api_times else 0
            print(f"  [{i+1}/{len(predictions)}] avg {avg_t:.2f}s/call, {tokens_used} tokens")

        if len(api_times) > 0 and api_times[-1] < 0.5:
            time.sleep(0.5)

    with open(CORRECTED_FILE, "w", encoding="utf-8") as f:
        json.dump(corrected, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {len(corrected)} corrections to {CORRECTED_FILE}")
    print(f"Total API tokens: {tokens_used}")

    return corrected


def evaluate(corrected):
    import jiwer

    refs = [c["reference"] for c in corrected if not c.get("error")]
    hyps_before = [c["whisper_hyp"] for c in corrected if not c.get("error")]
    hyps_after = [c["llm_corrected"] for c in corrected if not c.get("error")]

    wer_before = jiwer.wer(refs, hyps_before) * 100
    cer_before = jiwer.cer(refs, hyps_before) * 100
    wer_after = jiwer.wer(refs, hyps_after) * 100
    cer_after = jiwer.cer(refs, hyps_after) * 100

    n_changed = sum(1 for c in corrected if c.get("changed"))
    n_total = len([c for c in corrected if not c.get("error")])

    improved = degraded = unchanged_correct = unchanged_wrong = 0
    improved_examples = []
    degraded_examples = []

    for c in corrected:
        if c.get("error"):
            continue
        ref = c["reference"]
        before = c["whisper_hyp"]
        after = c["llm_corrected"]

        wer_b = jiwer.wer([ref], [before])
        wer_a = jiwer.wer([ref], [after])

        if wer_a < wer_b:
            improved += 1
            if len(improved_examples) < 10:
                improved_examples.append({"ref": ref, "whisper": before, "corrected": after})
        elif wer_a > wer_b:
            degraded += 1
            if len(degraded_examples) < 10:
                degraded_examples.append({"ref": ref, "whisper": before, "corrected": after})
        elif wer_b == 0:
            unchanged_correct += 1
        else:
            unchanged_wrong += 1

    results = {
        "hypothesis": "H7b",
        "method": "LLM error correction v2 — minimal intervention prompt",
        "llm_model": "claude-sonnet-4-20250514",
        "asr_model": "Lingalingeswaran/whisper-small-sinhala_v3",
        "num_samples": n_total,
        "before_correction": {"wer": round(wer_before, 2), "cer": round(cer_before, 2)},
        "after_correction": {"wer": round(wer_after, 2), "cer": round(cer_after, 2)},
        "improvement": {
            "wer_delta": round(wer_before - wer_after, 2),
            "cer_delta": round(cer_before - cer_after, 2),
            "wer_relative_pct": round((wer_before - wer_after) / wer_before * 100, 1) if wer_before > 0 else 0,
        },
        "per_sample": {
            "improved": improved,
            "degraded": degraded,
            "unchanged_correct": unchanged_correct,
            "unchanged_wrong": unchanged_wrong,
        },
        "samples_changed_by_llm": n_changed,
        "improved_examples": improved_examples,
        "degraded_examples": degraded_examples,
        "v1_comparison": {
            "v1_wer_after": 22.64,
            "v2_wer_after": round(wer_after, 2),
            "v1_degraded": 65,
            "v2_degraded": degraded,
        },
    }

    with open(FINAL_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"H7b RESULTS: LLM Error Correction v2 (minimal intervention)")
    print(f"{'='*60}")
    print(f"  Samples: {n_total}")
    print(f"  WER:  {wer_before:.2f}% → {wer_after:.2f}% (delta: {wer_before - wer_after:+.2f}%)")
    print(f"  CER:  {cer_before:.2f}% → {cer_after:.2f}% (delta: {cer_before - cer_after:+.2f}%)")
    print(f"  Relative WER improvement: {results['improvement']['wer_relative_pct']}%")
    print(f"  Samples changed: {n_changed}/{n_total}")
    print(f"  Per-sample: {improved} improved, {degraded} degraded, {unchanged_correct} correct, {unchanged_wrong} unchanged wrong")
    print(f"\n  vs V1: WER {22.64}% → {wer_after:.2f}%  |  degraded {65} → {degraded}")
    print(f"\nResults saved to {FINAL_RESULTS_FILE}")

    return results


def main():
    print("=" * 60)
    print("H7b: LLM Error Correction v2 — Minimal Intervention")
    print("=" * 60)

    print("\nLoading Whisper predictions (from Phase 1)...")
    predictions = load_predictions()
    print(f"Loaded {len(predictions)} predictions")

    print("\n--- Claude API Correction (v2 prompt) ---")
    corrected = run_correction(predictions)

    print("\n--- Evaluation ---")
    results = evaluate(corrected)

    return results


if __name__ == "__main__":
    main()
