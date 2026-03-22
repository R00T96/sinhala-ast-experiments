"""
H7c: LLM-based ASR Error Correction — Two-Pass "Non-Word Detection" Strategy

v1 failed (22.64% WER): general correction prompt over-corrected everything
v2 failed (19.08% WER): minimal intervention still changed valid forms
v3 approach: TWO-PASS strategy
  Pass 1: Ask LLM to identify words that are NOT real Sinhala words (ASR gibberish)
  Pass 2: Only fix those specific words, leave everything else untouched

This targets the "non-word" errors (which v2 successfully fixed) while avoiding
the "ambiguous zone" (valid Sinhala that differs from reference).
"""

import json
import os
import re
import time
from pathlib import Path

os.environ["PYTHONIOENCODING"] = "utf-8"

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_FILE = RESULTS_DIR / "whisper_predictions.json"
CORRECTED_FILE = RESULTS_DIR / "llm_corrected_v3.json"
FINAL_RESULTS_FILE = RESULTS_DIR / "h7c_llm_correction_v3.json"


DETECT_PROMPT = """You are a Sinhala language expert. Analyze this speech recognition output and identify words that are NOT real Sinhala words — they look like ASR errors (garbled characters, impossible character combinations, misspellings that produce non-existent words).

IMPORTANT RULES:
- ONLY flag words that are clearly NOT real Sinhala words
- Do NOT flag colloquial, informal, or dialectal forms — these ARE real words
- Do NOT flag English words — they may be intentional code-switching
- Do NOT flag words with minor spelling variations (both forms may be valid)
- If no words look like ASR errors, respond with: NONE

For each flagged word, suggest a correction. Format your response as:
WORD: [original] -> [correction]

If no errors found:
NONE"""


def load_predictions():
    with open(PREDICTIONS_FILE, encoding="utf-8") as f:
        return json.load(f)


def parse_corrections(response_text, original_text):
    """Parse LLM response to extract word-level corrections."""
    if "NONE" in response_text.strip().upper()[:10]:
        return original_text, False, []

    corrections = []
    lines = response_text.strip().split("\n")
    result = original_text

    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Match patterns like "WORD: X -> Y" or "X -> Y" or "X → Y"
        match = re.search(r'(?:WORD:\s*)?(.+?)\s*(?:->|→)\s*(.+)', line)
        if match:
            old_word = match.group(1).strip().strip('"\'')
            new_word = match.group(2).strip().strip('"\'')
            if old_word and new_word and old_word in result:
                result = result.replace(old_word, new_word, 1)
                corrections.append({"old": old_word, "new": new_word})

    changed = result != original_text
    return result, changed, corrections


def run_correction(predictions):
    if CORRECTED_FILE.exists():
        print(f"V3 corrections exist at {CORRECTED_FILE}, loading...")
        with open(CORRECTED_FILE, encoding="utf-8") as f:
            return json.load(f)

    import anthropic
    client = anthropic.Anthropic()

    corrected = []
    api_times = []
    tokens_used = 0
    total_corrections = 0

    for i, pred in enumerate(predictions):
        hyp = pred["whisper_hyp"]

        if not hyp or pred.get("error"):
            corrected.append({
                **pred,
                "llm_corrected": hyp,
                "llm_time_s": 0,
                "changed": False,
                "corrections": [],
            })
            continue

        t1 = time.time()
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=256,
                system=DETECT_PROMPT,
                messages=[{"role": "user", "content": hyp}],
            )
            llm_response = response.content[0].text.strip()
            elapsed = time.time() - t1
            api_times.append(elapsed)
            tokens_used += response.usage.input_tokens + response.usage.output_tokens

            corrected_text, changed, corrections = parse_corrections(llm_response, hyp)
            total_corrections += len(corrections)

            corrected.append({
                **pred,
                "llm_corrected": corrected_text,
                "llm_time_s": round(elapsed, 3),
                "changed": changed,
                "corrections": corrections,
                "llm_raw_response": llm_response,
            })

        except Exception as e:
            elapsed = time.time() - t1
            print(f"  API ERROR sample {i}: {e}", flush=True)
            corrected.append({
                **pred,
                "llm_corrected": hyp,
                "llm_time_s": round(elapsed, 3),
                "changed": False,
                "corrections": [],
                "api_error": str(e),
            })

        if (i + 1) % 25 == 0:
            avg_t = sum(api_times) / len(api_times) if api_times else 0
            n_changed = sum(1 for c in corrected if c.get("changed"))
            print(f"  [{i+1}/{len(predictions)}] avg {avg_t:.2f}s/call, {tokens_used} tokens, {n_changed} changed, {total_corrections} word fixes", flush=True)

        if len(api_times) > 0 and api_times[-1] < 0.5:
            time.sleep(0.5)

    with open(CORRECTED_FILE, "w", encoding="utf-8") as f:
        json.dump(corrected, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {len(corrected)} corrections to {CORRECTED_FILE}", flush=True)
    print(f"Total API tokens: {tokens_used}", flush=True)
    print(f"Total word-level corrections: {total_corrections}", flush=True)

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
                improved_examples.append({
                    "ref": ref, "whisper": before, "corrected": after,
                    "corrections": c.get("corrections", []),
                })
        elif wer_a > wer_b:
            degraded += 1
            if len(degraded_examples) < 10:
                degraded_examples.append({
                    "ref": ref, "whisper": before, "corrected": after,
                    "corrections": c.get("corrections", []),
                })
        elif wer_b == 0:
            unchanged_correct += 1
        else:
            unchanged_wrong += 1

    results = {
        "hypothesis": "H7c",
        "method": "LLM non-word detection + targeted correction (two-pass)",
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
        "version_comparison": {
            "v1_wer": 22.64, "v1_degraded": 65,
            "v2_wer": 19.08, "v2_degraded": 50,
            "v3_wer": round(wer_after, 2), "v3_degraded": degraded,
        },
    }

    with open(FINAL_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}", flush=True)
    print(f"H7c RESULTS: Non-Word Detection + Targeted Correction", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"  Samples: {n_total}", flush=True)
    print(f"  WER:  {wer_before:.2f}% -> {wer_after:.2f}% (delta: {wer_before - wer_after:+.2f}%)", flush=True)
    print(f"  CER:  {cer_before:.2f}% -> {cer_after:.2f}% (delta: {cer_before - cer_after:+.2f}%)", flush=True)
    print(f"  Relative WER improvement: {results['improvement']['wer_relative_pct']}%", flush=True)
    print(f"  Samples changed: {n_changed}/{n_total}", flush=True)
    print(f"  Per-sample: {improved} improved, {degraded} degraded, {unchanged_correct} correct, {unchanged_wrong} unchanged wrong", flush=True)
    print(f"\n  Version comparison:", flush=True)
    print(f"    v1 (general):     WER {22.64}%, {65} degraded", flush=True)
    print(f"    v2 (minimal):     WER {19.08}%, {50} degraded", flush=True)
    print(f"    v3 (non-word):    WER {wer_after:.2f}%, {degraded} degraded", flush=True)
    print(f"\nResults saved to {FINAL_RESULTS_FILE}", flush=True)

    return results


def main():
    print("=" * 60, flush=True)
    print("H7c: Non-Word Detection + Targeted Correction", flush=True)
    print("=" * 60, flush=True)

    predictions = load_predictions()
    print(f"Loaded {len(predictions)} predictions", flush=True)

    print("\n--- Pass 1+2: Detect non-words and fix ---", flush=True)
    corrected = run_correction(predictions)

    print("\n--- Evaluation ---", flush=True)
    results = evaluate(corrected)

    return results


if __name__ == "__main__":
    main()
