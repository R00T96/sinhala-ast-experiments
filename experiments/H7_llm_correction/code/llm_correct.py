"""
H7: LLM-based ASR Error Correction

Two-phase experiment:
  Phase 1: Run community Whisper-Sinhala on all eval samples, save predictions
  Phase 2: Send predictions through Claude API for error correction

Zero GPU training cost — pure inference + API calls.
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
CORRECTED_FILE = RESULTS_DIR / "llm_corrected.json"
FINAL_RESULTS_FILE = RESULTS_DIR / "h7_llm_correction.json"


def load_eval_samples():
    eval_file = DATA_DIR / "eval_200_samples.json"
    if not eval_file.exists():
        eval_file = DATA_DIR / "eval_samples.json"
    with open(eval_file, encoding="utf-8") as f:
        samples = json.load(f)
    valid = [s for s in samples if Path(s["audio_path"]).exists()]
    print(f"Loaded {len(valid)}/{len(samples)} eval samples")
    return valid


def phase1_whisper_inference(samples):
    """Run community Whisper-Sinhala on all eval samples."""
    if PREDICTIONS_FILE.exists():
        print(f"Predictions already exist at {PREDICTIONS_FILE}, loading...")
        with open(PREDICTIONS_FILE, encoding="utf-8") as f:
            return json.load(f)

    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model_id = "Lingalingeswaran/whisper-small-sinhala_v3"
    print(f"Loading {model_id}...")
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id).to(device)
    model.eval()

    if device == "cuda":
        print(f"GPU memory: {torch.cuda.memory_allocated() / 1024**2:.0f} MB")

    results = []
    timings = []

    for i, sample in enumerate(samples):
        try:
            audio, sr = sf.read(sample["audio_path"])
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

            t1 = time.time()
            inputs = processor(
                audio, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(device)

            with torch.no_grad():
                generated = model.generate(
                    inputs, language="si", task="transcribe", max_new_tokens=128
                )
            hyp = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
            elapsed = time.time() - t1
            timings.append(elapsed)

            results.append({
                "index": i,
                "reference": sample["sentence"],
                "whisper_hyp": hyp,
                "time_s": round(elapsed, 3),
            })

            if (i + 1) % 25 == 0:
                print(f"  [{i+1}/{len(samples)}] avg {sum(timings)/len(timings):.2f}s/sample")

        except Exception as e:
            print(f"  ERROR sample {i}: {e}")
            results.append({
                "index": i,
                "reference": sample["sentence"],
                "whisper_hyp": "",
                "time_s": 0,
                "error": str(e),
            })

    # Save predictions
    with open(PREDICTIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {len(results)} predictions to {PREDICTIONS_FILE}")

    if device == "cuda":
        print(f"Peak GPU: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")

    # Free GPU
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    return results


def phase2_llm_correction(predictions):
    """Send each Whisper prediction through Claude API for error correction."""
    if CORRECTED_FILE.exists():
        print(f"Corrections already exist at {CORRECTED_FILE}, loading...")
        with open(CORRECTED_FILE, encoding="utf-8") as f:
            return json.load(f)

    import anthropic

    client = anthropic.Anthropic()

    system_prompt = """You are a Sinhala language expert and speech recognition error corrector.

You will receive a Sinhala text transcription from an automatic speech recognition (ASR) system. The ASR output may contain errors such as:
- Character substitutions (similar-sounding Sinhala characters swapped)
- Missing or extra characters
- Word boundary errors (words incorrectly split or merged)
- Punctuation errors (extra periods, missing spaces)
- Mixed script issues

Your task: Output ONLY the corrected Sinhala text. No explanations, no translations, no other text.

Rules:
- Fix obvious Sinhala spelling/grammar errors
- Preserve the original meaning — do not add or remove words
- If the input looks correct, output it unchanged
- If the input contains English words, keep them as-is
- Output ONLY the corrected text, nothing else"""

    corrected = []
    api_times = []
    tokens_used = 0

    for i, pred in enumerate(predictions):
        hyp = pred["whisper_hyp"]

        # Skip empty or errored predictions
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
                system=system_prompt,
                messages=[{"role": "user", "content": hyp}],
            )
            corrected_text = response.content[0].text.strip()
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
                "llm_corrected": hyp,  # fallback to original
                "llm_time_s": round(elapsed, 3),
                "changed": False,
                "api_error": str(e),
            })

        if (i + 1) % 25 == 0:
            avg_t = sum(api_times) / len(api_times) if api_times else 0
            print(f"  [{i+1}/{len(predictions)}] avg {avg_t:.2f}s/call, {tokens_used} tokens")

        # Simple rate limiting — Anthropic tier 1 allows 50 req/min
        if len(api_times) > 0 and api_times[-1] < 0.5:
            time.sleep(0.5)

    # Save corrected
    with open(CORRECTED_FILE, "w", encoding="utf-8") as f:
        json.dump(corrected, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {len(corrected)} corrections to {CORRECTED_FILE}")
    print(f"Total API tokens: {tokens_used}")

    return corrected


def phase3_evaluate(corrected):
    """Compute WER/CER before and after LLM correction."""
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

    # Per-sample analysis
    improved = 0
    degraded = 0
    unchanged_correct = 0
    unchanged_wrong = 0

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
        elif wer_a > wer_b:
            degraded += 1
        elif wer_b == 0:
            unchanged_correct += 1
        else:
            unchanged_wrong += 1

    results = {
        "hypothesis": "H7",
        "method": "LLM error correction via Claude API",
        "llm_model": "claude-sonnet-4-20250514",
        "asr_model": "Lingalingeswaran/whisper-small-sinhala_v3",
        "num_samples": n_total,
        "before_correction": {
            "wer": round(wer_before, 2),
            "cer": round(cer_before, 2),
        },
        "after_correction": {
            "wer": round(wer_after, 2),
            "cer": round(cer_after, 2),
        },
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
        "sample_outputs": [],
    }

    # Show interesting examples
    for c in corrected:
        if c.get("error"):
            continue
        if c.get("changed"):
            results["sample_outputs"].append({
                "ref": c["reference"],
                "whisper": c["whisper_hyp"],
                "corrected": c["llm_corrected"],
            })
            if len(results["sample_outputs"]) >= 15:
                break

    with open(FINAL_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"H7 RESULTS: LLM Error Correction")
    print(f"{'='*60}")
    print(f"  Samples: {n_total}")
    print(f"  WER:  {wer_before:.2f}% → {wer_after:.2f}% (delta: {wer_before - wer_after:+.2f}%)")
    print(f"  CER:  {cer_before:.2f}% → {cer_after:.2f}% (delta: {cer_before - cer_after:+.2f}%)")
    print(f"  Relative WER improvement: {results['improvement']['wer_relative_pct']}%")
    print(f"  Samples changed by LLM: {n_changed}/{n_total}")
    print(f"  Per-sample: {improved} improved, {degraded} degraded, {unchanged_correct} already correct, {unchanged_wrong} unchanged wrong")
    print(f"\nResults saved to {FINAL_RESULTS_FILE}")

    return results


def main():
    print("="*60)
    print("H7: LLM-based ASR Error Correction")
    print("="*60)

    # Phase 1: Get Whisper predictions
    print("\n--- Phase 1: Whisper Inference ---")
    samples = load_eval_samples()
    predictions = phase1_whisper_inference(samples)

    # Phase 2: LLM correction
    print("\n--- Phase 2: Claude API Correction ---")
    corrected = phase2_llm_correction(predictions)

    # Phase 3: Evaluate
    print("\n--- Phase 3: Evaluation ---")
    results = phase3_evaluate(corrected)

    return results


if __name__ == "__main__":
    main()
