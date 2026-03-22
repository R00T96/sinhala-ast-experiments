"""
H8: Decode parameter optimization for community Whisper-Sinhala.

Tests beam search vs greedy decoding, and text normalization effects on WER.
"""

import json
import os
import re
import time
from pathlib import Path

import jiwer
import soundfile as sf
import torch

os.environ["PYTHONIOENCODING"] = "utf-8"

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Reuse existing whisper predictions for greedy baseline
GREEDY_PREDICTIONS = ROOT / "experiments" / "H7_llm_correction" / "results" / "whisper_predictions.json"


def normalize_text(text):
    """Normalize punctuation and whitespace for fair WER comparison."""
    text = re.sub(r'[.,!?;:"\'-]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_eval_samples():
    eval_file = DATA_DIR / "eval_200_samples.json"
    if not eval_file.exists():
        eval_file = DATA_DIR / "eval_samples.json"
    with open(eval_file, encoding="utf-8") as f:
        samples = json.load(f)
    valid = [s for s in samples if Path(s["audio_path"]).exists()]
    print(f"Loaded {len(valid)}/{len(samples)} eval samples", flush=True)
    return valid


def run_beam_search(samples, num_beams=5):
    """Run Whisper-Sinhala with beam search decoding."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    model_id = "Lingalingeswaran/whisper-small-sinhala_v3"
    print(f"Loading {model_id}...", flush=True)

    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    print(f"Device: {device}, Beams: {num_beams}", flush=True)
    print(f"GPU memory: {torch.cuda.memory_allocated()/1e6:.0f} MB", flush=True)

    predictions = []
    total_time = 0

    for i, sample in enumerate(samples):
        audio, sr = sf.read(sample["audio_path"])
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)

        t1 = time.time()
        with torch.no_grad():
            generated = model.generate(
                inputs,
                language="si",
                task="transcribe",
                max_new_tokens=128,
                num_beams=num_beams,
            )
        elapsed = time.time() - t1
        total_time += elapsed

        hyp = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        ref = sample.get("text", sample.get("sentence", ""))

        predictions.append({
            "reference": ref,
            "beam_hyp": hyp,
            "time_s": round(elapsed, 2),
        })

        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(samples)}] avg {total_time/(i+1):.2f}s/sample", flush=True)

    print(f"\nTotal inference: {total_time:.1f}s, avg {total_time/len(samples):.2f}s/sample", flush=True)
    print(f"Peak GPU: {torch.cuda.max_memory_allocated()/1e6:.0f} MB", flush=True)

    return predictions


def evaluate_all():
    """Run comprehensive decode parameter evaluation."""
    samples = load_eval_samples()

    # Phase 1: Load greedy baseline
    print("=" * 60, flush=True)
    print("PHASE 1: Greedy baseline (from H7 predictions)", flush=True)
    print("=" * 60, flush=True)

    with open(GREEDY_PREDICTIONS, encoding="utf-8") as f:
        greedy_preds = json.load(f)

    greedy_refs = [p["reference"] for p in greedy_preds]
    greedy_hyps = [p["whisper_hyp"] for p in greedy_preds]

    wer_greedy_raw = jiwer.wer(greedy_refs, greedy_hyps) * 100
    cer_greedy_raw = jiwer.cer(greedy_refs, greedy_hyps) * 100

    # Normalized
    greedy_refs_norm = [normalize_text(r) for r in greedy_refs]
    greedy_hyps_norm = [normalize_text(h) for h in greedy_hyps]
    wer_greedy_norm = jiwer.wer(greedy_refs_norm, greedy_hyps_norm) * 100
    cer_greedy_norm = jiwer.cer(greedy_refs_norm, greedy_hyps_norm) * 100

    print(f"Greedy (raw):        WER {wer_greedy_raw:.2f}%  CER {cer_greedy_raw:.2f}%", flush=True)
    print(f"Greedy (normalized): WER {wer_greedy_norm:.2f}%  CER {cer_greedy_norm:.2f}%", flush=True)

    # Phase 2: Beam search
    print("\n" + "=" * 60, flush=True)
    print("PHASE 2: Beam search (num_beams=5)", flush=True)
    print("=" * 60, flush=True)

    beam_preds = run_beam_search(samples, num_beams=5)

    beam_refs = [p["reference"] for p in beam_preds]
    beam_hyps = [p["beam_hyp"] for p in beam_preds]

    wer_beam_raw = jiwer.wer(beam_refs, beam_hyps) * 100
    cer_beam_raw = jiwer.cer(beam_refs, beam_hyps) * 100

    beam_refs_norm = [normalize_text(r) for r in beam_refs]
    beam_hyps_norm = [normalize_text(h) for h in beam_hyps]
    wer_beam_norm = jiwer.wer(beam_refs_norm, beam_hyps_norm) * 100
    cer_beam_norm = jiwer.cer(beam_refs_norm, beam_hyps_norm) * 100

    print(f"\nBeam search (raw):        WER {wer_beam_raw:.2f}%  CER {cer_beam_raw:.2f}%", flush=True)
    print(f"Beam search (normalized): WER {wer_beam_norm:.2f}%  CER {cer_beam_norm:.2f}%", flush=True)

    # Per-sample comparison
    improved = 0
    degraded = 0
    same = 0
    for gp, bp in zip(greedy_preds, beam_preds):
        ref = gp["reference"]
        g_wer = jiwer.wer([ref], [gp["whisper_hyp"]])
        b_wer = jiwer.wer([ref], [bp["beam_hyp"]])
        if b_wer < g_wer:
            improved += 1
        elif b_wer > g_wer:
            degraded += 1
        else:
            same += 1

    print(f"\nPer-sample: {improved} improved, {degraded} degraded, {same} same", flush=True)

    # Summary
    print("\n" + "=" * 60, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 60, flush=True)
    print(f"{'Method':<30} {'WER (raw)':>10} {'WER (norm)':>11} {'CER (raw)':>10} {'CER (norm)':>11}", flush=True)
    print("-" * 72, flush=True)
    print(f"{'Greedy (baseline)':<30} {wer_greedy_raw:>9.2f}% {wer_greedy_norm:>10.2f}% {cer_greedy_raw:>9.2f}% {cer_greedy_norm:>10.2f}%", flush=True)
    print(f"{'Beam search (n=5)':<30} {wer_beam_raw:>9.2f}% {wer_beam_norm:>10.2f}% {cer_beam_raw:>9.2f}% {cer_beam_norm:>10.2f}%", flush=True)

    # Save results
    results = {
        "greedy": {
            "wer_raw": round(wer_greedy_raw, 2),
            "wer_normalized": round(wer_greedy_norm, 2),
            "cer_raw": round(cer_greedy_raw, 2),
            "cer_normalized": round(cer_greedy_norm, 2),
        },
        "beam_search_5": {
            "wer_raw": round(wer_beam_raw, 2),
            "wer_normalized": round(wer_beam_norm, 2),
            "cer_raw": round(cer_beam_raw, 2),
            "cer_normalized": round(cer_beam_norm, 2),
            "per_sample": {"improved": improved, "degraded": degraded, "same": same},
            "avg_time_s": round(sum(p["time_s"] for p in beam_preds) / len(beam_preds), 2),
        },
        "beam_predictions": beam_preds,
    }

    out_file = RESULTS_DIR / "h8_decode_optimization.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_file}", flush=True)


if __name__ == "__main__":
    evaluate_all()
