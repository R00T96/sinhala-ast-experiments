"""
H5 (revised): Evaluate pre-trained Sinhala speech models.

MMS-1b-all does NOT support Sinhala (sin not in 1,162 languages).
Pivot to:
  A) Community Whisper-Sinhala (Lingalingeswaran/whisper-small-sinhala_v3) — reported 46.5% WER
  B) Cross-lingual MMS with Tamil adapter (tam) — phonetically closest to Sinhala

Compare against Phase 1 baselines:
  - Whisper-small raw: WER 256.1%
  - Whisper-small + LoRA 2K: WER 74.3%
"""

import json
import os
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


def load_eval_samples():
    eval_file = DATA_DIR / "eval_200_samples.json"
    if not eval_file.exists():
        eval_file = DATA_DIR / "eval_samples.json"
    with open(eval_file, encoding="utf-8") as f:
        samples = json.load(f)
    valid = [s for s in samples if Path(s["audio_path"]).exists()]
    print(f"Loaded {len(valid)}/{len(samples)} eval samples")
    return valid


def run_inference(model, processor, samples, device, is_whisper=True):
    """Run inference and return references, predictions, timings."""
    references = []
    predictions = []
    timings = []
    errors = []

    for i, sample in enumerate(samples):
        try:
            audio, sr = sf.read(sample["audio_path"])
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                sr = 16000

            t1 = time.time()

            if is_whisper:
                # Whisper: encoder-decoder with generate()
                inputs = processor(
                    audio, sampling_rate=sr, return_tensors="pt"
                ).input_features.to(device)

                with torch.no_grad():
                    generated = model.generate(
                        inputs,
                        language="si",
                        task="transcribe",
                        max_new_tokens=128,
                    )
                transcription = processor.batch_decode(
                    generated, skip_special_tokens=True
                )[0].strip()
            else:
                # CTC model (wav2vec2/MMS): argmax decode
                inputs = processor(
                    audio, sampling_rate=sr, return_tensors="pt"
                ).to(device)

                with torch.no_grad():
                    logits = model(**inputs).logits
                predicted_ids = torch.argmax(logits, dim=-1)
                transcription = processor.batch_decode(predicted_ids)[0].strip()

            elapsed = time.time() - t1
            timings.append(elapsed)
            references.append(sample["sentence"])
            predictions.append(transcription)

            if (i + 1) % 25 == 0:
                print(f"  [{i+1}/{len(samples)}] avg {sum(timings)/len(timings):.2f}s/sample")

        except Exception as e:
            errors.append({"index": i, "error": str(e)})
            if len(errors) <= 3:
                print(f"  ERROR sample {i}: {e}")

    return references, predictions, timings, errors


def evaluate_model(model_id, samples, device, is_whisper=True, adapter_lang=None):
    """Evaluate a single model and return results dict."""
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_id}" + (f" (adapter: {adapter_lang})" if adapter_lang else ""))
    print(f"{'='*60}")

    t0 = time.time()

    if is_whisper:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        processor = WhisperProcessor.from_pretrained(model_id)
        model = WhisperForConditionalGeneration.from_pretrained(model_id)
    else:
        from transformers import Wav2Vec2ForCTC, AutoProcessor
        processor = AutoProcessor.from_pretrained(model_id)
        model = Wav2Vec2ForCTC.from_pretrained(model_id)
        if adapter_lang:
            processor.tokenizer.set_target_lang(adapter_lang)
            model.load_adapter(adapter_lang)

    load_time = time.time() - t0
    print(f"Loaded in {load_time:.1f}s")

    model = model.to(device)
    model.eval()

    if device == "cuda":
        mem = torch.cuda.memory_allocated() / 1024**2
        print(f"GPU memory: {mem:.0f} MB")

    references, predictions, timings, errors = run_inference(
        model, processor, samples, device, is_whisper
    )

    # Compute metrics
    wer = jiwer.wer(references, predictions) * 100
    cer = jiwer.cer(references, predictions) * 100

    print(f"\n  WER: {wer:.1f}%  |  CER: {cer:.1f}%")
    print(f"  Samples: {len(predictions)}  |  Errors: {len(errors)}")
    print(f"  Avg inference: {sum(timings)/len(timings):.2f}s/sample")

    if device == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"  Peak GPU: {peak:.0f} MB")

    # Show samples
    print(f"\n  Sample outputs:")
    for j in range(min(3, len(predictions))):
        print(f"    REF: {references[j]}")
        print(f"    HYP: {predictions[j]}")
        print()

    result = {
        "model": model_id,
        "adapter": adapter_lang,
        "wer": round(wer, 2),
        "cer": round(cer, 2),
        "num_samples": len(predictions),
        "num_errors": len(errors),
        "avg_inference_time": round(sum(timings) / len(timings), 3) if timings else 0,
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 1024**2) if device == "cuda" else None,
        "sample_outputs": [
            {"ref": references[j], "hyp": predictions[j]}
            for j in range(min(10, len(predictions)))
        ],
    }

    # Free GPU memory
    del model
    torch.cuda.empty_cache() if device == "cuda" else None

    return result


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    samples = load_eval_samples()
    if not samples:
        print("ERROR: No eval samples!")
        return

    all_results = {}

    # --- Model A: Community Whisper-Sinhala (best reported: 46.5% WER) ---
    try:
        result_a = evaluate_model(
            "Lingalingeswaran/whisper-small-sinhala_v3",
            samples, device, is_whisper=True
        )
        all_results["whisper_sinhala_community"] = result_a
    except Exception as e:
        print(f"Model A failed: {e}")

    # --- Model B: MMS with Tamil adapter (cross-lingual transfer) ---
    try:
        result_b = evaluate_model(
            "facebook/mms-1b-all",
            samples, device, is_whisper=False, adapter_lang="tam"
        )
        all_results["mms_tamil_crosslingual"] = result_b
    except Exception as e:
        print(f"Model B failed: {e}")

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"SUMMARY — Pre-trained Model Comparison")
    print(f"{'='*60}")
    print(f"  {'Model':<40} {'WER':>8} {'CER':>8}")
    print(f"  {'-'*56}")
    print(f"  {'Whisper-small raw (Phase 1)':<40} {'256.1%':>8} {'375.9%':>8}")
    print(f"  {'Whisper-small LoRA 2K (Phase 1)':<40} {'74.3%':>8} {'25.0%':>8}")
    for name, r in all_results.items():
        label = f"{r['model']}"
        if r.get('adapter'):
            label += f" ({r['adapter']})"
        if len(label) > 40:
            label = label[:37] + "..."
        print(f"  {label:<40} {r['wer']:>7.1f}% {r['cer']:>7.1f}%")

    # Save results
    results_file = RESULTS_DIR / "h5_pretrained_comparison.json"
    full_output = {
        "hypothesis": "H5 (revised)",
        "finding": "MMS-1b-all does NOT support Sinhala. Pivoted to alternatives.",
        "baselines": {
            "whisper_raw": 256.1,
            "whisper_lora_2k": 74.3,
        },
        "results": all_results,
    }
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(full_output, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {results_file}")


if __name__ == "__main__":
    main()
