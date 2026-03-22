"""H1: Measure Whisper-small baseline WER on Sinhala.

Loads FLEURS Sinhala test split, runs Whisper-small inference,
computes WER and CER. No fine-tuning — pure out-of-the-box measurement.
"""

import json
import time
from pathlib import Path

import torch
import jiwer
from datasets import load_dataset
from transformers import WhisperProcessor, WhisperForConditionalGeneration


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "experiments" / "H1_baseline" / "results"


def load_model(device: str = "cuda"):
    """Load Whisper-small model and processor."""
    model_name = "openai/whisper-small"
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    print(f"Model loaded on {device}. Parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model, processor


def load_sinhala_fleurs(split: str = "test", max_samples: int | None = None):
    """Load FLEURS Sinhala test split."""
    print(f"Loading FLEURS sin_Sinh {split} split...")
    ds = load_dataset("google/fleurs", "si_lk", split=split, trust_remote_code=True)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    print(f"  Loaded {len(ds)} samples")
    return ds


def transcribe_batch(model, processor, dataset, device: str = "cuda"):
    """Transcribe all samples, return predictions and references."""
    predictions = []
    references = []
    durations = []

    forced_decoder_ids = processor.get_decoder_prompt_ids(language="sinhala", task="transcribe")

    for i, sample in enumerate(dataset):
        audio = sample["audio"]["array"]
        sr = sample["audio"]["sampling_rate"]
        ref_text = sample["transcription"]

        # Process audio
        input_features = processor(
            audio, sampling_rate=sr, return_tensors="pt"
        ).input_features.to(device)

        # Generate
        t0 = time.time()
        with torch.no_grad():
            predicted_ids = model.generate(
                input_features,
                forced_decoder_ids=forced_decoder_ids,
                max_new_tokens=225,
            )
        elapsed = time.time() - t0
        durations.append(elapsed)

        # Decode
        pred_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        predictions.append(pred_text)
        references.append(ref_text)

        if i < 5 or i % 50 == 0:
            print(f"  [{i+1}/{len(dataset)}] ({elapsed:.1f}s)")
            print(f"    REF: {ref_text[:80]}")
            print(f"    HYP: {pred_text[:80]}")

    return predictions, references, durations


def compute_metrics(predictions, references):
    """Compute WER and CER."""
    wer = jiwer.wer(references, predictions)
    cer = jiwer.cer(references, predictions)
    return {"wer": wer, "cer": cer}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Ensure output dirs
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Load model
    model, processor = load_model(device)

    # Check GPU memory after model load
    if device == "cuda":
        mem = torch.cuda.memory_allocated() / 1e6
        print(f"GPU memory after model load: {mem:.0f} MB")

    # Load data
    try:
        dataset = load_sinhala_fleurs("test")
    except Exception as e:
        print(f"FLEURS failed: {e}")
        print("Trying Common Voice...")
        try:
            dataset = load_dataset(
                "mozilla-foundation/common_voice_16_1", "si",
                split="test", trust_remote_code=True
            )
            print(f"Common Voice loaded: {len(dataset)} samples")
        except Exception as e2:
            print(f"Common Voice also failed: {e2}")
            print("No Sinhala data available. Cannot run baseline.")
            return

    # Transcribe
    print("\n--- Transcribing ---")
    predictions, references, durations = transcribe_batch(model, processor, dataset, device)

    # Metrics
    metrics = compute_metrics(predictions, references)
    metrics["num_samples"] = len(predictions)
    metrics["avg_inference_time_s"] = sum(durations) / len(durations)
    metrics["total_time_s"] = sum(durations)
    metrics["device"] = device

    print(f"\n=== H1 BASELINE RESULTS ===")
    print(f"  WER: {metrics['wer']:.4f} ({metrics['wer']*100:.1f}%)")
    print(f"  CER: {metrics['cer']:.4f} ({metrics['cer']*100:.1f}%)")
    print(f"  Samples: {metrics['num_samples']}")
    print(f"  Avg inference: {metrics['avg_inference_time_s']:.2f}s/sample")

    # Save results
    results_file = RESULTS_DIR / "baseline_metrics.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved to {results_file}")

    # Save detailed predictions
    details_file = RESULTS_DIR / "baseline_predictions.json"
    details = [
        {"reference": r, "prediction": p, "duration_s": d}
        for r, p, d in zip(references, predictions, durations)
    ]
    with open(details_file, "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)
    print(f"  Predictions saved to {details_file}")

    return metrics


if __name__ == "__main__":
    main()
