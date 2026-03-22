"""
H5: Evaluate MMS-1b-all with pre-trained Sinhala adapter (zero-shot).

Compare against Phase 1 baselines:
  - Whisper-small raw: WER 256.1%
  - Whisper-small + LoRA 2K: WER 74.3%

Uses same 200 eval samples from Phase 1 for fair comparison.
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
    """Load the same 200 eval samples used in Phase 1."""
    eval_file = DATA_DIR / "eval_200_samples.json"
    if not eval_file.exists():
        # Fall back to smaller eval set
        eval_file = DATA_DIR / "eval_samples.json"
    with open(eval_file) as f:
        samples = json.load(f)
    # Verify audio files exist
    valid = [s for s in samples if Path(s["audio_path"]).exists()]
    print(f"Loaded {len(valid)}/{len(samples)} eval samples")
    return valid


def evaluate_mms():
    """Run MMS-1b-all with Sinhala adapter on eval samples."""
    from transformers import Wav2Vec2ForCTC, AutoProcessor

    print("=" * 60)
    print("H5: MMS-1b-all Sinhala Zero-Shot Baseline")
    print("=" * 60)

    # Load model and processor
    model_id = "facebook/mms-1b-all"
    print(f"\nLoading {model_id}...")
    t0 = time.time()

    processor = AutoProcessor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id)

    # Set Sinhala as target language
    processor.tokenizer.set_target_lang("sin")
    model.load_adapter("sin")

    load_time = time.time() - t0
    print(f"Model loaded in {load_time:.1f}s")

    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    # Check GPU memory
    if device == "cuda":
        mem = torch.cuda.memory_allocated() / 1024**2
        print(f"GPU memory: {mem:.0f} MB")

    # Load eval samples
    samples = load_eval_samples()
    if not samples:
        print("ERROR: No eval samples found!")
        return

    # Run inference
    references = []
    predictions = []
    timings = []
    errors = []

    print(f"\nRunning inference on {len(samples)} samples...")
    for i, sample in enumerate(samples):
        try:
            # Load audio
            audio, sr = sf.read(sample["audio_path"])
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                sr = 16000

            # Process
            t1 = time.time()
            inputs = processor(
                audio, sampling_rate=sr, return_tensors="pt"
            ).to(device)

            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits

            # Decode
            predicted_ids = torch.argmax(logits, dim=-1)
            transcription = processor.batch_decode(predicted_ids)[0]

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

    # Compute metrics
    print(f"\nComputing metrics ({len(predictions)} predictions)...")

    wer = jiwer.wer(references, predictions) * 100
    cer = jiwer.cer(references, predictions) * 100

    # Show some examples
    print(f"\n{'='*60}")
    print(f"RESULTS — H5: MMS-1b-all Sinhala Zero-Shot")
    print(f"{'='*60}")
    print(f"  WER: {wer:.1f}%")
    print(f"  CER: {cer:.1f}%")
    print(f"  Samples evaluated: {len(predictions)}")
    print(f"  Errors: {len(errors)}")
    print(f"  Avg inference time: {sum(timings)/len(timings):.2f}s/sample")
    if device == "cuda":
        peak_mem = torch.cuda.max_memory_allocated() / 1024**2
        print(f"  Peak GPU memory: {peak_mem:.0f} MB")

    print(f"\nPhase 1 comparison:")
    print(f"  Whisper-small raw:      WER 256.1%")
    print(f"  Whisper-small LoRA 2K:  WER  74.3%")
    print(f"  MMS-1b-all zero-shot:   WER  {wer:.1f}%")

    improvement = 74.3 - wer
    if improvement > 0:
        print(f"\n  >> MMS BEATS Whisper-LoRA by {improvement:.1f}% absolute WER")
    else:
        print(f"\n  >> MMS is {-improvement:.1f}% WORSE than Whisper-LoRA")

    # Show sample outputs
    print(f"\nSample outputs:")
    for j in range(min(5, len(predictions))):
        print(f"\n  REF: {references[j]}")
        print(f"  HYP: {predictions[j]}")

    # Save results
    results = {
        "hypothesis": "H5",
        "model": model_id,
        "language": "sin",
        "wer": round(wer, 2),
        "cer": round(cer, 2),
        "num_samples": len(predictions),
        "num_errors": len(errors),
        "avg_inference_time": round(sum(timings) / len(timings), 3),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 1024**2) if device == "cuda" else None,
        "device": device,
        "baselines": {
            "whisper_raw": 256.1,
            "whisper_lora_2k": 74.3,
        },
        "sample_outputs": [
            {"ref": references[j], "hyp": predictions[j]}
            for j in range(min(10, len(predictions)))
        ],
    }

    results_file = RESULTS_DIR / "h5_mms_baseline.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {results_file}")

    return results


if __name__ == "__main__":
    evaluate_mms()
