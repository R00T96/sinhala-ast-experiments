"""
H6: LoRA fine-tune the community Whisper-Sinhala model on our OpenSLR 52 data.

Starting point: Lingalingeswaran/whisper-small-sinhala_v3 (WER 13.6%, CER 3.4%)
Goal: Push WER below 10% with domain adaptation on OpenSLR 52.

Reuses the PrecomputedWhisperDataset and training infrastructure from Phase 1.
"""

import json
import os
import time
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset as TorchDataset
from peft import LoraConfig, get_peft_model
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

os.environ["PYTHONIOENCODING"] = "utf-8"

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ADAPTERS_DIR = ROOT / "adapters" / "h6_community_lora"

# Model
COMMUNITY_MODEL = "Lingalingeswaran/whisper-small-sinhala_v3"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# LoRA config — same as Phase 1
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "v_proj"]


class PrecomputedWhisperDataset(TorchDataset):
    """Pre-computes mel spectrograms and labels into RAM tensors."""

    def __init__(self, samples: list[dict], processor):
        feature_extractor = processor.feature_extractor
        tokenizer = processor.tokenizer

        self.features = []
        self.labels = []
        skipped = 0

        print(f"  Pre-computing features for {len(samples)} samples...")
        t0 = time.time()
        for i, s in enumerate(samples):
            try:
                audio_data, sr = sf.read(s["audio_path"])
                if sr != 16000:
                    import librosa
                    audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=16000)

                mel = feature_extractor(
                    audio_data, sampling_rate=16000, return_tensors="pt"
                ).input_features[0]
                label_ids = tokenizer(s["sentence"]).input_ids

                self.features.append(mel)
                self.labels.append(label_ids)
            except Exception as e:
                skipped += 1
                if skipped <= 3:
                    print(f"    Skip {s['audio_path']}: {e}")

            if (i + 1) % 500 == 0:
                print(f"    {i+1}/{len(samples)} ({(i+1)*100/len(samples):.0f}%)")

        elapsed = time.time() - t0
        print(f"  Pre-computed {len(self.features)} features in {elapsed:.1f}s"
              f" ({elapsed/len(self.features)*1000:.0f}ms/sample)")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return {"input_features": self.features[idx], "label_ids": self.labels[idx]}


class PrecomputedCollator:
    def __call__(self, features):
        input_features = torch.stack([f["input_features"] for f in features])
        label_ids = [f["label_ids"] for f in features]
        max_len = max(len(l) for l in label_ids)
        padded = [l + [-100] * (max_len - len(l)) for l in label_ids]
        return {
            "input_features": input_features,
            "labels": torch.tensor(padded, dtype=torch.long),
        }


def load_samples(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        samples = json.load(f)
    valid = [s for s in samples if Path(s["audio_path"]).exists()]
    print(f"Loaded {len(valid)}/{len(samples)} samples from {Path(path).name}")
    return valid


def evaluate(model, processor, samples, device, label=""):
    """Quick evaluation — WER/CER on samples."""
    model.eval()
    references = []
    predictions = []
    timings = []

    for i, s in enumerate(samples):
        try:
            audio, sr = sf.read(s["audio_path"])
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

            t0 = time.time()
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)

            with torch.no_grad():
                generated = model.generate(
                    inputs, language="si", task="transcribe", max_new_tokens=128
                )
            text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
            elapsed = time.time() - t0

            references.append(s["sentence"])
            predictions.append(text)
            timings.append(elapsed)

            if (i + 1) % 50 == 0:
                print(f"  [{i+1}/{len(samples)}] avg {sum(timings)/len(timings):.2f}s")
        except Exception as e:
            if i < 3:
                print(f"  Error sample {i}: {e}")

    valid = [(r, p) for r, p in zip(references, predictions) if r.strip() and p.strip()]
    if not valid:
        return {"wer": 999, "cer": 999}

    refs, preds = zip(*valid)
    wer = jiwer.wer(list(refs), list(preds)) * 100
    cer = jiwer.cer(list(refs), list(preds)) * 100

    print(f"\n  {label}: WER {wer:.1f}%  |  CER {cer:.1f}%  |  {len(valid)} samples")

    # Show a few examples
    for j in range(min(3, len(preds))):
        print(f"    REF: {refs[j]}")
        print(f"    HYP: {preds[j]}")
        print()

    return {"wer": round(wer, 2), "cer": round(cer, 2), "samples": len(valid),
            "avg_time": round(sum(timings)/len(timings), 3)}


def main():
    print("=" * 60)
    print("H6: LoRA Fine-tune Community Whisper-Sinhala on OpenSLR 52")
    print("=" * 60)

    # Load model
    print(f"\nLoading {COMMUNITY_MODEL}...")
    processor = WhisperProcessor.from_pretrained(COMMUNITY_MODEL)
    model = WhisperForConditionalGeneration.from_pretrained(COMMUNITY_MODEL)
    model = model.to(DEVICE)

    params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {params:,}")
    if DEVICE == "cuda":
        print(f"  GPU memory: {torch.cuda.memory_allocated()/1e6:.0f} MB")

    # Load data
    train_samples = load_samples(str(DATA_DIR / "train_2k_samples.json"))
    eval_samples = load_samples(str(DATA_DIR / "eval_200_samples.json"))

    if not train_samples:
        # Fall back to smaller sets
        train_samples = load_samples(str(DATA_DIR / "train_samples.json"))
    if not eval_samples:
        eval_samples = load_samples(str(DATA_DIR / "eval_samples.json"))

    # Pre-training evaluation
    print("\n--- Pre-training evaluation ---")
    pre_result = evaluate(model, processor, eval_samples[:50], DEVICE, "Pre-LoRA (50 samples)")

    # Add LoRA
    print("\n--- Adding LoRA adapters ---")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  LoRA: {trainable:,} trainable / {total:,} total ({100*trainable/total:.2f}%)")

    # Prepare dataset
    print("\n--- Pre-computing features ---")
    train_dataset = PrecomputedWhisperDataset(train_samples, processor)

    # Training
    print("\n--- Training ---")
    output_dir = str(ADAPTERS_DIR)

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=1e-4,  # Lower LR since we're fine-tuning an already-good model
        num_train_epochs=3,
        fp16=torch.cuda.is_available(),
        logging_steps=25,
        save_strategy="epoch",
        remove_unused_columns=False,
        predict_with_generate=False,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=PrecomputedCollator(),
        processing_class=processor.feature_extractor,
    )

    t_start = time.time()
    trainer.train()
    train_time = time.time() - t_start
    print(f"\n  Training time: {train_time/60:.1f} min")

    if DEVICE == "cuda":
        print(f"  Peak GPU: {torch.cuda.max_memory_allocated()/1e6:.0f} MB")

    # Save adapter
    model.save_pretrained(output_dir)
    print(f"  Adapter saved to {output_dir}")

    # Post-training evaluation (full 200 samples)
    print("\n--- Post-training evaluation (200 samples) ---")
    post_result = evaluate(model, processor, eval_samples, DEVICE, "Post-LoRA (200 samples)")

    # Summary
    print(f"\n{'='*60}")
    print(f"H6 RESULTS")
    print(f"{'='*60}")
    print(f"  Pre-LoRA WER (50 samples):  {pre_result['wer']:.1f}%")
    print(f"  Post-LoRA WER (200 samples): {post_result['wer']:.1f}%")
    print(f"  Training time: {train_time/60:.1f} min")
    print(f"  Phase 1 baselines:")
    print(f"    Whisper-small raw:       256.1%")
    print(f"    Whisper-small LoRA 2K:    74.3%")
    print(f"    Community zero-shot (H5): 13.6%")

    improvement = 13.6 - post_result['wer']
    if improvement > 0:
        print(f"\n  >> LoRA improved community model by {improvement:.1f}% absolute WER")
    else:
        print(f"\n  >> LoRA did not improve (or degraded by {-improvement:.1f}%)")

    # Save results
    results = {
        "hypothesis": "H6",
        "model": COMMUNITY_MODEL,
        "lora_config": {"r": LORA_R, "alpha": LORA_ALPHA, "targets": LORA_TARGET_MODULES},
        "train_samples": len(train_samples),
        "epochs": 3,
        "learning_rate": 1e-4,
        "pre_lora": pre_result,
        "post_lora": post_result,
        "training_time_min": round(train_time / 60, 1),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated()/1e6) if DEVICE == "cuda" else None,
        "baselines": {
            "whisper_raw": 256.1,
            "whisper_lora_2k": 74.3,
            "community_zero_shot": 13.6,
        },
    }

    results_file = RESULTS_DIR / "h6_lora_community.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {results_file}")


if __name__ == "__main__":
    main()
