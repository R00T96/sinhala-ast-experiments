"""
Sinhala Voice Prototype — One Application to Prove Continuous Learning Works

This script runs 4 experiments sequentially:
  H1: Whisper-small baseline WER on Sinhala (no fine-tuning)
  H2: LoRA fine-tune on small Sinhala subset → measure WER improvement
  H3: Simulate correction loop with EWC → targeted improvement without forgetting
  H4: Full bootstrap: baseline → fine-tune → correct → show monotonic WER decrease

Hardware target: NVIDIA Quadro P620 (4GB VRAM), 32GB RAM
Data source: OpenSLR 52 (Google Sinhala crowd-sourced speech)

Usage:
    python -m sinhala_voice.prototype --phase all
    python -m sinhala_voice.prototype --phase baseline
    python -m sinhala_voice.prototype --phase finetune
    python -m sinhala_voice.prototype --phase corrections
"""

import argparse
import csv
import json
import os
import time
import zipfile
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset as TorchDataset
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import (
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

# --- Paths ---
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "experiments"
ADAPTERS_DIR = ROOT / "adapters"
OPENSLR_CACHE = DATA_DIR / "openslr52"

# --- Config ---
MODEL_NAME = "openai/whisper-small"
SHARD_URL = "https://openslr.elda.org/resources/52/asr_sinhala_0.zip"
TSV_URL = "https://raw.githubusercontent.com/keshan/sinhala-asr/main"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# LoRA config tuned for 4GB VRAM
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "v_proj"]

# EWC
EWC_LAMBDA = 0.4
EWC_FISHER_SAMPLES = 100


# ============================================================
# DATA ACQUISITION
# ============================================================

def download_file(url: str, dest: Path, desc: str = "") -> Path:
    """Download a file with progress reporting."""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  [cached] {dest.name}")
        return dest

    print(f"  Downloading {desc or url}...")
    start = time.time()

    def _progress(count, block_size, total_size):
        pct = count * block_size * 100 / total_size if total_size > 0 else 0
        mb = count * block_size / 1e6
        if count % 500 == 0:
            print(f"    {mb:.0f} MB ({pct:.0f}%)", end="\r")

    urllib.request.urlretrieve(url, str(dest), reporthook=_progress)
    elapsed = time.time() - start
    size_mb = dest.stat().st_size / 1e6
    print(f"    Done: {size_mb:.0f} MB in {elapsed:.0f}s")
    return dest


def download_shard(shard_id: str = "0") -> Path:
    """Download one OpenSLR 52 shard (~900MB)."""
    url = f"https://openslr.elda.org/resources/52/asr_sinhala_{shard_id}.zip"
    dest = OPENSLR_CACHE / f"asr_sinhala_{shard_id}.zip"
    return download_file(url, dest, f"shard {shard_id}")


def extract_shard(zip_path: Path) -> Path:
    """Extract shard zip to data directory."""
    extract_dir = OPENSLR_CACHE / "audio"
    marker = extract_dir / f".extracted_{zip_path.stem}"
    if marker.exists():
        print(f"  [cached] {zip_path.stem} already extracted")
        return extract_dir

    print(f"  Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    marker.touch()
    return extract_dir


def load_tsv_manifest(split: str = "train") -> list[dict]:
    """Load the TSV manifest from HF cache or download."""
    # Try HF cache first
    hf_cache = Path.home() / ".cache/huggingface/hub/datasets--keshan--large-sinhala-asr-dataset"
    tsv_path = None
    for snapshot in hf_cache.glob("snapshots/*"):
        candidate = snapshot / f"{split}.tsv"
        if candidate.exists():
            tsv_path = candidate
            break

    if tsv_path is None:
        # Download from GitHub
        tsv_path = OPENSLR_CACHE / f"{split}.tsv"
        download_file(f"{TSV_URL}/{split}.tsv", tsv_path, f"{split}.tsv")

    rows = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rows.append(row)
    return rows


def build_dataset(manifest: list[dict], audio_root: Path, max_samples: int | None = None) -> list[dict]:
    """Match manifest entries to extracted audio files. Returns list of {audio_path, sentence}."""
    matched = []
    for row in manifest:
        audio_path = audio_root / row["file"]
        if audio_path.exists():
            matched.append({
                "audio_path": str(audio_path),
                "sentence": row["sentence"],
                "filename": row["filename"],
            })
            if max_samples and len(matched) >= max_samples:
                break
    return matched


# ============================================================
# MODEL LOADING
# ============================================================

def load_whisper(device: str = DEVICE):
    """Load Whisper-small model, processor, and tokenizer."""
    processor = WhisperProcessor.from_pretrained(MODEL_NAME)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    model = model.to(device)
    print(f"Whisper-small loaded on {device}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    if device == "cuda":
        mem_mb = torch.cuda.memory_allocated() / 1e6
        print(f"  GPU memory: {mem_mb:.0f} MB")
    return model, processor


def add_lora(model, r=LORA_R, alpha=LORA_ALPHA):
    """Add LoRA adapters to the model."""
    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
    )
    model = get_peft_model(model, config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  LoRA added: {trainable:,} trainable / {total:,} total ({100*trainable/total:.2f}%)")
    if DEVICE == "cuda":
        mem_mb = torch.cuda.memory_allocated() / 1e6
        print(f"  GPU memory after LoRA: {mem_mb:.0f} MB")
    return model


# ============================================================
# INFERENCE & EVALUATION
# ============================================================

def transcribe(model, processor, audio_path: str, device: str = DEVICE) -> tuple[str, float]:
    """Transcribe a single audio file. Returns (text, confidence)."""
    audio_data, sr = sf.read(audio_path)
    if sr != 16000:
        import librosa
        audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=16000)
        sr = 16000

    input_features = processor(
        audio_data, sampling_rate=sr, return_tensors="pt"
    ).input_features.to(device)

    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="sinhala", task="transcribe"
    )

    with torch.no_grad():
        output = model.generate(
            input_features,
            forced_decoder_ids=forced_decoder_ids,
            max_new_tokens=225,
            return_dict_in_generate=True,
            output_scores=True,
        )

    text = processor.batch_decode(output.sequences, skip_special_tokens=True)[0]

    # Approximate confidence from sequence scores
    if output.scores:
        log_probs = [torch.max(s.log_softmax(dim=-1)).item() for s in output.scores]
        confidence = float(np.exp(np.mean(log_probs))) if log_probs else 0.0
    else:
        confidence = 0.0

    return text.strip(), confidence


def evaluate_wer(model, processor, samples: list[dict], device: str = DEVICE, label: str = "") -> dict:
    """Evaluate WER on a list of samples."""
    predictions = []
    references = []
    timings = []

    for i, s in enumerate(samples):
        t0 = time.time()
        pred, conf = transcribe(model, processor, s["audio_path"], device)
        elapsed = time.time() - t0

        predictions.append(pred)
        references.append(s["sentence"])
        timings.append(elapsed)

        if i < 3 or (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(samples)}] {elapsed:.1f}s")
            print(f"    REF: {s['sentence'][:80]}")
            print(f"    HYP: {pred[:80]}")

    # Filter out empty strings (jiwer crashes on them)
    valid = [(r, p) for r, p in zip(references, predictions) if r.strip() and p.strip()]
    if not valid:
        return {"wer": 1.0, "cer": 1.0, "samples": len(samples), "valid": 0}

    refs, preds = zip(*valid)
    wer = jiwer.wer(list(refs), list(preds))
    cer = jiwer.cer(list(refs), list(preds))

    result = {
        "wer": round(wer, 4),
        "cer": round(cer, 4),
        "samples": len(samples),
        "valid": len(valid),
        "avg_time_s": round(sum(timings) / len(timings), 2),
        "label": label,
    }
    print(f"\n  === {label} ===")
    print(f"  WER: {result['wer']*100:.1f}%  |  CER: {result['cer']*100:.1f}%")
    print(f"  Samples: {result['valid']}/{result['samples']}  |  Avg: {result['avg_time_s']}s/sample")
    return result


# ============================================================
# TRAINING (LoRA fine-tune)
# ============================================================

class PrecomputedWhisperDataset(TorchDataset):
    """Pre-computes mel spectrograms and labels into RAM tensors.
    Zero disk I/O during training — GPU stays fed."""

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
                ).input_features[0]  # (80, 3000) float32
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
        if skipped:
            print(f"  Skipped {skipped} samples")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return {
            "input_features": self.features[idx],
            "label_ids": self.labels[idx],
        }


class PrecomputedCollator:
    """Collator for pre-computed features. No I/O — just pad and stack."""
    def __call__(self, features):
        input_features = torch.stack([f["input_features"] for f in features])
        label_ids = [f["label_ids"] for f in features]

        max_len = max(len(l) for l in label_ids)
        padded = [l + [-100] * (max_len - len(l)) for l in label_ids]

        return {
            "input_features": input_features,
            "labels": torch.tensor(padded, dtype=torch.long),
        }


def finetune_lora(model, processor, train_samples: list[dict],
                  epochs: int = 3, batch_size: int = 4, lr: float = 1e-4,
                  output_dir: str | None = None) -> None:
    """Fine-tune Whisper with LoRA on given samples.
    Pre-computes features to maximize GPU utilization."""
    if output_dir is None:
        output_dir = str(ADAPTERS_DIR / "lora_finetune")

    ds = PrecomputedWhisperDataset(train_samples, processor)
    collator = PrecomputedCollator()

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=2,  # effective batch = batch_size * 2
        learning_rate=lr,
        num_train_epochs=epochs,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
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
        train_dataset=ds,
        data_collator=collator,
        processing_class=processor.feature_extractor,
    )

    print(f"\n--- Fine-tuning: {len(train_samples)} samples, {epochs} epochs, batch={batch_size} ---")
    if DEVICE == "cuda":
        print(f"  GPU memory before training: {torch.cuda.memory_allocated()/1e6:.0f} MB")

    trainer.train()

    print("  Fine-tuning complete.")
    if DEVICE == "cuda":
        print(f"  GPU memory after training: {torch.cuda.memory_allocated()/1e6:.0f} MB")


# ============================================================
# EWC (Elastic Weight Consolidation)
# ============================================================

class EWCRegularizer:
    """Elastic Weight Consolidation for preventing catastrophic forgetting."""

    def __init__(self, model, lam: float = EWC_LAMBDA):
        self.lam = lam
        self.fisher = {}
        self.optimal_params = {}

    def compute_fisher(self, model, processor, samples: list[dict], n_samples: int = EWC_FISHER_SAMPLES):
        """Compute diagonal Fisher Information Matrix from data samples."""
        print(f"  Computing Fisher Information ({n_samples} samples)...")
        model.train()

        # Initialize Fisher diagonal
        fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}

        subset = samples[:n_samples]
        for i, s in enumerate(subset):
            model.zero_grad()
            audio_data, sr = sf.read(s["audio_path"])
            if sr != 16000:
                import librosa
                audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=16000)

            input_features = processor(
                audio_data, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(DEVICE)

            labels = processor.tokenizer(s["sentence"], return_tensors="pt").input_ids.to(DEVICE)

            outputs = model(input_features=input_features, labels=labels)
            loss = outputs.loss
            loss.backward()

            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.data ** 2 / n_samples

            if (i + 1) % 25 == 0:
                print(f"    Fisher: {i+1}/{n_samples}")

        self.fisher = fisher
        self.optimal_params = {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}
        model.eval()
        print("  Fisher computation complete.")

    def penalty(self, model) -> torch.Tensor:
        """Compute EWC penalty: sum_i F_i * (theta_i - theta_i*)^2"""
        loss = torch.tensor(0.0, device=DEVICE)
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.fisher:
                loss += (self.fisher[n] * (p - self.optimal_params[n]) ** 2).sum()
        return self.lam * loss


def correction_update(model, processor, corrections: list[dict],
                      ewc: EWCRegularizer | None = None,
                      lr: float = 5e-5, steps: int = 20) -> float:
    """
    Apply corrections to the model via gradient descent.
    Each correction: {audio_path, wrong_text, correct_text}
    Returns average loss.
    """
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
    )

    total_loss = 0.0
    for step in range(steps):
        step_loss = 0.0
        for c in corrections:
            optimizer.zero_grad()
            audio_data, sr = sf.read(c["audio_path"])
            if sr != 16000:
                import librosa
                audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=16000)

            input_features = processor(
                audio_data, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(DEVICE)

            labels = processor.tokenizer(c["correct_text"], return_tensors="pt").input_ids.to(DEVICE)

            outputs = model(input_features=input_features, labels=labels)
            loss = outputs.loss

            # Add EWC penalty
            if ewc is not None:
                ewc_penalty = ewc.penalty(model)
                loss = loss + ewc_penalty

            loss.backward()
            optimizer.step()
            step_loss += loss.item()

        avg = step_loss / len(corrections)
        total_loss += avg
        if (step + 1) % 5 == 0:
            print(f"    Correction step {step+1}/{steps}: loss={avg:.4f}")

    model.eval()
    return total_loss / steps


# ============================================================
# EXPERIMENT PHASES
# ============================================================

def phase_acquire_data(max_eval: int = 100, max_train: int = 500):
    """Download one shard and prepare train/eval splits."""
    print("\n" + "=" * 60)
    print("PHASE 0: DATA ACQUISITION")
    print("=" * 60)

    # Download one shard
    zip_path = download_shard("0")
    audio_root = extract_shard(zip_path)

    # Load manifests
    train_manifest = load_tsv_manifest("train")
    test_manifest = load_tsv_manifest("test")

    print(f"  Train manifest: {len(train_manifest)} entries")
    print(f"  Test manifest: {len(test_manifest)} entries")

    # Match with available audio
    train_data = build_dataset(train_manifest, audio_root, max_samples=max_train)
    eval_data = build_dataset(test_manifest, audio_root, max_samples=max_eval)

    print(f"  Matched train: {len(train_data)} samples")
    print(f"  Matched eval: {len(eval_data)} samples")

    if len(eval_data) == 0:
        # If test audio not in shard 0, use train split
        print("  No test audio in shard 0 — splitting train data for eval")
        np.random.seed(42)
        indices = np.random.permutation(len(train_data))
        n_eval = min(max_eval, len(train_data) // 5)
        eval_data = [train_data[i] for i in indices[:n_eval]]
        train_data = [train_data[i] for i in indices[n_eval:]]
        print(f"  Split: {len(train_data)} train, {len(eval_data)} eval")

    # Save to JSON for reproducibility
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in [("train", train_data), ("eval", eval_data)]:
        path = DATA_DIR / f"{name}_samples.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"  Saved {name}: {path}")

    return train_data, eval_data


def phase_baseline(eval_data: list[dict]) -> dict:
    """H1: Measure Whisper-small baseline WER."""
    print("\n" + "=" * 60)
    print("PHASE 1 (H1): BASELINE — Whisper-small on Sinhala")
    print("=" * 60)

    model, processor = load_whisper()
    result = evaluate_wer(model, processor, eval_data, label="H1: Baseline")

    # Save results
    out_dir = RESULTS_DIR / "H1_baseline" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    # Cleanup GPU
    del model
    torch.cuda.empty_cache()
    return result


def phase_finetune(train_data: list[dict], eval_data: list[dict], baseline_wer: float) -> dict:
    """H2: LoRA fine-tune and measure WER improvement."""
    print("\n" + "=" * 60)
    print("PHASE 2 (H2): LoRA FINE-TUNE")
    print("=" * 60)

    model, processor = load_whisper()
    model = add_lora(model)

    # Fine-tune
    adapter_dir = str(ADAPTERS_DIR / "v001_finetune")
    finetune_lora(model, processor, train_data, epochs=3, output_dir=adapter_dir)

    # Evaluate
    result = evaluate_wer(model, processor, eval_data, label="H2: After LoRA fine-tune")
    result["baseline_wer"] = baseline_wer
    result["wer_delta"] = round(result["wer"] - baseline_wer, 4)
    result["improved"] = result["wer"] < baseline_wer

    # Save adapter
    model.save_pretrained(adapter_dir)
    print(f"  Adapter saved to {adapter_dir}")

    # Save results
    out_dir = RESULTS_DIR / "H2_finetune" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    del model
    torch.cuda.empty_cache()
    return result


def phase_corrections(train_data: list[dict], eval_data: list[dict],
                      finetune_wer: float) -> dict:
    """H3: Simulate corrections with EWC."""
    print("\n" + "=" * 60)
    print("PHASE 3 (H3): CORRECTION LOOP WITH EWC")
    print("=" * 60)

    # Load fine-tuned model
    adapter_dir = str(ADAPTERS_DIR / "v001_finetune")
    model, processor = load_whisper()
    model = PeftModel.from_pretrained(model, adapter_dir)
    # Enable training on adapter weights
    for name, param in model.named_parameters():
        if "lora" in name.lower():
            param.requires_grad = True

    # Compute Fisher Information on eval data (represents "existing knowledge")
    ewc = EWCRegularizer(model)
    ewc.compute_fisher(model, processor, eval_data[:EWC_FISHER_SAMPLES])

    # Simulate corrections: take samples where the model gets it wrong
    print("\n  Finding samples to correct...")
    model.eval()
    corrections = []
    for s in train_data[:50]:  # Check first 50
        pred, conf = transcribe(model, processor, s["audio_path"])
        if pred.strip() != s["sentence"].strip():
            corrections.append({
                "audio_path": s["audio_path"],
                "wrong_text": pred,
                "correct_text": s["sentence"],
            })
            if len(corrections) >= 10:
                break

    print(f"  Found {len(corrections)} corrections to apply")
    if not corrections:
        print("  No corrections needed — model is surprisingly good!")
        return {"wer": finetune_wer, "corrections": 0}

    # Show corrections
    for i, c in enumerate(corrections[:3]):
        print(f"    [{i}] WRONG: {c['wrong_text'][:60]}")
        print(f"         RIGHT: {c['correct_text'][:60]}")

    # WER before corrections
    print("\n  Evaluating before corrections...")
    pre_result = evaluate_wer(model, processor, eval_data, label="Pre-correction")

    # Apply corrections with EWC
    print("\n  Applying corrections with EWC regularization...")
    avg_loss = correction_update(model, processor, corrections, ewc=ewc, steps=20)
    print(f"  Average correction loss: {avg_loss:.4f}")

    # WER after corrections
    print("\n  Evaluating after corrections...")
    post_result = evaluate_wer(model, processor, eval_data, label="Post-correction (EWC)")

    # Save adapter v002
    adapter_dir_v2 = str(ADAPTERS_DIR / "v002_corrected")
    model.save_pretrained(adapter_dir_v2)
    print(f"  Corrected adapter saved to {adapter_dir_v2}")

    result = {
        "pre_correction_wer": pre_result["wer"],
        "post_correction_wer": post_result["wer"],
        "wer_delta": round(post_result["wer"] - pre_result["wer"], 4),
        "corrections_applied": len(corrections),
        "ewc_lambda": EWC_LAMBDA,
        "avg_loss": round(avg_loss, 4),
        "no_forgetting": post_result["wer"] <= pre_result["wer"] * 1.05,  # <5% regression
    }

    out_dir = RESULTS_DIR / "H3_corrections" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    del model
    torch.cuda.empty_cache()
    return result


def phase_trajectory(all_results: list[dict]):
    """H4: Show the full bootstrap trajectory."""
    print("\n" + "=" * 60)
    print("PHASE 4 (H4): BOOTSTRAP TRAJECTORY")
    print("=" * 60)

    trajectory = []
    for r in all_results:
        trajectory.append({
            "stage": r.get("label", "unknown"),
            "wer": r.get("wer", r.get("post_correction_wer", None)),
        })

    print("\n  Stage                          WER")
    print("  " + "-" * 45)
    for t in trajectory:
        wer_str = f"{t['wer']*100:.1f}%" if t["wer"] is not None else "N/A"
        print(f"  {t['stage']:<32} {wer_str}")

    # Check monotonic decrease
    wers = [t["wer"] for t in trajectory if t["wer"] is not None]
    is_monotonic = all(wers[i] >= wers[i + 1] for i in range(len(wers) - 1))
    print(f"\n  Monotonic WER decrease: {'YES' if is_monotonic else 'NO'}")
    print(f"  Total improvement: {(wers[0] - wers[-1])*100:.1f}% absolute")

    # Save trajectory
    out_dir = RESULTS_DIR / "H4_trajectory" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "trajectory.json", "w") as f:
        json.dump({"trajectory": trajectory, "monotonic": is_monotonic}, f, indent=2)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Sinhala Voice Prototype")
    parser.add_argument("--phase", choices=["all", "data", "baseline", "finetune", "corrections"],
                        default="all")
    parser.add_argument("--max-eval", type=int, default=100, help="Max eval samples")
    parser.add_argument("--max-train", type=int, default=500, help="Max train samples")
    args = parser.parse_args()

    print("=" * 60)
    print("SINHALA VOICE PROTOTYPE — Continuous Learning Proof")
    print(f"Device: {DEVICE}")
    print(f"Model: {MODEL_NAME}")
    print("=" * 60)

    all_results = []

    # Phase 0: Data
    if args.phase in ("all", "data"):
        train_data, eval_data = phase_acquire_data(args.max_eval, args.max_train)
    else:
        # Load cached data
        train_data = json.loads((DATA_DIR / "train_samples.json").read_text(encoding="utf-8"))
        eval_data = json.loads((DATA_DIR / "eval_samples.json").read_text(encoding="utf-8"))

    if args.phase in ("all", "data"):
        if args.phase == "data":
            return  # Just download data

    # Phase 1: Baseline
    if args.phase in ("all", "baseline"):
        baseline = phase_baseline(eval_data)
        all_results.append(baseline)

    # Phase 2: Fine-tune
    if args.phase in ("all", "finetune"):
        if not all_results:
            baseline = json.loads(
                (RESULTS_DIR / "H1_baseline" / "results" / "metrics.json").read_text()
            )
        else:
            baseline = all_results[-1]
        ft_result = phase_finetune(train_data, eval_data, baseline["wer"])
        all_results.append(ft_result)

    # Phase 3: Corrections
    if args.phase in ("all", "corrections"):
        if not all_results:
            ft_result = json.loads(
                (RESULTS_DIR / "H2_finetune" / "results" / "metrics.json").read_text()
            )
        else:
            ft_result = all_results[-1]
        corr_result = phase_corrections(train_data, eval_data, ft_result["wer"])
        all_results.append({
            "wer": corr_result.get("post_correction_wer"),
            "label": "H3: Post-correction (EWC)",
            **corr_result,
        })

    # Phase 4: Trajectory
    if args.phase == "all" and len(all_results) >= 2:
        phase_trajectory(all_results)

    print("\n" + "=" * 60)
    print("PROTOTYPE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
