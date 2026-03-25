# Sinhala Voice Prototype

A proof-of-concept for continuously-learning Sinhala Automatic Speech Recognition (ASR) on consumer hardware, using Whisper-small with LoRA adapters and Elastic Weight Consolidation (EWC) for online correction without catastrophic forgetting.

> **Research question:** Can a Whisper-small model with LoRA adapters learn Sinhala ASR from minimal seed data and continuously improve through human corrections, using EWC to prevent catastrophic forgetting — all on consumer hardware (Quadro P620, 4 GB VRAM)?

**Short answer: Yes.**

---

## Key Results

| Stage | WER | CER |
|---|---|---|
| Whisper-small baseline (no fine-tuning) | 256.1% | 375.9% |
| After LoRA fine-tuning (~1 hr data) | 74.3% | 25.0% |
| After online EWC corrections | 70.9% | — |

- **72.3% relative WER reduction** across the full pipeline
- Monotonic improvement confirmed across all stages (H4)
- No catastrophic forgetting observed with EWC enabled (H3)

---

## Hypotheses Tested

| ID | Statement | Status |
|---|---|---|
| H1 | Whisper-small has non-trivial Sinhala capability out of the box (WER < 80%) | Refuted |
| H2 | LoRA fine-tuning on <1 hr Sinhala data measurably reduces WER (>5% absolute) | Confirmed |
| H3 | Online corrections with EWC improve targeted words without degrading overall WER | Confirmed |
| H4 | Full bootstrap loop shows monotonic WER decrease | Confirmed |

See `experiments/` for full protocols and results for H1–H11.

---

## Project Structure

```
sinhala-voice-prototype/
├── src/sinhala_voice/       # Core Python package
├── experiments/             # Per-hypothesis experiment folders (H1–H11)
│   ├── H1_baseline/
│   ├── H2_lora_finetune/
│   ├── H3_ewc_corrections/
│   └── ...
├── adapters/                # Saved LoRA adapter checkpoints
├── data/                    # Train/eval sample manifests (JSON)
├── findings/                # Consolidated research findings
├── literature/              # Reference papers and notes
├── to_human/                # Progress reports (HTML) and audio samples
├── research-state.yaml      # Live research state tracker
└── pyproject.toml
```

---

## Setup

Requires Python 3.11+ and CUDA 12.x.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\python -m pip install -e .
# macOS/Linux:
source .venv/bin/activate && pip install -e .
```

> **Note:** Use `.venv/Scripts/python` directly on Windows — do **not** use `uv run` due to a CUDA override issue.

### Dependencies

- `torch >= 2.2.0` + `torchaudio`
- `transformers >= 4.40.0`
- `peft >= 0.10.0` (LoRA)
- `datasets >= 2.18.0`
- `jiwer >= 3.0.0` (WER/CER evaluation)
- `librosa`, `soundfile`, `accelerate`, `evaluate`

---

## Hardware

Developed and tested on:
- **GPU:** NVIDIA Quadro P620 (4 GB VRAM)
- **RAM:** 32 GB
- **OS:** Windows 10 Enterprise
- **CUDA:** 12.8 / PyTorch 2.6.0+cu124

---

## Data

Primary dataset: [OpenSLR 52](https://www.openslr.org/52/) — Sinhala speech corpus (~155K samples, FLAC + TSV manifests).

---

## Status

`concluding` — all hypotheses tested. See `research-state.yaml` for full details.
