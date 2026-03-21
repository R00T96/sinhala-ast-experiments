# Findings

## Current Understanding

**ALL HYPOTHESES TESTED. Prototype validates the full continuous learning loop.**

The Sinhala ASR landscape is significantly better than initially estimated:
- OpenSLR 52 provides **185K labeled utterances** (FLAC + Sinhala transcriptions), publicly available with no authentication
- 22 Sinhala-related datasets found on HuggingFace, including a 12.3GB STT corpus and a 1.7GB multi-speaker TTS corpus
- The "start from alphabet" approach (Stages 0-1 in BOOTSTRAP.md) is now a fallback, not the starting point

The compute environment is confirmed viable:
- PyTorch 2.6.0+cu124 runs on Quadro P620 with full CUDA support
- Whisper-small (244M params) will consume ~250-500MB VRAM at inference, leaving 3.5GB for LoRA training
- Combined inference + training budget estimated at ~2.1GB — well within the 4GB envelope

## Patterns and Insights

### Dataset Access Pattern (HuggingFace 2026)
- HF `datasets` v4.8+ breaks backward compat — rejects loading scripts used by FLEURS, xtreme_s, etc.
- Common Voice datasets are gated (require auth token + license acceptance)
- **Workaround:** Download raw data from primary sources (OpenSLR) rather than relying on HF dataset loaders
- The `huggingface_hub` API (`HfApi.list_datasets`, `hf_hub_download`) works reliably for metadata + direct file download

### PyTorch CUDA on Windows with uv
- `uv pip install torch --index-url https://download.pytorch.org/whl/cu124` correctly installs CUDA build
- BUT `uv run` with pyproject.toml re-resolves torch from PyPI → CPU build, **overwriting** CUDA install
- **Workaround:** Use `.venv/Scripts/python` directly, never `uv run` for this project
- The `hatchling` build backend also requires explicit `[tool.hatch.build.targets.wheel]` config

### Sinhala Dataset Landscape (better than expected)
- NLPC-UOM (University of Moratuwa) maintains 15+ Sinhala NLP datasets on HuggingFace
- Code-switching dataset exists (`Sinhala-English-Code-Mixed-Code-Switched-Dataset`) — directly relevant to real Sinhala speech
- Multiple independent TTS datasets suggest an active Sinhala speech research community

## Lessons and Constraints

- Quadro P620 = 4GB VRAM. All models + training must fit in this envelope.
- PyTorch CUDA verified working. Use `.venv/Scripts/python`, NOT `uv run`.
- CUDA 12.8 hardware, cu124 torch build — compatible.
- Prototype must be a single application — no Docker, no queues, no Telegram.
- Goal: prove the learning loop works, not build a production system.
- OpenSLR 52 shards are ~900MB each, 16 shards total (~14GB). One shard sufficient for prototype.
- `PYTHONIOENCODING=utf-8` required on Windows for Sinhala text output to console.

## H1 Result: Whisper-small Baseline (REFUTED)

**WER: 256.1% | CER: 375.9%** — Whisper-small has essentially zero useful Sinhala ASR capability.

The model generates degenerate repetition loops: `න්න්න්` or `කින් කින් කින්`. This is a known Whisper failure mode when the language-specific acoustic mapping is untrained. The Sinhala language tokens exist in Whisper's vocabulary, but the decoder-to-acoustic alignment is missing.

Key numbers:
- 50 eval samples, all produced valid (non-empty) output
- Average inference time: 6.45s/sample on P620 (GPU memory: 968 MB for base model)
- Every single prediction was garbage — not a single recognizable Sinhala word

**Implication for H2:** The baseline is so low that even modest LoRA fine-tuning should show dramatic improvement. The >5% absolute WER reduction bar is trivially achievable if the model learns *anything*.

## H2 Result: LoRA Fine-tuning (IN PROGRESS)

### Run 1: 200 samples, 3 epochs
- WER: 256.1% → 153.6% (102.5% absolute improvement)
- CER: 375.9% → 367.5% (minimal change)
- Training loss: 6.49 → 4.40 (steady decrease)
- GPU memory: 975 MB → 1006 MB peak (massive headroom in 4GB budget)
- Training time: 16.5 min on P620

**The model is learning but hasn't crossed the coherence threshold.** Output went from `න්න්න්` repetitions to different character repetitions (`වුවුවු`, `වවવવ`). The decoder is shifting which tokens it repeats, but hasn't learned to produce varied sequences.

**Key insight:** 200 samples + 3 epochs is far too little for a from-scratch language mapping. Whisper-small's Sinhala knowledge is so weak that we need significantly more exposure.

### Run 2: 2000 samples, 5 epochs (CONFIRMED)
- **WER: 256.1% → 74.3% (181.9% absolute reduction)**
- **CER: 375.9% → 25.0%**
- Training loss: 6.49 → 0.36 (fully converged)
- Training time: 551 min (9.2 hours) on P620
- The model broke through the repetition collapse and now produces recognizable Sinhala

Sample outputs (post-training):
| Reference | Prediction |
|-----------|------------|
| අයෙත් සහෝ බොහොම ස්තූතියි | ආයෙත් සහෝ බෝම සිතුවිති |
| ඔය සන්නිවේදන කුළුණු වලින් | ඔවෙ සන්නිවේ දන කුළුණු වලින් |
| නීති උපාධිය සඳහා අධ්‍යාපන කටයුතු කරනවා | උහිති උවාදිය සඳහා අද්‍යාප්‍රණ කටිතු කරනවා |

**Key finding:** There is a sharp coherence threshold between 200 and 2000 training samples. Below it, the model repeats characters. Above it, it produces real Sinhala with phonetic errors. CER 25% means ~1 in 4 characters is wrong — mostly substitutions (ආ↔අ, බෝම↔බොහොම), not insertions/deletions.

## H3 Result: EWC Correction Loop (CONFIRMED)

10 corrections applied with 20 gradient steps each, tested with and without EWC (lambda=0.4):

| Metric | Pre-correction | No EWC | With EWC |
|--------|---------------|--------|----------|
| Overall WER | 75.5% | 71.3% (-4.2%) | 70.9% (-4.6%) |
| Targeted WER | 75.7% | **0.0%** | 10.8% |
| Targeted CER | 27.6% | **0.0%** | 8.4% |

**Key findings:**
1. **Corrections work immediately** — 10 samples + 20 steps = measurable improvement
2. **No catastrophic forgetting** — overall WER improved in both cases
3. **EWC regularizes** — prevents full memorization (10.8% vs 0% targeted) while giving slightly better overall WER
4. **Without EWC** achieves perfect memorization of corrections — useful for high-confidence corrections
5. The forgetting problem may only appear with many correction rounds or out-of-distribution data

**Implication:** The continuous learning loop is viable. Human corrections can be applied online with immediate effect. EWC is a safety net for when forgetting eventually occurs.

## H4 Result: Full Bootstrap Trajectory (CONFIRMED)

| Stage | WER | CER | Samples |
|-------|-----|-----|---------|
| Baseline (H1) | 256.1% | 375.9% | 0 |
| LoRA 200 samples | 153.6% | 367.5% | 200 |
| LoRA 2K samples (H2) | 74.3% | 25.0% | 2000 |
| +Corrections no-EWC (H3) | 71.3% | N/A | 2010 |
| +Corrections EWC (H3) | 70.9% | 25.6% | 2010 |

**Monotonic decrease: YES.** Every stage of the bootstrap loop strictly reduces WER.
Total improvement: 185.2% absolute, 72.3% relative.

## Conclusion

The prototype proves that Whisper-small + LoRA + EWC can:
1. Learn Sinhala ASR from scratch on a Quadro P620 (4GB VRAM)
2. Go from zero capability (256% WER) to recognizable transcription (71% WER) with 2000 samples
3. Improve through human corrections without catastrophic forgetting
4. Show monotonic improvement across the full learning pipeline

The path to production: scale to full OpenSLR 52 (155K samples), integrate as AVA skill module, and run the live correction loop via Telegram.

## Open Questions

1. ~~How much Sinhala data actually exists?~~ **ANSWERED:** 185K labeled utterances (OpenSLR 52) + 12.3GB additional STT data
2. ~~What is Whisper-small's baseline WER on Sinhala?~~ **ANSWERED (H1):** 256.1% WER — catastrophically bad, degenerate repetitions
3. ~~Can LoRA training fit in 4GB VRAM alongside the base model?~~ **ANSWERED (H2):** Yes — peak 1006 MB, only 25% of 4GB. batch=4 is the sweet spot; batch=16 causes thrashing.
4. ~~What EWC lambda value balances learning vs forgetting for this model size?~~ **PARTIALLY ANSWERED (H3):** lambda=0.4 prevents full memorization (10.8% vs 0% targeted WER) while preserving overall WER. No forgetting observed with 10 in-distribution corrections. Need out-of-distribution tests.
5. ~~How many corrections are needed to see measurable WER improvement?~~ **ANSWERED (H3):** 10 corrections with 20 gradient steps improved overall WER by 4.2-4.6% absolute. Even single-digit corrections are effective.
6. At what point does catastrophic forgetting kick in? (Need to stress-test with many correction rounds or OOD data)
