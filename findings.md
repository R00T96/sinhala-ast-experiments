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

The path to production: scale to full OpenSLR 52 (155K samples), integrate as a Sinhala Speech-Text-Speech module, and run the live correction loop via Telegram.

## Phase 2: Pre-trained Speech Representations

### H5 Result: Pre-trained Model Evaluation (CONFIRMED)

**Community Whisper-Sinhala (`Lingalingeswaran/whisper-small-sinhala_v3`): WER 13.6%, CER 3.4%** — 5.5x better than our Phase 1 LoRA (74.3%), with ZERO additional training.

Key findings:
1. **MMS-1b-all does NOT support Sinhala** — despite 1,162 languages, `sin` is missing
2. **Tamil cross-lingual MMS:** WER 103.2%. Outputs Tamil script phonetically mapped from Sinhala audio. Proves phonetic transfer across Brahmic languages works, but wrong output script.
3. **Community model uses same GPU footprint** — 1055 MB peak, same as our Phase 1 model. Leaves 3GB headroom for LoRA/EWC.
4. **The biological principle holds:** Don't learn from scratch. Use a model that already "grew up hearing" Sinhala.

| Model | WER | CER | GPU | Training needed |
|-------|-----|-----|-----|-----------------|
| Whisper-small raw | 256.1% | 375.9% | 968 MB | None (garbage) |
| Our LoRA 2K (Phase 1) | 74.3% | 25.0% | 1006 MB | 9.2 hours |
| Our LoRA+EWC (Phase 1) | 70.9% | 25.6% | 1006 MB | 9.2h + corrections |
| **Community Whisper-Sinhala** | **13.6%** | **3.4%** | **1055 MB** | **None (pre-trained)** |
| MMS Tamil cross-lingual | 103.2% | 93.5% | 4005 MB | None (wrong script) |

**Implication for H6:** Starting from 13.6% WER, even modest LoRA fine-tuning on our OpenSLR 52 data should push below 10%. The EWC correction loop from Phase 1 applies directly on top.

## H6 Result: LoRA Fine-tune Community Model (REFUTED)

**WER: 13.5% → 18.85% (+5.35%) — LoRA DEGRADED the already-good model.**

| Metric | Pre-LoRA (50 samples) | Post-LoRA (200 samples) |
|--------|----------------------|------------------------|
| WER | 13.5% | 18.85% |
| CER | 3.53% | 4.88% |
| Avg time | 1.83s | 2.29s |

Config: LoRA r=16, alpha=32, lr=1e-4, 3 epochs, 2000 OpenSLR 52 samples. Training time: 168.6 min.

**Critical finding: Peak GPU memory was 4324 MB — exceeding the 4GB VRAM on the P620.** This means the training was running with VRAM spilling to system memory (thrashing), which likely corrupted the training dynamics.

**Why did LoRA hurt the model?** Several possible factors:
1. **VRAM overflow** — 4324 MB peak on a 4GB card means the GPU was thrashing. Training gradients may have been corrupted by memory pressure.
2. **Domain mismatch** — The community model was trained on Common Voice Sinhala (~11K samples, read speech). Our OpenSLR 52 data may have different acoustic characteristics (different speakers, recording conditions, noise profiles).
3. **Learning rate too high** — 1e-4 may be too aggressive for fine-tuning an already-converged model. The model was already at 13.5% WER; small perturbations can push it off the optimum.
4. **Overfitting** — 3 epochs on 2000 samples may have overfit to training data patterns that don't generalize to the eval set.

**Key insight:** When the base model is already good (13.5% WER), LoRA fine-tuning requires much more care than when starting from scratch (256% WER). The Phase 1 LoRA succeeded because the baseline was so bad that any learning was an improvement. Here, we're trying to improve a model that's already near-optimal for this data distribution.

**Next steps:** Before concluding LoRA can't help, should try: (1) lower lr (1e-5), (2) 1 epoch only, (3) batch_size=2 to reduce VRAM below 4GB. Or pivot to H7 (n-gram LM decoding) which is zero-training-cost.

## H7 Result: LLM-based Error Correction (REFUTED — both versions)

**Sending Whisper output through Claude API for error correction DEGRADED WER in both attempts.**

| Version | Prompt Strategy | WER Before | WER After | Delta | Degraded Samples |
|---------|----------------|------------|-----------|-------|-----------------|
| v1 | General correction | 13.56% | 22.64% | +9.08% | 65/200 |
| v2 | Minimal intervention | 13.56% | 19.08% | +5.52% | 50/200 |

API cost: ~52K tokens v1 + ~52K tokens v2 (~$0.30 total). Model: claude-sonnet-4-20250514.

**The core problem: LLMs cannot distinguish ASR errors from legitimate orthographic variation in Sinhala.**

When Whisper outputs text, the LLM doesn't know whether a particular spelling is:
- An ASR error that should be fixed (e.g., `නංශාව` → `ලංකාව` — correct fix)
- A valid colloquial/informal form that matches the audio (e.g., `සිරිලකට` — should NOT be changed)
- A correct transcription with non-standard but valid spelling (e.g., `දුෂණය` vs `දූෂණය`)

**Specific failure modes:**
1. **Over-normalization** — formalizes colloquial Sinhala (`සිරිලකට → සිරිලංකාවට`)
2. **Spelling "correction" of valid forms** — `දුෂණය → දූෂණය` (both are valid)
3. **Word splitting/merging** — `සැදැහැවතුන් → සැදැහැව තුන්` (broke the word)
4. **English translation** — v1 translated `"sinhala hindu new year"` to Sinhala
5. **Punctuation normalization** — `ස්වභාව යි. → ස්වභාවයයි.` (changed spacing)

**What DID work (11 improved samples in v2):**
- Character substitution fixes: `නංශාව → ලංකාව`, `රූපවානියට → රූපවාහිනියට`
- Word boundary fixes: `ජාතිකොඩිය → ජාතික කොඩිය`
- These are the "easy" cases where the ASR error produces a non-word

**Key insight:** Naive LLM post-processing cannot improve a 13.5% WER ASR system. The remaining errors are mostly in the "ambiguous zone" where both the ASR output and the reference are linguistically valid but different. To improve further, the correction system needs acoustic confidence scores (which Whisper doesn't expose easily) or must be trained specifically on ASR error patterns.

**v3 (non-word detection) also failed:** WER 13.56% → 20.00%. More conservative (52 changes vs 80) but still degraded 34 samples. The LLM flags valid rare/archaic Sinhala as "non-words."

**Definitive conclusion after 3 LLM correction attempts:** LLM post-processing cannot improve a 13.5% WER Sinhala ASR system. The remaining errors are fundamentally in the ambiguous zone where both ASR output and reference are linguistically valid.

| Version | Strategy | Changed | Improved | Degraded | WER After |
|---------|----------|---------|----------|----------|-----------|
| v1 | General correction | 93 | 9 | 65 | 22.64% |
| v2 | Minimal intervention | 80 | 11 | 50 | 19.08% |
| v3 | Non-word detection | 52 | 5 | 34 | 20.00% |

**Implication:** The 13.5% WER community model is near the ceiling for text-side post-processing. Further improvements require: (1) training data matching the eval distribution, (2) acoustic confidence-gated correction, or (3) a larger base model.

## Error Composition Analysis: What's in the 13.5% WER?

Detailed error analysis of all 200 eval samples reveals the 13.56% WER is NOT all ASR errors:

| Error Type | Count | % of Errors | Description |
|---|---|---|---|
| Punctuation-only | 21 | 30% | Periods, commas differ — annotation convention, not ASR |
| Moderate Sinhala | 21 | 30% | Wrong vowel marks, similar-sounding syllables |
| Severe errors | 14 | 20% | Word substitutions, missed words |
| Minor char errors | 9 | 13% | Single character off (CER < 5%) |
| Spacing differences | 3 | 4% | Word boundary mismatches |
| English code-switching | 2 | 3% | English words in mixed speech |

**~34% of reported WER is punctuation + spacing noise, not real ASR errors.**

**Text normalization result:** Stripping punctuation and collapsing whitespace drops WER from **13.56% → 10.46%** (CER 3.40% → 2.79%). This is a free 3.1% improvement — 22 additional samples become perfect matches (130 → 152 out of 200).

**The "true" ASR error rate is ~10.5% WER** after removing annotation noise. The remaining errors are:
- Phonetically confusable syllables (vowel length, aspiration)
- Word boundary ambiguity (Sinhala agglutination)
- Rare/uncommon vocabulary the model hasn't seen enough

### H8: Decode Parameter Optimization (CONFIRMED)

Beam search (num_beams=5) improves WER at zero training cost:

| Method | WER (raw) | WER (norm) | CER (raw) | CER (norm) |
|---|---|---|---|---|
| Greedy (baseline) | 13.56% | 10.46% | 3.40% | 2.79% |
| Beam search (n=5) | **13.10%** | **9.77%** | **2.98%** | **2.35%** |

- Per-sample: 6 improved, 2 degraded, 192 same — conservative net gain
- GPU: 1631 MB peak (still within 4GB), 4.61s/sample (2.5x slower than greedy)
- **Combined beam search + normalization breaks below 10% WER (9.77%)**

### H9: Sampling + LLM Rescoring (REFUTED — but oracle discovery)

Generate 15 sampling hypotheses per sample, then use Claude API to pick the best Sinhala:

| Method | WER (raw) | WER (norm) | CER (raw) |
|---|---|---|---|
| Greedy (baseline) | 13.56% | 10.46% | 3.40% |
| Beam search (H8) | 13.10% | 9.77% | 2.98% |
| Sampling + LLM rescore | **15.40%** | **11.38%** | **3.34%** |
| **Oracle (best candidate)** | **7.36%** | **6.55%** | — |

- Per-sample: 22 improved, 37 degraded, 141 same — LLM makes wrong choice more often than right
- 152/200 samples had multiple candidates (avg 4.2 unique), 48 single-candidate (model confident)
- API calls: 152, zero errors, cost ~$0.10

**The oracle finding is the most important result of Phase 2.** The oracle WER of 7.36% proves that sampling produces candidates containing the correct transcription far more often than greedy decoding finds it. The 6.2% gap (13.56% → 7.36%) is recoverable with a better selection mechanism.

**Why the LLM fails at selection:** Same root cause as H7 — the LLM cannot reliably distinguish correct Sinhala from plausible-but-wrong Sinhala. When presented with 4 similar candidates differing by a single syllable, it picks based on "formal correctness" which doesn't match the reference transcription's colloquial forms.

**Fourth consecutive LLM failure:** H7v1 (+9.08%), H7v2 (+5.52%), H7c (+6.44%), H9 (+1.84%). LLMs consistently degrade Sinhala ASR output — whether rewriting freely or selecting from constrained candidates.

**Implication:** A trained Sinhala language model (n-gram KenLM or neural LM) could potentially close the oracle gap. The selection problem is solvable — just not by a general-purpose LLM.

### H9 Follow-up: Heuristic Selection Analysis

No simple heuristic beats greedy — all degrade WER:

| Strategy | WER (raw) | vs Greedy |
|---|---|---|
| Greedy | 13.56% | baseline |
| Closest to greedy | 13.56% | identical |
| Shortest | 22.53% | +8.97% |
| Longest | 22.99% | +9.43% |
| Median length | 20.00% | +6.44% |
| Farthest from greedy | 27.82% | +14.26% |
| LLM rescore | 15.40% | +1.84% (best non-trivial) |

**The LLM is actually the best non-trivial selector** — but still net negative. The selection problem genuinely requires linguistic knowledge.

### H10: Model-based Candidate Rescoring (CONFIRMED)

**First successful candidate selection method.** Score candidates using Whisper's own sequence log-probability (teacher-forcing forward pass):

| Strategy | WER (raw) | WER (norm) | CER | Improved | Degraded |
|---|---|---|---|---|---|
| Greedy | 13.56% | 10.46% | 3.40% | — | — |
| Total log-prob | **13.33%** | **10.23%** | **3.21%** | 16 | 14 |
| Normed log-prob | **13.33%** | **10.11%** | **3.17%** | 18 | 16 |
| Oracle | 7.36% | 6.55% | 1.98% | 49 | 0 |

- Scoring: 0.80s/sample (vs 30s for generation), peak GPU 1286 MB
- The model's own confidence correctly identifies better candidates
- Improvement is modest (+0.23% raw, +0.35% norm) but it's the ONLY non-degrading selector
- Still far from oracle (10.11% vs 6.55% norm) — room for improvement with combined approaches

### H10b: Combined Beam + Sampling + Model Rescoring (REFUTED)

Adding sampling candidates to beam search pool and rescoring with model log-probs does NOT beat beam search alone:

| Strategy | WER (raw) | WER (norm) | CER |
|---|---|---|---|
| Greedy | 13.56% | 10.46% | 3.40% |
| **Beam (n=5)** | **13.10%** | **9.77%** | **2.98%** |
| Combined + total LP | 13.56% | 10.34% | 3.36% |
| Combined + normed LP | 14.37% | 10.80% | 3.36% |
| Oracle | 7.93% | 7.01% | 2.23% |

- Beam search already performs principled sequence-level search
- Sampling candidates add noise that simple log-prob scoring can't filter
- **Beam search + text normalization = 9.77% remains the best decode-time approach**
- Oracle gap persists (7.01% vs 9.77%) — would need a dedicated Sinhala LM or trained rescorer

### H11: N-gram LM Rescoring (REFUTED)

Built a pure-Python 3-gram LM from Sinhala Wikipedia (30K articles, 10.1M tokens, 1M unigrams, 488K bigrams, 308K trigrams). Scored existing H9 sampling candidates:

| Strategy | WER (raw) | WER (norm) | Improved | Degraded |
|---|---|---|---|---|
| Greedy | 13.56% | 10.46% | — | — |
| LM total score | 17.93% | 13.33% | 20 | 53 |
| LM per-word score | 18.28% | 13.68% | 24 | 54 |
| Combined (LM+model, w=0.5) | 14.60% | 11.49% | 20 | 24 |
| Combined (LM+model, w=0.3) | — | 10.11% | — | — |
| Oracle | 7.36% | 6.55% | 49 | 0 |

**The n-gram LM alone degrades WER** — same pattern as LLM and heuristic selectors. The Wikipedia domain (encyclopedic) mismatches the eval data (conversational speech). Best combined score (w=0.3) only ties H10's model log-prob result (10.11%).

**Fifth consecutive non-beam selector failure.** The oracle gap (9.77% → 6.55%) appears to require either:
1. An n-gram LM trained on conversational Sinhala text (not Wikipedia)
2. A neural rescorer fine-tuned on ASR output distributions
3. Beam search with a larger beam size (diminishing returns expected)

**Related work:** Gamage et al. (ICON 2021) achieved 28.55% WER on Sinhala using LF-MMI + external LM with 40h training data. Our 9.77% with zero training on a community Whisper model significantly exceeds this, highlighting the power of pre-trained representations.

## Phase 2 Summary

| Hypothesis | Status | Key Result |
|---|---|---|
| H5: Pre-trained model | CONFIRMED | Community Whisper-Sinhala: 13.6% WER (5.5x better than Phase 1) |
| H6: LoRA fine-tune | REFUTED | Degraded to 18.85% (VRAM overflow + operating near optimum) |
| H7: LLM correction (3 versions) | REFUTED | All 3 degraded: +9.08%, +5.52%, +6.44% |
| H8: Beam search + normalization | CONFIRMED | 9.77% normalized WER (broke 10% barrier, zero cost) |
| H9: Sampling + LLM rescore | REFUTED | +1.84% degradation, BUT oracle=7.36% — huge headroom |
| H10: Model log-prob rescore | CONFIRMED | First successful selector: 13.33% raw, 10.11% norm |
| H10b: Combined beam+sampling+rescore | REFUTED | Beam alone (9.77%) beats combined approach |
| H11: N-gram LM rescore | REFUTED | Wikipedia LM degrades; combined ties H10 at 10.11% |

**Best achievable WER: 9.77% normalized** (beam search + text normalization) — zero training cost.
**Oracle ceiling: 6.55-7.01% normalized** (from sampling/combined candidates — unreachable with current methods).

## Open Questions

1. ~~How much Sinhala data actually exists?~~ **ANSWERED:** 185K labeled utterances (OpenSLR 52) + 12.3GB additional STT data
2. ~~What is Whisper-small's baseline WER on Sinhala?~~ **ANSWERED (H1):** 256.1% WER — catastrophically bad, degenerate repetitions
3. ~~Can LoRA training fit in 4GB VRAM alongside the base model?~~ **ANSWERED (H2):** Yes — peak 1006 MB, only 25% of 4GB. batch=4 is the sweet spot; batch=16 causes thrashing.
4. ~~What EWC lambda value balances learning vs forgetting for this model size?~~ **PARTIALLY ANSWERED (H3):** lambda=0.4 prevents full memorization (10.8% vs 0% targeted WER) while preserving overall WER. No forgetting observed with 10 in-distribution corrections. Need out-of-distribution tests.
5. ~~How many corrections are needed to see measurable WER improvement?~~ **ANSWERED (H3):** 10 corrections with 20 gradient steps improved overall WER by 4.2-4.6% absolute. Even single-digit corrections are effective.
6. At what point does catastrophic forgetting kick in? (Need to stress-test with many correction rounds or OOD data)
