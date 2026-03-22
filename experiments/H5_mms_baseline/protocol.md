# H5: MMS-1b-all Sinhala Baseline (Zero-shot)

## Hypothesis
MMS-1b-all with pre-trained Sinhala adapter achieves lower WER than our Whisper-LoRA (74.3%) with ZERO additional training.

## Prediction
WER < 60%. MMS was pre-trained on 1,400+ languages including Sinhala. The Sinhala adapter was trained on actual Sinhala speech data. This should outperform our 2K-sample LoRA fine-tune.

## Why
MMS uses CTC decoding (no autoregressive error propagation) and was specifically designed for low-resource multilingual ASR. The biological analogy: this model "grew up hearing" Sinhala, while our Whisper model had to learn it from scratch.

## Method
1. Load `facebook/mms-1b-all` with `target_lang="sin"`
2. Run inference on same 200 eval samples used for H1-H4
3. Compute WER and CER using jiwer
4. Compare to baselines: Whisper-raw (256.1%), Whisper-LoRA (74.3%)

## Constraints
- Must fit in 4GB VRAM (inference only, should be ~2GB in fp16)
- Same eval set as Phase 1 for fair comparison
- No training — pure zero-shot evaluation

## Success criteria
- WER < 74.3% (beats our best Phase 1 result)
- Stretch: WER < 50% (approaches community Whisper-Sinhala fine-tunes)
