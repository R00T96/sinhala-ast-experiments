# Literature Survey — Sinhala ASR with Pre-trained Speech Representations

## Key Models

### Meta MMS (Massively Multilingual Speech)
- **Paper:** Pratap et al., "Scaling Speech Technology to 1,000+ Languages" (2023)
- **URL:** https://arxiv.org/abs/2305.13516
- **Key finding:** wav2vec2-based, pre-trained on 4.5M hours across 1,400+ languages. Sinhala (`sin`) supported with per-language adapters (~2.5M params each). CTC-based decoding.
- **HuggingFace:** `facebook/mms-1b-all` (ASR), `facebook/mms-1b` (base encoder)
- **Relevance:** PRIMARY — already has Sinhala adapter, fits in 4GB VRAM

### wav2vec 2.0
- **Paper:** Baevski et al., "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations" (2020)
- **URL:** https://arxiv.org/abs/2006.11477
- **Key finding:** Self-supervised contrastive learning on raw audio. 10 minutes of labeled data + pre-trained model achieves ~5% WER on LibriSpeech (English).
- **Relevance:** Foundation architecture for MMS

### HuBERT
- **Paper:** Hsu et al., "HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units" (2021)
- **Key finding:** Uses offline k-means clustering for pseudo-labels, masked prediction. Outperforms wav2vec2 on SUPERB benchmark.
- **Relevance:** Alternative representation; no Sinhala-specific models found

### Wav2Vec2-BERT (w2v-BERT 2.0)
- **HuggingFace:** `facebook/w2v-bert-2.0`
- **Key finding:** 580M param Conformer-based encoder, 4.5M hours, 143+ languages. CTC-based, 10-30x faster than Whisper.
- **Relevance:** Strong alternative to MMS if Sinhala is confirmed in training data

### Multistage Fine-tuning for Low-Resource ASR
- **Paper:** arxiv 2411.04573 (November 2024)
- **Key finding:** Fine-tune on related high-resource language first (Hindi/Tamil), then target language. 4.5% absolute WER reduction over direct fine-tuning.
- **Relevance:** Could apply after MMS baseline — Hindi intermediate step

### Wav2Small: Knowledge Distillation
- **Paper:** arxiv 2408.13920 (August 2024)
- **Key finding:** Distills wav2vec2 to 72K-parameter student model. 60KB model, 9MB RAM. Extreme compression for edge deployment.
- **Relevance:** Future optimization path

### LoRA-INT8 Whisper for Edge Devices
- **Paper:** PMC12431075 (2025)
- **Key finding:** LoRA + INT8 quantization on Whisper for Cantonese (low-resource). Demonstrates pipeline works on consumer hardware.

## Existing Sinhala Models on HuggingFace

| Model | Base | WER | Notes |
|-------|------|-----|-------|
| `Lingalingeswaran/whisper-small-sinhala_v3` | whisper-small | 46.5% | Best community WER |
| `L-Inuri/whisper-sinhala-asr-test` | whisper-small | 52.6% | 950 training steps |
| `Ransaka/whisper-tiny-sinhala-20k` | whisper-tiny | 93.0% | Unusable |
| `facebook/mms-1b-all` (sin adapter) | MMS-1b | Unknown | Pre-trained, zero-shot |

## Biological Analogies (Cognitive Science)

- 1-year-old: ~3,000 hours audio exposure, pre-trained brain architecture (evolved auditory cortex)
- Perceptual narrowing (6-12 months): universal phoneme perception narrows to native language = fine-tuning pre-trained model
- Parrot vocal motor map: discrete "phonetic keyboard" in brain = codebook in wav2vec2/HuBERT
- BabyLM Challenge: models trained on child-directed speech (100M words) outperform trillion-word models on grammar
- Vong et al. (Science 2024): 61 hours of child headcam video + 37K utterances = 61.6% word-referent accuracy
