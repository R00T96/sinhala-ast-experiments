# H11: KenLM N-gram Rescoring for Sinhala ASR

## Hypothesis

A KenLM n-gram language model trained on Sinhala text can rescore sampling
candidates to close the oracle gap (9.77% → 6.55% normalized WER).

## Prediction

- Normalized WER < 9.0% (closing at least 30% of the 3.2% oracle gap)
- KenLM selects better candidates than model log-prob rescoring (H10: 10.11%)

## Method

1. Download NSINA corpus (500K+ Sinhala news articles) from HuggingFace
2. Preprocess: extract text, one sentence per line, normalize
3. Train 5-gram KenLM model on the corpus
4. Score existing H9 sampling candidates using KenLM perplexity
5. Also try combined scoring: Whisper log-prob + KenLM score (weighted)
6. Compare against greedy, beam, model log-prob, and oracle

## Resources

- NSINA: `sinhala-nlp/NSINA` on HuggingFace (~500K articles)
- KenLM: `pip install kenlm` (CPU-only, no GPU needed)
- Existing candidates: `experiments/H9_sampling_rescore/results/h9_candidates.json`
- Zero GPU cost — all CPU

## Key Risk

NSINA is news text; our eval data is OpenSLR 52 (read speech). Domain mismatch
may limit LM effectiveness. But n-gram models are robust to domain shift for
basic fluency scoring.
