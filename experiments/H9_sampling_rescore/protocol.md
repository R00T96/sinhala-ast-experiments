# H9: Sampling + LLM Rescoring

## Hypothesis
Generating multiple ASR hypotheses via sampling, then using Claude API to select the most natural Sinhala, will outperform greedy and beam search decoding.

## Prediction
- WER < 12% (raw), < 9% (normalized) on 200 eval samples
- The LLM can successfully pick the best hypothesis from constrained candidates
- This avoids H7's failure mode: LLM can only choose from Whisper's outputs, not rewrite

## Method
1. For each sample, generate 15 hypotheses via sampling (T=0.7, top_k=50)
2. Deduplicate and keep unique variants
3. If only 1 variant (model is confident) → use it directly (skip API call)
4. If multiple variants → send to Claude API: "Which is the most natural Sinhala?"
5. Measure WER of selected hypothesis vs greedy baseline

## Motivation
- TTS round-trip showed sampling finds correct answers that greedy misses
- Sample #1: greedy=30% WER, best sampling=10% WER
- Original eval data (sample 5): greedy produced සුරු (wrong), sampling found සුළු (correct)
- H7 failed because LLM had unconstrained freedom to rewrite
- This constrains the LLM to Whisper's own hypothesis space

## Success Criteria
- Raw WER < 13% (better than greedy 13.56%)
- Normalized WER < 10% (better than beam 9.77%)
- API cost < $1 for 200 samples

## Cost Estimate
- ~70 samples will have multiple variants (based on H8 data: 130 perfect + ~62 single-variant)
- ~70 API calls × ~200 tokens each = ~14K tokens = ~$0.04
