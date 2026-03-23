# H10: Model-based Candidate Rescoring

## Hypothesis
Scoring sampling candidates by Whisper's own sequence log-probability (teacher-forcing) selects better hypotheses than greedy decoding, closing the oracle gap without external models or APIs.

## Prediction
- Raw WER < 12% (better than greedy 13.56%)
- Normalized WER < 9.5% (better than beam 9.77%)
- The model's own confidence is a better selector than an LLM

## Method
1. Load existing H9 candidates (h9_candidates.json — 200 samples, 152 multi-candidate)
2. For each sample, encode audio once with Whisper encoder
3. For each candidate text, tokenize and run decoder forward pass (teacher-forcing)
4. Sum token log-probabilities → sequence log-probability
5. Select candidate with highest sequence log-prob (optionally length-normalized)
6. Evaluate WER vs greedy baseline and oracle

## Motivation
- H9 showed simple heuristics can't beat greedy, but oracle = 7.36%
- The model itself should know which candidates sound right — it generated them
- Teacher-forcing scoring is standard in ASR N-best rescoring
- Greedy maximizes locally; sequence-level scoring might find globally better paths
- Zero API cost, ~5 min GPU time (just forward passes, not generation)

## Success Criteria
- Raw WER < 13% (any improvement over greedy)
- Normalized WER < 10% (match or beat beam search)
