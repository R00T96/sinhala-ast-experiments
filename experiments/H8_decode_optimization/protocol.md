# H8: Decode Parameter Optimization

## Hypothesis
Beam search decoding (num_beams=5) and text normalization will reduce WER below the 13.5% greedy baseline, at zero training cost.

## Prediction
- Beam search: WER 11-12% (beam search explores more hypotheses, should find better decodings)
- Text normalization: WER drops from 13.56% to ~10.5% by removing punctuation/whitespace noise
- Combined: WER below 10%

## Method
1. Run community Whisper-Sinhala with beam_size=5 on 200 eval samples
2. Compare greedy vs beam search WER (raw and normalized)
3. Test additional decode params: temperature, repetition_penalty

## Motivation
- Discovery: community model uses greedy decoding by default (num_beams=None)
- Error analysis showed 30% of errors are punctuation-only — normalization is free improvement
- Zero GPU training cost — only inference parameter changes

## Success Criteria
- WER < 12% with beam search
- WER < 10% with normalization
