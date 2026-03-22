# H7: LLM-based ASR Error Correction

## Hypothesis
Sending Whisper's Sinhala transcription output through Claude API for error correction reduces WER below 10%, with zero GPU training cost.

## Prediction
- 20-40% relative WER improvement (13.5% → 8-11%)
- CER improvement from 3.4% → 2-3%
- Cost: ~$0.01-0.05 per sample (negligible for 200 eval samples)

## Method
1. Run community Whisper-Sinhala on all 200 eval samples, save (reference, prediction) pairs
2. Send each prediction through Claude API with a Sinhala correction prompt
3. Compute WER/CER before and after correction
4. Analyze which error types LLM corrects vs misses

## Rationale
- The community model at 13.5% WER makes mostly minor errors (character substitutions, missing/extra punctuation)
- LLMs have strong language modeling ability — they can spot grammatically/semantically unlikely sequences
- Zero GPU cost — pure API call, no training, no VRAM concerns
- This is the "language model decoding" approach but using a frontier LLM instead of an n-gram

## Config
- Model: claude-sonnet-4-20250514 (fast, cheap, good at text correction)
- Prompt: Sinhala-specific error correction with examples
- Batch: sequential API calls with rate limiting
- Eval: same 200 samples as H5/H6

## Success Criteria
- WER < 12% (any improvement over 13.5% baseline)
- No degradation on samples that were already correct
