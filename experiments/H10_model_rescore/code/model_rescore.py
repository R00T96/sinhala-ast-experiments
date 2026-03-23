"""
H10: Model-based Candidate Rescoring.

Score H9 sampling candidates using Whisper's own sequence log-probability.
Teacher-forcing forward pass: encode audio once, score each candidate text.

Pick the highest log-prob candidate — uses model's own acoustic-linguistic
knowledge instead of an external LLM.
"""

import json
import os
import re
import sys
import time
from pathlib import Path

import jiwer
import soundfile as sf
import torch
import torch.nn.functional as F

os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
H9_RESULTS = ROOT / "experiments" / "H9_sampling_rescore" / "results"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_eval_samples():
    eval_file = DATA_DIR / "eval_200_samples.json"
    if not eval_file.exists():
        eval_file = DATA_DIR / "eval_samples.json"
    with open(eval_file, encoding="utf-8") as f:
        samples = json.load(f)
    valid = [s for s in samples if Path(s["audio_path"]).exists()]
    return valid


def norm(t):
    t = re.sub(r'[.,!?;:"\'-]', '', t)
    return re.sub(r'\s+', ' ', t).strip()


def score_candidates(model, processor, device, audio, candidates):
    """Score each candidate text using teacher-forcing log-probability.

    Returns list of (candidate_text, log_prob, length_normed_log_prob).
    """
    # Encode audio once
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)

    with torch.no_grad():
        encoder_output = model.get_encoder()(inputs)

    scores = []
    for text in candidates:
        # Tokenize the candidate
        # Whisper uses forced_decoder_ids for language/task tokens
        # We need to prepend the decoder start tokens
        token_ids = processor.tokenizer.encode(text, add_special_tokens=False)

        # Build decoder input: <|startoftranscript|> <|si|> <|transcribe|> <|notimestamps|> + text tokens
        forced = model.config.forced_decoder_ids or []
        prefix_ids = [model.config.decoder_start_token_id]
        for _, tok_id in forced:
            prefix_ids.append(tok_id)

        # Full sequence: prefix + text tokens + eos
        eos_id = model.config.eos_token_id
        full_ids = prefix_ids + token_ids + [eos_id]
        decoder_input = torch.tensor([full_ids[:-1]], device=device)  # shift right
        labels = torch.tensor([full_ids[1:]], device=device)  # targets

        with torch.no_grad():
            outputs = model(
                encoder_outputs=(encoder_output,),
                decoder_input_ids=decoder_input,
            )
            logits = outputs.logits  # (1, seq_len, vocab_size)

        # Compute per-token log-probs
        log_probs = F.log_softmax(logits, dim=-1)

        # Gather log-probs for the target tokens
        # Only score the text tokens (skip prefix scoring)
        prefix_len = len(prefix_ids) - 1  # -1 because decoder_input is shifted
        text_log_probs = []
        for i in range(prefix_len, len(full_ids) - 1):
            token_id = labels[0, i].item()
            token_lp = log_probs[0, i, token_id].item()
            text_log_probs.append(token_lp)

        total_lp = sum(text_log_probs)
        n_tokens = len(text_log_probs)
        normed_lp = total_lp / n_tokens if n_tokens > 0 else float("-inf")

        scores.append((text, total_lp, normed_lp, n_tokens))

    return scores


def main():
    print("=" * 70, flush=True)
    print("H10: Model-based Candidate Rescoring", flush=True)
    print("=" * 70, flush=True)

    # Load H9 candidates
    cand_file = H9_RESULTS / "h9_candidates.json"
    with open(cand_file, encoding="utf-8") as f:
        candidates = json.load(f)
    multi = sum(1 for c in candidates if c["num_unique"] > 1)
    print(f"Loaded {len(candidates)} samples, {multi} multi-candidate", flush=True)

    # Load eval samples for audio paths
    samples = load_eval_samples()
    print(f"Loaded {len(samples)} eval samples with audio", flush=True)

    # Load model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    model_id = "Lingalingeswaran/whisper-small-sinhala_v3"
    print(f"Loading {model_id}...", flush=True)
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    print(f"Model on {device}, GPU: {torch.cuda.memory_allocated()/1e6:.0f} MB", flush=True)

    # Score all candidates
    results = []
    total_time = 0

    for i, item in enumerate(candidates):
        audio_path = samples[i]["audio_path"]
        audio, sr = sf.read(audio_path)
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        t1 = time.time()
        scored = score_candidates(model, processor, device, audio, item["candidates"])
        elapsed = time.time() - t1
        total_time += elapsed

        # Select by total log-prob
        best_total = max(scored, key=lambda x: x[1])
        # Select by length-normalized log-prob
        best_normed = max(scored, key=lambda x: x[2])

        results.append({
            "index": i,
            "reference": item["reference"],
            "greedy": item["greedy"],
            "candidates": item["candidates"],
            "num_unique": item["num_unique"],
            "selected_total_lp": best_total[0],
            "selected_normed_lp": best_normed[0],
            "scores": [{"text": s[0], "total_lp": round(s[1], 3), "normed_lp": round(s[2], 3), "n_tokens": s[3]} for s in scored],
            "time_s": round(elapsed, 2),
        })

        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(candidates)}] avg {total_time/(i+1):.2f}s/sample", flush=True)

    print(f"\nScoring complete: {total_time:.0f}s total, {total_time/len(candidates):.2f}s/sample", flush=True)
    print(f"Peak GPU: {torch.cuda.max_memory_allocated()/1e6:.0f} MB", flush=True)

    # Evaluate strategies
    refs = [r["reference"] for r in results]
    refs_norm = [norm(r) for r in refs]

    strategies = {
        "Greedy": [r["greedy"] for r in results],
        "Total log-prob": [r["selected_total_lp"] for r in results],
        "Normed log-prob": [r["selected_normed_lp"] for r in results],
        "Oracle": [min(r["candidates"], key=lambda c: jiwer.wer([r["reference"]], [c])) for r in results],
    }

    print("\n" + "=" * 70, flush=True)
    print("RESULTS", flush=True)
    print("=" * 70, flush=True)
    print(f"{'Strategy':<25} {'WER(raw)':>9} {'WER(norm)':>10} {'CER':>7} {'Imp':>5} {'Deg':>5}", flush=True)
    print("-" * 62, flush=True)

    summary = {}
    for name, hyps in strategies.items():
        hyps_norm = [norm(h) for h in hyps]
        wer_raw = jiwer.wer(refs, hyps) * 100
        wer_n = jiwer.wer(refs_norm, hyps_norm) * 100
        cer = jiwer.cer(refs, hyps) * 100

        greedy_hyps = [r["greedy"] for r in results]
        improved = degraded = 0
        for j in range(len(results)):
            g = jiwer.wer([refs[j]], [greedy_hyps[j]])
            s = jiwer.wer([refs[j]], [hyps[j]])
            if s < g:
                improved += 1
            elif s > g:
                degraded += 1

        marker = " *" if wer_raw < 13.56 and name not in ("Oracle", "Greedy") else ""
        print(f"{name:<25} {wer_raw:>8.2f}% {wer_n:>9.2f}% {cer:>6.2f}% {improved:>5} {degraded:>5}{marker}", flush=True)

        summary[name] = {
            "wer_raw": round(wer_raw, 2),
            "wer_norm": round(wer_n, 2),
            "cer_raw": round(cer, 2),
            "improved": improved,
            "degraded": degraded,
        }

    print(f"\n* = beats greedy baseline", flush=True)

    # Save
    out_file = RESULTS_DIR / "h10_model_rescore.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "summary": summary,
            "total_time_s": round(total_time, 1),
            "avg_time_s": round(total_time / len(results), 2),
            "results": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
