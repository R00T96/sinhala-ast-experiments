"""
H10b: Combined beam search + sampling + model rescoring.

Generate candidates from BOTH beam search and sampling, then
pick the best by Whisper's own sequence log-probability.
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
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_SAMPLES = 15
TEMPERATURE = 0.7
TOP_K = 50


def load_eval_samples():
    eval_file = DATA_DIR / "eval_200_samples.json"
    if not eval_file.exists():
        eval_file = DATA_DIR / "eval_samples.json"
    with open(eval_file, encoding="utf-8") as f:
        samples = json.load(f)
    return [s for s in samples if Path(s["audio_path"]).exists()]


def norm(t):
    t = re.sub(r'[.,!?;:"\'-]', '', t)
    return re.sub(r'\s+', ' ', t).strip()


def score_candidate(model, processor, device, encoder_output, text):
    """Score a single candidate using teacher-forcing log-prob."""
    token_ids = processor.tokenizer.encode(text, add_special_tokens=False)
    forced = model.config.forced_decoder_ids or []
    prefix_ids = [model.config.decoder_start_token_id]
    for _, tok_id in forced:
        prefix_ids.append(tok_id)

    eos_id = model.config.eos_token_id
    full_ids = prefix_ids + token_ids + [eos_id]
    decoder_input = torch.tensor([full_ids[:-1]], device=device)
    labels = torch.tensor([full_ids[1:]], device=device)

    with torch.no_grad():
        outputs = model(encoder_outputs=(encoder_output,), decoder_input_ids=decoder_input)
        logits = outputs.logits

    log_probs = F.log_softmax(logits, dim=-1)
    prefix_len = len(prefix_ids) - 1
    text_log_probs = []
    for i in range(prefix_len, len(full_ids) - 1):
        token_id = labels[0, i].item()
        text_log_probs.append(log_probs[0, i, token_id].item())

    total_lp = sum(text_log_probs)
    n_tokens = len(text_log_probs)
    normed_lp = total_lp / n_tokens if n_tokens > 0 else float("-inf")
    return total_lp, normed_lp, n_tokens


def main():
    print("=" * 70, flush=True)
    print("H10b: Combined Beam + Sampling + Model Rescoring", flush=True)
    print("=" * 70, flush=True)

    samples = load_eval_samples()
    print(f"Loaded {len(samples)} eval samples", flush=True)

    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    model_id = "Lingalingeswaran/whisper-small-sinhala_v3"
    print(f"Loading {model_id}...", flush=True)
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    print(f"Model on {device}, GPU: {torch.cuda.memory_allocated()/1e6:.0f} MB", flush=True)

    results = []
    total_time = 0

    for i, sample in enumerate(samples):
        audio, sr = sf.read(sample["audio_path"])
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        ref = sample.get("text", sample.get("sentence", ""))
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)

        t1 = time.time()

        with torch.no_grad():
            encoder_output = model.get_encoder()(inputs)

            # Greedy
            greedy_out = model.generate(inputs, language="si", task="transcribe", max_new_tokens=128)
            greedy_text = processor.batch_decode(greedy_out, skip_special_tokens=True)[0].strip()

            # Beam search (5 beams)
            beam_out = model.generate(inputs, language="si", task="transcribe", max_new_tokens=128, num_beams=5)
            beam_text = processor.batch_decode(beam_out, skip_special_tokens=True)[0].strip()

            # Sampling
            alternatives = set()
            alternatives.add(greedy_text)
            alternatives.add(beam_text)
            for _ in range(NUM_SAMPLES):
                out = model.generate(
                    inputs, language="si", task="transcribe", max_new_tokens=128,
                    do_sample=True, temperature=TEMPERATURE, top_k=TOP_K,
                )
                text = processor.batch_decode(out, skip_special_tokens=True)[0].strip()
                alternatives.add(text)

        # Score all candidates
        scored = []
        for text in sorted(alternatives):
            total_lp, normed_lp, n_tok = score_candidate(model, processor, device, (encoder_output,), text)
            scored.append({"text": text, "total_lp": round(total_lp, 3), "normed_lp": round(normed_lp, 3), "n_tokens": n_tok})

        best_total = max(scored, key=lambda x: x["total_lp"])
        best_normed = max(scored, key=lambda x: x["normed_lp"])

        elapsed = time.time() - t1
        total_time += elapsed

        results.append({
            "index": i,
            "reference": ref,
            "greedy": greedy_text,
            "beam": beam_text,
            "selected_total": best_total["text"],
            "selected_normed": best_normed["text"],
            "num_candidates": len(alternatives),
            "scores": scored,
            "time_s": round(elapsed, 2),
        })

        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(samples)}] avg {total_time/(i+1):.1f}s/sample", flush=True)

    print(f"\nComplete: {total_time:.0f}s total, {total_time/len(results):.1f}s/sample", flush=True)
    print(f"Peak GPU: {torch.cuda.max_memory_allocated()/1e6:.0f} MB", flush=True)

    # Evaluate
    refs = [r["reference"] for r in results]
    refs_norm = [norm(r) for r in refs]

    strategies = {
        "Greedy": [r["greedy"] for r in results],
        "Beam (n=5)": [r["beam"] for r in results],
        "Combined + total LP": [r["selected_total"] for r in results],
        "Combined + normed LP": [r["selected_normed"] for r in results],
        "Oracle": [min(r["scores"], key=lambda s: jiwer.wer([r["reference"]], [s["text"]]))["text"] for r in results],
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

        marker = " *" if wer_raw < 13.10 and name not in ("Oracle", "Greedy") else ""
        print(f"{name:<25} {wer_raw:>8.2f}% {wer_n:>9.2f}% {cer:>6.2f}% {improved:>5} {degraded:>5}{marker}", flush=True)

        summary[name] = {
            "wer_raw": round(wer_raw, 2),
            "wer_norm": round(wer_n, 2),
            "cer_raw": round(cer, 2),
            "improved": improved,
            "degraded": degraded,
        }

    # Save
    out_file = RESULTS_DIR / "h10b_combined_rescore.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "summary": summary,
            "total_time_s": round(total_time, 1),
            "avg_time_s": round(total_time / len(results), 1),
            "results": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
