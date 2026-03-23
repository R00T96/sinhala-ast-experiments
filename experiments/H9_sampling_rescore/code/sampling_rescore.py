"""
H9: Sampling + LLM Rescoring for Sinhala ASR.

Generate multiple hypotheses via Whisper sampling, then use Claude API
to select the most natural Sinhala from constrained candidates.

This avoids H7's failure: the LLM can only choose from Whisper's outputs,
not rewrite freely.
"""

import json
import os
import sys
import time
from pathlib import Path

import jiwer
import soundfile as sf
import torch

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
    valid = [s for s in samples if Path(s["audio_path"]).exists()]
    print(f"Loaded {len(valid)}/{len(samples)} eval samples", flush=True)
    return valid


def phase1_generate_candidates(samples):
    """Generate multiple hypotheses per sample via sampling."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    model_id = "Lingalingeswaran/whisper-small-sinhala_v3"
    print(f"Loading {model_id}...", flush=True)
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    print(f"Model on {device}, GPU: {torch.cuda.memory_allocated()/1e6:.0f} MB", flush=True)

    all_candidates = []
    total_time = 0

    for i, sample in enumerate(samples):
        audio, sr = sf.read(sample["audio_path"])
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        ref = sample.get("text", sample.get("sentence", ""))

        t1 = time.time()

        # Greedy baseline
        with torch.no_grad():
            greedy_out = model.generate(inputs, language="si", task="transcribe", max_new_tokens=128)
        greedy_text = processor.batch_decode(greedy_out, skip_special_tokens=True)[0].strip()

        # Sampling: generate NUM_SAMPLES hypotheses
        alternatives = set()
        alternatives.add(greedy_text)  # always include greedy
        with torch.no_grad():
            for _ in range(NUM_SAMPLES):
                out = model.generate(
                    inputs, language="si", task="transcribe", max_new_tokens=128,
                    do_sample=True, temperature=TEMPERATURE, top_k=TOP_K,
                )
                text = processor.batch_decode(out, skip_special_tokens=True)[0].strip()
                alternatives.add(text)

        elapsed = time.time() - t1
        total_time += elapsed

        all_candidates.append({
            "index": i,
            "reference": ref,
            "greedy": greedy_text,
            "candidates": sorted(alternatives),
            "num_unique": len(alternatives),
            "time_s": round(elapsed, 2),
        })

        if (i + 1) % 25 == 0:
            multi = sum(1 for c in all_candidates if c["num_unique"] > 1)
            print(f"  [{i+1}/{len(samples)}] {multi} multi-candidate, avg {total_time/(i+1):.1f}s/sample", flush=True)

    # Save phase 1 results
    out_file = RESULTS_DIR / "h9_candidates.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_candidates, f, ensure_ascii=False, indent=2)

    multi = sum(1 for c in all_candidates if c["num_unique"] > 1)
    print(f"\nPhase 1 complete: {multi}/{len(all_candidates)} samples have multiple candidates", flush=True)
    print(f"Total time: {total_time:.0f}s, avg {total_time/len(all_candidates):.1f}s/sample", flush=True)
    print(f"Peak GPU: {torch.cuda.max_memory_allocated()/1e6:.0f} MB", flush=True)
    print(f"Saved to {out_file}", flush=True)

    return all_candidates


def phase2_llm_rescore(candidates):
    """Use Claude API to select the best hypothesis from candidates."""
    import anthropic

    client = anthropic.Anthropic()

    SYSTEM = (
        "You are a Sinhala language expert. You will be given multiple candidate "
        "transcriptions of the same Sinhala speech audio. Pick the one that is the "
        "most natural, grammatically correct Sinhala.\n\n"
        "Rules:\n"
        "- Output ONLY the number of your chosen candidate (e.g., '1' or '3')\n"
        "- Pick based on natural Sinhala grammar and word usage\n"
        "- Prefer common spellings over rare ones\n"
        "- If candidates differ only in punctuation, pick the simpler one\n"
        "- Do NOT output any explanation, just the number"
    )

    results = []
    api_calls = 0
    total_tokens = 0

    for item in candidates:
        if item["num_unique"] == 1:
            # Only one candidate — use it directly, no API call needed
            results.append({
                **item,
                "selected": item["greedy"],
                "method": "single_candidate",
            })
            continue

        # Build the prompt with numbered candidates
        cands = item["candidates"]
        prompt_lines = ["Choose the most natural Sinhala transcription:\n"]
        for j, c in enumerate(cands):
            prompt_lines.append(f"{j+1}. {c}")

        prompt = "\n".join(prompt_lines)

        try:
            t1 = time.time()
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=10,
                system=SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            elapsed = time.time() - t1
            api_calls += 1
            total_tokens += response.usage.input_tokens + response.usage.output_tokens

            # Parse the response — should be just a number
            answer = response.content[0].text.strip()
            try:
                choice_idx = int(answer) - 1
                if 0 <= choice_idx < len(cands):
                    selected = cands[choice_idx]
                else:
                    selected = item["greedy"]  # fallback
            except ValueError:
                selected = item["greedy"]  # fallback

            results.append({
                **item,
                "selected": selected,
                "llm_choice": answer,
                "method": "llm_rescore",
                "api_time_s": round(elapsed, 2),
            })

            if api_calls % 20 == 0:
                print(f"  API calls: {api_calls}, tokens: {total_tokens}", flush=True)

        except Exception as e:
            print(f"  API error on sample {item['index']}: {e}", flush=True)
            results.append({
                **item,
                "selected": item["greedy"],
                "method": "api_error",
            })

    print(f"\nPhase 2 complete: {api_calls} API calls, {total_tokens} tokens", flush=True)
    return results


def phase3_evaluate(results):
    """Evaluate greedy vs sampling+rescoring."""
    refs = [r["reference"] for r in results]
    greedy_hyps = [r["greedy"] for r in results]
    selected_hyps = [r["selected"] for r in results]

    # Raw WER
    wer_greedy = jiwer.wer(refs, greedy_hyps) * 100
    cer_greedy = jiwer.cer(refs, greedy_hyps) * 100
    wer_selected = jiwer.wer(refs, selected_hyps) * 100
    cer_selected = jiwer.cer(refs, selected_hyps) * 100

    # Normalized WER
    import re
    def norm(t):
        t = re.sub(r'[.,!?;:"\'-]', '', t)
        return re.sub(r'\s+', ' ', t).strip()

    refs_norm = [norm(r) for r in refs]
    greedy_norm = [norm(h) for h in greedy_hyps]
    selected_norm = [norm(h) for h in selected_hyps]

    wer_greedy_n = jiwer.wer(refs_norm, greedy_norm) * 100
    wer_selected_n = jiwer.wer(refs_norm, selected_norm) * 100

    # Per-sample analysis
    improved = 0
    degraded = 0
    same = 0
    for r in results:
        g_wer = jiwer.wer([r["reference"]], [r["greedy"]])
        s_wer = jiwer.wer([r["reference"]], [r["selected"]])
        if s_wer < g_wer:
            improved += 1
        elif s_wer > g_wer:
            degraded += 1
        else:
            same += 1

    # Also compute oracle: best possible WER from candidates
    oracle_hyps = []
    for r in results:
        best = min(r["candidates"], key=lambda c: jiwer.wer([r["reference"]], [c]))
        oracle_hyps.append(best)
    wer_oracle = jiwer.wer(refs, oracle_hyps) * 100
    wer_oracle_n = jiwer.wer(refs_norm, [norm(h) for h in oracle_hyps]) * 100

    print("\n" + "=" * 70, flush=True)
    print("RESULTS", flush=True)
    print("=" * 70, flush=True)
    print(f"{'Method':<30} {'WER (raw)':>10} {'WER (norm)':>11} {'CER (raw)':>10}", flush=True)
    print("-" * 61, flush=True)
    print(f"{'Greedy':<30} {wer_greedy:>9.2f}% {wer_greedy_n:>10.2f}% {cer_greedy:>9.2f}%", flush=True)
    print(f"{'Sampling + LLM rescore':<30} {wer_selected:>9.2f}% {wer_selected_n:>10.2f}% {cer_selected:>9.2f}%", flush=True)
    print(f"{'Oracle (best candidate)':<30} {wer_oracle:>9.2f}% {wer_oracle_n:>10.2f}%", flush=True)
    print(f"\nPer-sample: {improved} improved, {degraded} degraded, {same} same", flush=True)

    multi = sum(1 for r in results if r["method"] == "llm_rescore")
    print(f"LLM rescored: {multi} samples, skipped: {len(results) - multi}", flush=True)

    # Save
    summary = {
        "greedy": {"wer_raw": round(wer_greedy, 2), "wer_norm": round(wer_greedy_n, 2), "cer_raw": round(cer_greedy, 2)},
        "sampling_rescore": {"wer_raw": round(wer_selected, 2), "wer_norm": round(wer_selected_n, 2), "cer_raw": round(cer_selected, 2)},
        "oracle": {"wer_raw": round(wer_oracle, 2), "wer_norm": round(wer_oracle_n, 2)},
        "per_sample": {"improved": improved, "degraded": degraded, "same": same},
        "api_calls": multi,
        "results": results,
    }

    out_file = RESULTS_DIR / "h9_sampling_rescore.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_file}", flush=True)

    return summary


def main():
    samples = load_eval_samples()

    # Check if phase 1 already done
    candidates_file = RESULTS_DIR / "h9_candidates.json"
    if candidates_file.exists():
        print("Loading existing candidates...", flush=True)
        with open(candidates_file, encoding="utf-8") as f:
            candidates = json.load(f)
        multi = sum(1 for c in candidates if c["num_unique"] > 1)
        print(f"Loaded {len(candidates)} samples, {multi} with multiple candidates", flush=True)
    else:
        print("=" * 70, flush=True)
        print("PHASE 1: Generate sampling candidates", flush=True)
        print("=" * 70, flush=True)
        candidates = phase1_generate_candidates(samples)

    print("\n" + "=" * 70, flush=True)
    print("PHASE 2: LLM rescoring", flush=True)
    print("=" * 70, flush=True)
    results = phase2_llm_rescore(candidates)

    print("\n" + "=" * 70, flush=True)
    print("PHASE 3: Evaluation", flush=True)
    print("=" * 70, flush=True)
    phase3_evaluate(results)


if __name__ == "__main__":
    main()
