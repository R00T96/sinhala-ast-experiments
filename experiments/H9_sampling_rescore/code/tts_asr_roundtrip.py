"""
TTS→ASR round-trip test: Synthesize Sinhala text with Google TTS,
then transcribe with Whisper-Sinhala. Tests specific sentences.

Also tests sampling + LLM rescoring approach.
"""

import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path

import soundfile as sf
import torch

os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


TEST_SENTENCES = [
    "කොළඹ නගරයේ රථවාහන නැවතුම් ගාස්තු හෙට සිට යළි අය කෙරේ",
    "ඉන්ධන පිරවුම්හල් අසල ඇති වූ වාහන පෝලිම් හේතුවෙන් නැවතුම් ස්ථානවලට සිදු වූ බලපෑම හා ඉන්ධන ලබා ගැනීමට පැමිණි ජනතාවට සහනයක් ලෙස ද රථවාහන නැවතුම් ගාස්තු අය කිරීම පසුගිය වැනිදා සිට නැවත දැනුම් දෙන තුරු අත්හිටුවා තිබුණා.",
    "සිංහල භාෂාව ඉතා පැරණි භාෂාවක් වන අතර එහි ඉතිහාසය වසර දෙදහසකට වඩා පුරාණ ය.",
    "අද කාලගුණය ඉතා උෂ්ණ වනු ඇතැයි අපේක්ෂා කෙරේ",
    "මෙම පර්යේෂණ ව්‍යාපෘතිය සිංහල කථන හඳුනාගැනීම වැඩිදියුණු කිරීම සඳහා ය",
]


def synthesize_audio(text, output_path):
    """Use Google TTS to create Sinhala audio from text."""
    from gtts import gTTS
    import librosa
    import numpy as np

    tts = gTTS(text=text, lang="si")
    mp3_buf = BytesIO()
    tts.write_to_fp(mp3_buf)
    mp3_buf.seek(0)

    # Convert MP3 to WAV 16kHz
    mp3_path = str(output_path).replace(".wav", ".mp3")
    with open(mp3_path, "wb") as f:
        f.write(mp3_buf.read())

    audio, sr = librosa.load(mp3_path, sr=16000)
    sf.write(str(output_path), audio, 16000)
    os.remove(mp3_path)
    return audio


def load_model():
    """Load Whisper-Sinhala model."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    model_id = "Lingalingeswaran/whisper-small-sinhala_v3"
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    return model, processor, device


def transcribe(model, processor, device, audio, method="greedy", num_samples=10):
    """Transcribe audio with different decoding strategies."""
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)

    with torch.no_grad():
        if method == "greedy":
            out = model.generate(inputs, language="si", task="transcribe", max_new_tokens=128)
            return [processor.batch_decode(out, skip_special_tokens=True)[0].strip()]

        elif method == "beam":
            out = model.generate(
                inputs, language="si", task="transcribe", max_new_tokens=128,
                num_beams=5,
            )
            return [processor.batch_decode(out, skip_special_tokens=True)[0].strip()]

        elif method == "sampling":
            alternatives = set()
            for _ in range(num_samples):
                out = model.generate(
                    inputs, language="si", task="transcribe", max_new_tokens=128,
                    do_sample=True, temperature=0.7, top_k=50,
                )
                text = processor.batch_decode(out, skip_special_tokens=True)[0].strip()
                alternatives.add(text)
            return sorted(alternatives)


def run_roundtrip():
    """Run TTS→ASR round-trip for all test sentences."""
    print("=" * 70, flush=True)
    print("TTS→ASR Round-Trip Test", flush=True)
    print("=" * 70, flush=True)

    model, processor, device = load_model()
    print(f"Model loaded on {device}", flush=True)

    audio_dir = RESULTS_DIR / "tts_audio"
    audio_dir.mkdir(exist_ok=True)

    results = []

    for i, ref_text in enumerate(TEST_SENTENCES):
        print(f"\n--- Sentence {i+1}/{len(TEST_SENTENCES)} ---", flush=True)
        print(f"REF: {ref_text}", flush=True)

        # Synthesize
        wav_path = audio_dir / f"sentence_{i+1}.wav"
        t1 = time.time()
        audio = synthesize_audio(ref_text, wav_path)
        tts_time = time.time() - t1
        print(f"TTS: {tts_time:.1f}s, {len(audio)/16000:.1f}s audio", flush=True)

        # Greedy
        t1 = time.time()
        greedy = transcribe(model, processor, device, audio, "greedy")[0]
        greedy_time = time.time() - t1
        print(f"Greedy ({greedy_time:.1f}s): {greedy}", flush=True)

        # Beam search
        t1 = time.time()
        beam = transcribe(model, processor, device, audio, "beam")[0]
        beam_time = time.time() - t1
        print(f"Beam   ({beam_time:.1f}s): {beam}", flush=True)

        # Sampling (10 tries)
        t1 = time.time()
        samples = transcribe(model, processor, device, audio, "sampling", num_samples=15)
        sample_time = time.time() - t1
        print(f"Sampling ({sample_time:.1f}s): {len(samples)} unique variants", flush=True)
        for j, s in enumerate(samples):
            match = "EXACT" if s == ref_text else ""
            print(f"  [{j+1}] {s}  {match}", flush=True)

        # Compute WER for each method
        import jiwer
        result = {
            "reference": ref_text,
            "greedy": greedy,
            "beam": beam,
            "sampling_variants": samples,
            "greedy_wer": round(jiwer.wer([ref_text], [greedy]) * 100, 1),
            "beam_wer": round(jiwer.wer([ref_text], [beam]) * 100, 1),
            "best_sample_wer": round(min(jiwer.wer([ref_text], [s]) for s in samples) * 100, 1),
            "audio_length_s": round(len(audio) / 16000, 1),
        }
        results.append(result)

        print(f"WER: greedy={result['greedy_wer']}%, beam={result['beam_wer']}%, best_sample={result['best_sample_wer']}%", flush=True)

    # Summary
    print("\n" + "=" * 70, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 70, flush=True)
    print(f"{'Sentence':<12} {'Greedy WER':>12} {'Beam WER':>10} {'Best Sample':>12}", flush=True)
    for i, r in enumerate(results):
        print(f"{'  #' + str(i+1):<12} {r['greedy_wer']:>11.1f}% {r['beam_wer']:>9.1f}% {r['best_sample_wer']:>11.1f}%", flush=True)

    avg_greedy = sum(r["greedy_wer"] for r in results) / len(results)
    avg_beam = sum(r["beam_wer"] for r in results) / len(results)
    avg_best = sum(r["best_sample_wer"] for r in results) / len(results)
    print(f"{'  Average':<12} {avg_greedy:>11.1f}% {avg_beam:>9.1f}% {avg_best:>11.1f}%", flush=True)

    # Save
    out_file = RESULTS_DIR / "tts_asr_roundtrip.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_file}", flush=True)


if __name__ == "__main__":
    run_roundtrip()
