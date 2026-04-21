#!/usr/bin/env python3
"""Smoke test for the VibeVoice-7B pipeline.

Loads the 7B model, generates a ~20-second Hebrew clip with the committed
reference voice, and writes /work/smoke.wav. Prints timing + RTF so you can
confirm the full stack (model, processor, reference audio, output writer) is
wired correctly before launching the ~1-hour long-form run.
"""

import os
import time
from pathlib import Path

import soundfile as sf
import torch

from vibevoice.modular.modeling_vibevoice_inference import (
    VibeVoiceForConditionalGenerationInference,
)
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

import synthesize as S  # reuse helpers: backends, audio conversion


MODEL_ID = os.environ.get("MODEL_ID", "vibevoice/VibeVoice-7B")
MODEL_REVISION = os.environ.get(
    "MODEL_REVISION", "505114ae6ad17be74df98e6939707434ec49c187")
REF_AUDIO = Path(os.environ.get(
    "REF_AUDIO", "/work/demo/voice_reference_ronen.flac"))
OUT_WAV = Path(os.environ.get("OUT_WAV", "/work/smoke.wav"))

SHORT_HEBREW = (
    "שלום. זו בדיקה קצרה של המודל. אני קורא בקול רגוע וברור, "
    "כמו במקטע הדוגמה, כדי לוודא שהכול עובד."
)


def main() -> None:
    S.configure_backends()

    if not REF_AUDIO.exists():
        raise SystemExit(f"reference audio not found: {REF_AUDIO}")

    print(f"[load] {MODEL_ID} ...", flush=True)
    t = time.time()
    processor = VibeVoiceProcessor.from_pretrained(MODEL_ID,
                                                   revision=MODEL_REVISION)
    model = VibeVoiceForConditionalGenerationInference.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="flash_attention_2",
    )
    model.eval()
    model.set_ddpm_inference_steps(num_steps=int(
        os.environ.get("INFERENCE_TIMESTEPS", "10")))
    try:
        model.model.noise_scheduler = model.model.noise_scheduler.from_config(
            model.model.noise_scheduler.config,
            algorithm_type="sde-dpmsolver++",
            beta_schedule="squaredcos_cap_v2",
        )
    except Exception as e:
        print(f"[load] scheduler swap skipped ({e})", flush=True)
    print(f"[load] ready in {time.time()-t:.1f}s", flush=True)

    text = S.normalize_text(SHORT_HEBREW, lang="he")
    script = f"Speaker 1: {text}"
    print(f"[gen ] script: {script}", flush=True)

    t = time.time()
    wav = S.synthesize_chunk(processor, model, script, REF_AUDIO)
    dur = wav.shape[0] / S.SAMPLE_RATE
    wall = time.time() - t

    pcm = S.to_int16(wav)
    sf.write(str(OUT_WAV), pcm, S.SAMPLE_RATE, subtype="PCM_16")
    vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[done] {OUT_WAV} -> {dur:.2f}s audio in {wall:.2f}s wall "
          f"(rtf={wall/max(dur,1e-6):.3f}, peak VRAM {vram:.2f} GiB)",
          flush=True)


if __name__ == "__main__":
    main()
