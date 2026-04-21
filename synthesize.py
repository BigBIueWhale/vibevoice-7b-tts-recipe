#!/usr/bin/env python3
"""VibeVoice-7B long-form TTS driver, tuned for Hebrew via voice-clone priming.

Reads a plain-text document, normalizes and chunks it for stable synthesis,
generates each chunk with the same voice reference, and concatenates into a
single 24 kHz mono WAV.

All tunables are environment variables — see the CONFIG block below.
"""

import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

# Importing the inference module triggers AutoModelForCausalLM.register(...),
# without which the weights in HF cannot be loaded — there is no auto_map in
# the model's config.json.
from vibevoice.modular.modeling_vibevoice_inference import (
    VibeVoiceForConditionalGenerationInference,
)
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor


# ---------- CONFIG (env-overridable) ----------
INPUT_TXT = Path(os.environ.get("INPUT_TXT", "/work/input.txt"))
OUTPUT_WAV = Path(os.environ.get("OUTPUT_WAV", "/work/output.wav"))
REF_AUDIO = Path(os.environ.get(
    "REF_AUDIO", "/work/demo/voice_reference_ronen.flac"))
MODEL_ID = os.environ.get("MODEL_ID", "vibevoice/VibeVoice-7B")
# Pinning the VibeVoice-7B HF revision keeps weight bytes fixed across runs.
# `main` moves forward on HF; this SHA was the tested commit as of 2026-04-21.
MODEL_REVISION = os.environ.get(
    "MODEL_REVISION", "505114ae6ad17be74df98e6939707434ec49c187")

# Chunking. For Hebrew/non-EN-ZH languages the model intermittently emits EOS
# early on chunks above ~3,500 chars even with multi-turn script format, so we
# keep chunks at ~2,500 chars (≈ 4 min of audio at a moderate speaking pace,
# well under microsoft/VibeVoice #230's reported 22-min drift boundary).
# For English inputs you may be able to raise this without issues.
CHUNK_CHAR_TARGET = int(os.environ.get("CHUNK_CHAR_TARGET", "2500"))
CHUNK_CHAR_MAX = int(os.environ.get("CHUNK_CHAR_MAX", "3500"))

# Generation.
CFG_SCALE = float(os.environ.get("CFG_SCALE", "1.3"))
INFERENCE_TIMESTEPS = int(os.environ.get("INFERENCE_TIMESTEPS", "10"))
SEED = int(os.environ.get("SEED", "42"))
LANGUAGE = os.environ.get("LANGUAGE", "he")  # digit-expansion locale; "off" to skip
SPEAKER_TAG = os.environ.get("SPEAKER_TAG", "Speaker 1")

# Audio.
SAMPLE_RATE = 24_000
INTER_CHUNK_SILENCE_SEC = float(os.environ.get("INTER_CHUNK_SILENCE_SEC", "0.4"))
TRIM_TOP_DB = float(os.environ.get("TRIM_TOP_DB", "40"))
CROSSFADE_MS = int(os.environ.get("CROSSFADE_MS", "20"))


# ---------- Text normalization ----------
# Niqqud/taamim blocks, carefully carved so we do NOT strip the punctuation
# points (maqaf, paseq, sof pasuq, nun hafukha) that sit in the same range.
_NIQQUD = re.compile(
    r"[֑-ֽֿׁ-ׂׄ-ׇׅ]"
)
# Invisible bidi / formatting codepoints. These are always noise for TTS.
_BIDI = re.compile(
    r"[​-‏‪-‮⁦-⁩؜﻿]"
)
# Glyph flattening: Hebrew-specific punctuation + smart typography -> ASCII.
# En/em dash become comma+space: VibeVoice's Qwen2.5 tokenizer has not seen
# them as Hebrew pause markers, but a comma reliably reads as a short pause.
_PUNCT_MAP = {
    "־": "-",   "׳": "'",   "״": '"',
    "׃": ".",   "׀": " ",   "׆": "",
    "“": '"',   "”": '"',
    "‘": "'",   "’": "'",
    "–": ", ",  "—": ", ",
    "…": "...", " ": " ",
}
_PUNCT_RE = re.compile("|".join(re.escape(k) for k in _PUNCT_MAP))

try:
    from num2words import num2words as _num2words
except ImportError:  # pragma: no cover
    _num2words = None


def _expand_digits(text: str, lang: str) -> str:
    if _num2words is None or lang.lower() == "off":
        return text
    def repl(m: re.Match) -> str:
        try:
            return _num2words(int(m.group()), lang=lang)
        except (NotImplementedError, ValueError):
            return m.group()
    return re.sub(r"\b\d+\b", repl, text)


def normalize_text(text: str, lang: str = "he") -> str:
    """Prepare mixed Hebrew/Latin text for VibeVoice's zero-shot path.

    Order is load-bearing: NFC first so composed/decomposed niqqud coalesce,
    then strip bidi marks, then strip niqqud, then flatten Hebrew + smart
    punctuation to ASCII+basic glyphs, then expand digits via num2words.
    """
    text = unicodedata.normalize("NFC", text)
    text = _BIDI.sub("", text)
    text = _NIQQUD.sub("", text)
    text = _PUNCT_RE.sub(lambda m: _PUNCT_MAP[m.group(0)], text)
    text = _expand_digits(text, lang=lang)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    return text.strip()


# ---------- Chunking ----------
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_SUBCLAUSE_SPLIT = re.compile(r"(?<=[,;:–—])\s+")


def _split_too_long(piece: str, max_len: int) -> list[str]:
    """Greedy pack by sentence, then fall back to sub-clause breaks if a single
    sentence still exceeds max_len."""
    if len(piece) <= max_len:
        return [piece]
    out: list[str] = []
    buf = ""
    for sent in _SENTENCE_SPLIT.split(piece):
        if not sent:
            continue
        if len(sent) > max_len:
            for sub in _SUBCLAUSE_SPLIT.split(sent):
                if not sub:
                    continue
                if buf and len(buf) + 1 + len(sub) > max_len:
                    out.append(buf)
                    buf = sub
                else:
                    buf = f"{buf} {sub}".strip()
            continue
        if buf and len(buf) + 1 + len(sent) > max_len:
            out.append(buf)
            buf = sent
        else:
            buf = f"{buf} {sent}".strip()
    if buf:
        out.append(buf)
    return out


def chunk_document(text: str, target: int, hard_max: int) -> list[str]:
    """Paragraph-respecting greedy packer. Closes a chunk when the next paragraph
    would push it past `target`; paragraphs longer than `hard_max` get split
    internally on sentence / sub-clause boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    expanded: list[str] = []
    for p in paragraphs:
        expanded.extend(_split_too_long(p, hard_max))
    chunks: list[str] = []
    buf = ""
    for p in expanded:
        if not buf:
            buf = p
        elif len(buf) + 2 + len(p) > target:
            chunks.append(buf)
            buf = p
        else:
            buf = f"{buf}\n\n{p}"
    if buf:
        chunks.append(buf)
    return chunks


# ---------- Audio helpers ----------
def _to_float_mono(audio) -> np.ndarray:
    if torch.is_tensor(audio):
        audio = audio.detach().cpu().to(torch.float32).numpy()
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.squeeze()
    return audio


def trim_silence(wav: np.ndarray, top_db: float = 40.0) -> np.ndarray:
    if wav.size == 0:
        return wav
    trimmed, _ = librosa.effects.trim(wav, top_db=top_db)
    return trimmed


def crossfade_concat(chunks: list[np.ndarray], silence_sec: float,
                     sr: int = SAMPLE_RATE, fade_ms: int = 20) -> np.ndarray:
    """Join chunks with a fixed silence + a short linear fade in/out across each
    boundary to hide click/pop artefacts from DC offsets."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    fade = int(sr * fade_ms / 1000)
    silence = np.zeros(int(sr * silence_sec), dtype=np.float32)
    pieces: list[np.ndarray] = []
    for i, c in enumerate(chunks):
        c = c.astype(np.float32, copy=True)
        if fade and c.size >= 2 * fade:
            c[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            c[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        pieces.append(c)
        if i != len(chunks) - 1:
            pieces.append(silence)
    return np.concatenate(pieces)


def to_int16(wav: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(wav))) if wav.size else 1.0
    if peak > 1.0:
        wav = wav / peak
    return (wav * 32767.0).astype(np.int16)


# ---------- Backend setup ----------
def configure_backends() -> None:
    """Enable every SDPA kernel option so the scheduler can pick the fastest
    one per shape. Even though we request flash_attention_2 at model load,
    VibeVoice internally uses vanilla SDPA for some paths."""
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    torch.set_float32_matmul_precision("high")


# ---------- Engine ----------
def load_engine() -> tuple[VibeVoiceProcessor,
                           VibeVoiceForConditionalGenerationInference]:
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
    model.set_ddpm_inference_steps(num_steps=INFERENCE_TIMESTEPS)
    # Gradio-demo parity: swap the scheduler to DPM++ SDE, which reaches the
    # same quality as DDPM in far fewer timesteps.
    try:
        model.model.noise_scheduler = model.model.noise_scheduler.from_config(
            model.model.noise_scheduler.config,
            algorithm_type="sde-dpmsolver++",
            beta_schedule="squaredcos_cap_v2",
        )
    except Exception as e:  # pragma: no cover
        print(f"[load] scheduler swap skipped ({e})", flush=True)
    return processor, model


def synthesize_chunk(processor, model, script: str, ref_audio: Path) -> np.ndarray:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    inputs = processor(
        text=[script],
        voice_samples=[[str(ref_audio)]],
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )
    inputs = {k: v.to("cuda") if torch.is_tensor(v) else v
              for k, v in inputs.items()}
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=None,
            # Default max_length_times=2 silently caps output at 2x input tokens.
            # For a ~5000-token script we need room for ~5400 speech tokens.
            max_length_times=50,
            cfg_scale=CFG_SCALE,
            tokenizer=processor.tokenizer,
            generation_config={"do_sample": False},
            verbose=False,
        )
    return _to_float_mono(outputs.speech_outputs[0])


def main() -> None:
    t0 = time.time()
    configure_backends()

    raw = INPUT_TXT.read_text(encoding="utf-8")
    text = normalize_text(raw, lang=LANGUAGE)
    chunks = chunk_document(text, CHUNK_CHAR_TARGET, CHUNK_CHAR_MAX)
    print(f"[prep] input {len(raw)} chars -> {len(text)} normalized -> "
          f"{len(chunks)} chunks (target={CHUNK_CHAR_TARGET}, "
          f"max={CHUNK_CHAR_MAX})", flush=True)
    for i, c in enumerate(chunks, 1):
        print(f"       chunk {i:2d}/{len(chunks)}: {len(c):5d} chars", flush=True)

    if not REF_AUDIO.exists():
        print(f"[fatal] reference audio not found: {REF_AUDIO}", file=sys.stderr)
        sys.exit(1)

    print(f"[load] {MODEL_ID} ...", flush=True)
    t = time.time()
    processor, model = load_engine()
    print(f"[load] ready in {time.time()-t:.1f}s", flush=True)

    audio_chunks: list[np.ndarray] = []
    for i, chunk in enumerate(chunks, 1):
        # Multi-turn script: each paragraph becomes its own `Speaker 1:` line.
        # The community fork's README explicitly recommends this structure for
        # long-form single-speaker synthesis ("chunk your text with multiple
        # speaker turns with same speaker label"); on Hebrew specifically,
        # wrapping the whole chunk in ONE turn causes the model to emit EOS
        # after the first paragraph.
        paragraphs = [p.strip() for p in chunk.split("\n\n") if p.strip()]
        script = "\n".join(f"{SPEAKER_TAG}: {p}" for p in paragraphs)
        t = time.time()
        wav = synthesize_chunk(processor, model, script, REF_AUDIO)
        raw_sec = wav.shape[0] / SAMPLE_RATE
        wav = trim_silence(wav, top_db=TRIM_TOP_DB)
        audio_chunks.append(wav)
        elapsed = time.time() - t
        print(f"[c{i:02d}] {len(chunk):5d} chars -> {raw_sec:6.2f}s audio in "
              f"{elapsed:6.2f}s wall (rtf={elapsed/max(raw_sec,1e-6):.3f})",
              flush=True)

    final = crossfade_concat(audio_chunks, INTER_CHUNK_SILENCE_SEC,
                             fade_ms=CROSSFADE_MS)
    pcm = to_int16(final)
    sf.write(str(OUTPUT_WAV), pcm, SAMPLE_RATE, subtype="PCM_16")
    wall = time.time() - t0
    final_sec = final.shape[0] / SAMPLE_RATE
    print(f"[done] {OUTPUT_WAV} -> {final_sec/60:.2f} min of audio in "
          f"{wall/60:.2f} min wall (rtf={wall/max(final_sec,1e-6):.3f})",
          flush=True)


if __name__ == "__main__":
    main()
