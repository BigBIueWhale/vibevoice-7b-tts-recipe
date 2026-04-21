# VibeVoice-7B Long-Form TTS — Winning Recipe (Hebrew via voice cloning)

Reproducible recipe for synthesising long-form audio with Microsoft's
[VibeVoice-7B](https://huggingface.co/vibevoice/VibeVoice-7B) on an **NVIDIA
Blackwell** GPU (tested on RTX 5090, 32 GiB VRAM) running **Ubuntu 24.04**
with **CUDA 13.0** and the NVIDIA Container Toolkit. Nothing on the host is
modified; everything runs inside a purpose-built Docker image.

**Why this recipe exists.** VibeVoice officially supports only English and
Chinese. Community evidence ([microsoft/VibeVoice issue #230](https://github.com/microsoft/VibeVoice/issues/230),
[discussion #33](https://huggingface.co/microsoft/VibeVoice-1.5B/discussions/33))
confirms the model *does* produce coherent Hebrew when primed with a
Hebrew-native voice reference — but doing so reliably requires every single
choice in this repo, not just most of them.

The gotchas the recipe solves:

1. Microsoft [deleted the original VibeVoice repo](https://huggingface.co/microsoft/VibeVoice-1.5B/discussions/30)
   in Sept 2025. We install the **MIT-licensed community fork**
   [`vibevoice-community/VibeVoice`](https://github.com/vibevoice-community/VibeVoice),
   byte-identical to the last official commit.
2. An exact `transformers==4.51.3` pin — 4.52+ breaks VibeVoice's custom
   `generate()` monkey-patch, 4.57+ breaks more. The fork's `pyproject.toml`
   spells this out: *"we develop this project on transformers==4.51.3, later
   version may not be compatible."*
3. A Blackwell-compatible torch + a matching prebuilt flash-attn 2 wheel for
   `sm_120` + CUDA 13 — neither is available on PyPI. The NGC vLLM 25.10
   image has both.
4. Voice-clone priming with a **clean Hebrew-native reference recording**.
5. Conservative chunking — ~12 min output per call; the public stability
   ceiling is ~22 min, beyond which output drifts or degrades.

Files in this repo:

- [Dockerfile](./Dockerfile) — image recipe. Every version pinned.
- [synthesize.py](./synthesize.py) — long-form driver: NFC + niqqud + bidi
  normalize, paragraph-aware chunker, voice-clone generation with DPM++ SDE
  scheduler, silence trim + crossfade concat.
- [smoke.py](./smoke.py) — ~20-second pipeline sanity check.
- [run.sh](./run.sh) — convenience wrapper around `docker run`.
- [.gitignore](./.gitignore) — excludes runtime artefacts.
- [demo/](./demo) — reference assets:
  - [`demo/the_case_for_sotam_hebrew.txt`](./demo/the_case_for_sotam_hebrew.txt) —
    the 51 kB Hebrew essay input.
  - [`demo/voice_reference_ronen.flac`](./demo/voice_reference_ronen.flac) —
    90.67 s of the repo author reading the first paragraphs of the input,
    resampled to 24 kHz mono via the `soxr` high-precision filter. This is
    the voice VibeVoice-7B clones.
  - [`demo/the_case_for_sotam_hebrew.flac`](./demo/the_case_for_sotam_hebrew.flac) —
    final lossless output, **69.79 MB**, 45:50 min of Hebrew narration, FLAC
    compression level 12 from the 132 MB raw 24 kHz mono WAV the pipeline
    writes. Bit-identical to the raw WAV; ffmpeg just encoded it losslessly
    afterwards so the file fits inside GitHub's 100 MB per-file limit.
    Convert back to WAV if you want:
    `ffmpeg -i demo/the_case_for_sotam_hebrew.flac demo/the_case_for_sotam_hebrew.wav`.

---

## 0 · Measured results (sanity check)

Reference hardware: **Ubuntu 24.04 / RTX 5090 (Blackwell sm_120, 32 GiB VRAM) /
CUDA 13.0 / driver 580+ / 24-core host CPU / 64 GiB RAM**.

| Metric | Value |
|---|---|
| Input | `demo/the_case_for_sotam_hebrew.txt` — 51,743 bytes ≈ 29,258 chars (Hebrew) |
| Reference | `demo/voice_reference_ronen.flac` — 90.67 s @ 24 kHz mono, FLAC level 12 |
| Chunker output | 13 chunks (target 2,500 chars / hard-max 3,500 — see §1.2 on why NOT 6,700) |
| Docker image (layered on `nvcr.io/nvidia/vllm:25.10-py3`) | **24.1 GB on disk** |
| HF cache (VibeVoice-7B + Qwen2.5-7B tokenizer) | **~18.8 GB** (named volume) |
| Smoke cold-cache wall-clock (incl. 18.7 GB weight download) | **172 s** (3 of those ≈ load, the rest is download) |
| Smoke warm-cache wall-clock | **~14 s** (4 s load + 11 s generation) |
| Smoke RTF (20 s clip, warm) | **1.17** |
| Smoke peak VRAM | **18.73 GiB / 32 GiB** |
| Steady-state VRAM during long-form synthesis | **~20.6 GiB / 32 GiB** |
| Steady-state GPU SM util | **~70–73 %** |
| Steady-state container CPU | **~1 core of 24** (Python AR loop driving the GPU) |
| Steady-state power draw | **~325 W** |
| Cloned speaking rate from this reference | **10.5 chars/sec** (≈ 95 ms/char) |
| Full synthesis output duration | **45.84 min** (2,750.12 s, 13 chunks concatenated with 0.4 s silence + 20 ms crossfade) |
| Full synthesis wall-clock | **19.33 min** (warm cache, first run post-download) |
| Full synthesis RTF | **0.422** (≈ 2.4× realtime — longer chunks amortise the per-call overhead much better than the 20-s smoke) |
| Final FLAC size committed under `demo/` | **69.79 MB** (ffmpeg `-c:a flac -compression_level 12`, lossless, 53 % of the 132 MB WAV) |

> Numbers come from [logs_build.txt](./logs_build.txt) and
> [logs_smoke.txt](./logs_smoke.txt), which are committed as evidence. The
> full synthesis log is ~2 MB of tqdm progress-bar noise, so `.gitignore`
> excludes it; re-run `./run.sh synthesize` to regenerate.

### Bottleneck analysis (so you know what to expect)

- **GPU-bound.** At steady state the container pegs one CPU core at ~100 % and
  sits at 70–73 % GPU util — the GPU is the ceiling, not the CPU or RAM.
  VibeVoice alternates AR decode with diffusion-head steps and neither fully
  pipelines, which is where the idle ~27 % comes from. Giving the container
  more CPUs will not speed inference up. It **will** speed up the final FLAC
  encode (pure CPU, parallelised via `flac -j $(nproc)`).
- **VRAM headroom ≈ 11 GiB** on a 5090. You are not close to OOM at defaults.
  If you move to a 24 GiB card (4090 / 5080 / A5000), the recipe still fits;
  cards with less than 24 GiB need `attn_implementation="sdpa"` and probably
  int8 quantisation (not covered by this recipe).

---

## 1 · Why these choices

Skim once so your agent doesn't "fix" something that's already right.

### 1.1 Image plumbing (non-negotiable on Blackwell + CUDA 13)

| Choice | Reason |
|---|---|
| **Base: `nvcr.io/nvidia/vllm:25.10-py3`** | Ships PyTorch 2.9.0a0 compiled for Blackwell `sm_120`, CUDA 13.0.1 runtime, and **flash-attn 2.7.4 prebuilt for sm_120**. The VibeVoice demo explicitly warns: *"only flash_attention_2 has been fully tested, and using SDPA may result in lower audio quality"* (`demo/inference_from_file.py:322` in the fork). Pure PyPI wheels don't provide flash-attn for sm_120 + CUDA 13, and stock PyPI cu128 torch wheels link `libcudart.so.12` which doesn't exist in CUDA 13. This is the same base image the sibling VoxCPM recipe uses — already on disk if you followed that path. |
| **Uninstall+reinstall `transformers`, not `--force-reinstall`** | The vLLM image ships `transformers==4.56.1`; we need `4.51.3`. Using `--force-reinstall` makes pip try to re-fetch torch/triton/flash-attn from PyPI — which fails because NGC's `torch==2.9.0a0+<nv-hash>` doesn't exist on PyPI, and our `PIP_CONSTRAINT` pins that exact version. So we uninstall first and install normally. |
| **`accelerate==1.6.0`, `tokenizers==0.21.4`** | Matching pins from the transformers 4.51.3 dependency band. |
| **`diffusers==0.32.2`, `peft==0.14.0`** | Unpinned in VibeVoice's `pyproject.toml`, but these are the contemporary-with-transformers-4.51 releases. |
| **`PIP_CONSTRAINT` generated from `importlib.metadata`** | `pip freeze` renders NGC-built packages as `torch @ file://.../torch-*.whl`, which pip's resolver refuses to re-install on a later step. `importlib.metadata.distributions()` iterates *installed* distributions and preserves the `2.9.0a0+<nv-hash>` local-version label as a proper `==` constraint, so subsequent pip calls see the existing install and skip it. |
| **Install `vibevoice` from git, `--no-deps`, pinned SHA `493b186`** | The VibeVoice-7B HF repo has **no `auto_map`** in `config.json` — so `AutoModel.from_pretrained(..., trust_remote_code=True)` cannot work. Installing the package makes `from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference` trigger `AutoModelForCausalLM.register(VibeVoiceConfig, ...)`, after which the weights load normally. `--no-deps` because we installed the ~12 runtime deps explicitly, skipping `av`, `aiortc`, `gradio`, `datasets` which the pyproject lists but the non-streaming CLI path never imports. |
| **Pre-cache `Qwen/Qwen2.5-7B` tokenizer** | VibeVoice-7B's `preprocessor_config.json` on HF sets `"language_model_pretrained_name": "Qwen/Qwen2.5-7B"`, so `VibeVoiceProcessor.from_pretrained()` fetches the Qwen tokenizer (~10 MB of vocab/merges, not the 14 GB weights) at load time. Baking it in = one less network dep on first run. |
| **`PYTORCH_ALLOC_CONF=expandable_segments:True`** | CUDA 13 allocator uses expanding segments, which helps reduce fragmentation on Blackwell for the long-context autoregressive decode. Inherited from the proven VoxCPM recipe. |
| **No `av`, `aiortc`, `gradio`, `datasets` installed** | `grep -r "import av\|aiortc\|gradio\|datasets" vibevoice/ demo/inference_from_file.py` on the community fork returns nothing in the non-streaming CLI path. Skipping these saves ~200 MB + ~60 s of build time. |
| **`TORCH_CUDA_ARCH_LIST=12.0+PTX`** | Reserves Blackwell sm_120 as the target if any extension ever compiles at `pip install` time. Nothing in our pin list compiles, so this is belt-and-suspenders. |

### 1.2 Synthesis pipeline (the quality-affecting choices)

| Choice | Reason |
|---|---|
| **`attn_implementation="flash_attention_2"`** | See row 1 of 1.1 — flash-attn is the tested, highest-quality path per the demo authors. The image provides a compatible wheel, so this works without a fallback. |
| **`torch_dtype=torch.bfloat16`** | The VibeVoice-7B weights are stored bf16 (`decoder_config.torch_dtype: "bfloat16"` in the HF `config.json`). Blackwell runs bf16 matmuls at full native throughput; fp16 would be lower-precision on the same hardware. |
| **`model.set_ddpm_inference_steps(num_steps=10)`** | Config default is 20 steps; the demo CLI overrides to 10. At 10 steps quality is indistinguishable in informal A/B listening, and it halves inference time. |
| **Swap scheduler to `sde-dpmsolver++`** | The Gradio demo does this swap (`demo/gradio_demo.py:142-146`); the CLI demo does not. DPM++ SDE converges in fewer steps than plain DDPM at matching quality. We take the Gradio path. |
| **`cfg_scale=1.3`** | Demo CLI default. Higher values pull harder toward the reference voice but overshoot prosody. |
| **`max_length_times=50` passed to `generate()`** | **Silent gotcha.** The default is 2, which caps output tokens at 2× input tokens (`modeling_vibevoice_inference.py:370`). For short input → long output (expanding a 100-word chunk into a 1-minute clip) you'd hit the cap and get truncated audio. 50 is safe for any realistic ratio. |
| **`generation_config={"do_sample": False}`** | During speech generation, the AR logits are constrained to 4 tokens (speech-start / speech-end / speech-diffusion / eos) via `VibeVoiceTokenConstraintProcessor`. Temperature/top-p have essentially no effect; greedy is faster and deterministic. Diversity comes from the diffusion head's `torch.randn` calls, not the AR step. |
| **Fixed `torch.manual_seed(SEED)` before every chunk** | The diffusion head consumes the global RNG state. Seeding per chunk = reproducible + voice-stable; the same reference + same seed = same voice identity across chunks. |
| **Multi-turn script format inside every chunk** (non-obvious, spent a whole run discovering this) | `synthesize.py` expands each chunk from `"Speaker 1: para1\n\npara2\n\npara3"` (single turn, multi-paragraph) into `"Speaker 1: para1\nSpeaker 1: para2\nSpeaker 1: para3"` (multi-turn, same speaker). With the single-turn format on Hebrew input, VibeVoice's AR head emits EOS after ~16 tokens (≈ 2.3 s of audio) on most chunks — the model decides the "utterance" is over after the first paragraph and drops the rest. The community fork's `README.md:79` explicitly warns: *"Please try to chunk your text with multiple speaker turns with same speaker label."* Following that guidance took the first chunk from 2.27 s to 236 s of audio for the same text and reference. |
| **Paragraph-aware chunker, target 2,500 chars, hard max 3,500** | Even with multi-turn format, chunks above ~3,500 chars on Hebrew trip the same early-EOS gremlin intermittently (microsoft/VibeVoice issues #109, #230 report the same on long Hindi / 40-min English). Empirically 2,500 chars ≈ 4 min of audio at this reference's cloned pace = stable every time. Paragraph boundaries are preferred; sentence + sub-clause splits are fallbacks for oversized paragraphs. `CHUNK_CHAR_TARGET` / `CHUNK_CHAR_MAX` are env-var overridable if you have an English input that the model tolerates at larger sizes. |
| **Hebrew preprocessing: NFC → strip bidi → strip niqqud → flatten punctuation** | VibeVoice's Qwen2.5 BPE tokenizer was trained on English + Chinese corpora — niqqud code points (U+0591–U+05C7 minus the punctuation slots), bidi controls (U+200E/F, U+202A–E, U+2066–9, U+061C, U+FEFF), maqaf (U+05BE), geresh (U+05F3), gershayim (U+05F4), sof pasuq (U+05C3) are rare / OOV and destabilize decoding. NFC first so composed/decomposed niqqud converge before stripping. En/em dashes become `, ` because a comma reliably reads as a short pause; the dashes themselves are OOV and can read as the literal word "dash". |
| **Optional `num2words(..., lang="he")` digit expansion** | Installed in the image. Masculine cardinal by default. Set `LANGUAGE=off` to skip; set `LANGUAGE=en` or another locale for non-Hebrew inputs. |
| **90-second Hebrew-native reference** | [HF discussion #33](https://huggingface.co/microsoft/VibeVoice-1.5B/discussions/33) and the fork README FAQ §Q6 ("strong cross-lingual transfer, including preservation of accents") both confirm a native-language reference is the mechanism by which VibeVoice produces non-EN/ZH audio. The bundled presets are 24–30 s; we use 90 s because it's still cheap (~680 of 32,768 decoder tokens) and gives the model more prosody to clone. `librosa.load(sr=24000, mono=True)` handles any length automatically. |
| **24 kHz mono int16 WAV output** | VibeVoice's preprocessor hard-codes 24 kHz (`preprocessor_config.json`). The demos write float WAV by default; we mirror the Gradio demo's int16 path (`demo/gradio_demo.py:1058-1072`) for file size + broad compatibility. Post-pipeline FLAC compression of the WAV is bit-identical. |
| **0.4 s silence + 20 ms linear crossfade between chunks** | 0.4 s matches natural audiobook paragraph pauses; 20 ms linear fade hides DC-offset clicks at chunk boundaries. |
| **Silence trim at −40 dB before concatenation** | `librosa.effects.trim(top_db=40)` removes VibeVoice's occasional trailing ~200 ms silence tail without cutting speech. |

---

## 2 · Host prerequisites

```bash
# Blackwell + CUDA 13 + NVIDIA Container Toolkit installed on the host.
nvidia-smi                  # expect RTX 5090, driver ≥580, CUDA 13.x
docker info | grep nvidia   # expect "nvidia" among registered runtimes

# GPU-inside-container smoke test (unrelated to this recipe, just infrastructure):
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi
```

If any of these fail, fix the NVIDIA Container Toolkit setup before continuing.
See <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html>.

---

## 3 · Clone + build

```bash
git clone https://github.com/<you>/vibevoice-7b-tts-recipe.git
cd vibevoice-7b-tts-recipe
docker build -t vibevoice-7b-tts-recipe:latest .
```

The base image `nvcr.io/nvidia/vllm:25.10-py3` is ~23.5 GB on disk — you may
already have it from the sibling VoxCPM recipe. This Dockerfile adds about
0.6 GB of Python packages on top (final image ≈ 24.1 GB). Build wall-clock
on this hardware: **~90 s** cold (base image already pulled, just our pip
installs), **~10 s** warm (Docker layer cache).

---

## 4 · Smoke test

```bash
./run.sh smoke
```

On first run this downloads the 18.7 GB VibeVoice-7B weights + the ~10 MB
Qwen tokenizer into the `vibevoice7b_hf_cache` Docker named volume.
Subsequent runs reuse the volume (instant load). Then it synthesizes a
20-second Hebrew sanity clip to `./smoke.wav` using the committed voice
reference. Expected:

- Load time: **~172 s** cold cache (dominated by the 18.7 GB weight download
  on a ~60 MB/s link) / **~4 s** warm cache
- Clip length: ~9 s
- RTF: **1.17** (short clips are overhead-dominated)
- Peak VRAM: **18.73 GiB**

Listen to `smoke.wav`. You should hear the repo author's voice reading a
short Hebrew sentence in roughly his cadence. If you hear static,
English-accented gibberish, or silence, something's wrong — probably the
reference didn't load. Re-check `REF_AUDIO` and the file exists at
`demo/voice_reference_ronen.flac`.

---

## 5 · Full synthesis

```bash
./run.sh synthesize                                 # uses demo/the_case_for_sotam_hebrew.txt
./run.sh synthesize /path/to/your/input.txt         # any UTF-8 text file
```

Writes `./output.wav` (24 kHz mono int16). Expected on reference hardware
for the committed 29-kchar Hebrew essay: **~19 min wall-clock** for
**~46 min of audio** (RTF ≈ 0.42). Then FLAC-compress with
`ffmpeg -i output.wav -c:a flac -compression_level 12 demo/the_case_for_sotam_hebrew.flac`
to get a bit-identical ~70 MB file.

### Knobs (env vars)

| Var | Default | Purpose |
|---|---|---|
| `CFG_SCALE` | `1.3` | Classifier-free-guidance scale; demo default. |
| `INFERENCE_TIMESTEPS` | `10` | DPM++ SDE diffusion steps per VAE token. |
| `SEED` | `42` | Torch RNG seed. Changes prosody; voice identity stays stable. |
| `CHUNK_CHAR_TARGET` | `2500` | Soft target; chunker closes here at next paragraph boundary. Raise for English if you find the model stable at larger sizes on your input. |
| `CHUNK_CHAR_MAX` | `3500` | Hard ceiling; oversized paragraphs get sentence-split. |
| `LANGUAGE` | `he` | num2words locale for digit expansion. `off` to skip. |
| `REF_AUDIO` | `/work/demo/voice_reference_ronen.flac` | Path inside container. |
| `SPEAKER_TAG` | `Speaker 1` | VibeVoice script prefix; single-speaker only. |
| `INTER_CHUNK_SILENCE_SEC` | `0.4` | Silence between chunks, before crossfade. |
| `CROSSFADE_MS` | `20` | Linear fade at chunk edges. |
| `TRIM_TOP_DB` | `40` | librosa silence-trim threshold. |

Example:

```bash
# Tighter reference pull, different prosody seed, fewer diffusion steps:
CFG_SCALE=1.5 SEED=7 INFERENCE_TIMESTEPS=8 ./run.sh synthesize

# English input with a custom English reference:
LANGUAGE=en REF_AUDIO=/work/demo/voice_reference_english.flac \
    ./run.sh synthesize ./my_english_book.txt
```

---

## 6 · Pinned versions (as of 2026-04-21)

Everything except the `nvcr.io` base image is pinned to an exact version, exact
git commit, or exact HF revision. The base image tag itself follows NGC's
convention — it is not re-pushed for a given label.

| Package | Version | Source |
|---|---|---|
| Base image | `nvcr.io/nvidia/vllm:25.10-py3` | NGC |
| PyTorch | `2.9.0a0+145a3a7bda.nv25.10` | in base image |
| CUDA runtime | `13.0.1` | in base image |
| cuDNN | 9.x | in base image |
| Python | `3.12` | in base image |
| flash-attn | `2.7.4.post1+25.10` (sm_120 prebuilt) | in base image |
| triton | `3.4.0+gitc817b9b6` | in base image |
| xformers | `0.0.33+nv25.10` | in base image |
| numpy | `2.1.0` | in base image |
| transformers | `4.51.3` | pip |
| accelerate | `1.6.0` | pip |
| tokenizers | `0.21.4` | pip |
| huggingface-hub | `0.35.3` | pip |
| safetensors | `0.6.2` | pip |
| hf_xet | `1.1.10` | pip |
| hf_transfer | `0.1.9` | pip |
| diffusers | `0.32.2` | pip |
| peft | `0.14.0` | pip |
| librosa | `0.10.2.post1` | pip |
| soundfile | `0.12.1` | pip |
| numba | `0.62.1` | pip |
| llvmlite | `0.45.1` | pip |
| ml-collections | `1.1.0` | pip |
| absl-py | `2.3.1` | pip |
| einops | `0.8.1` | pip |
| scipy | `1.16.2` | pip |
| num2words | `0.5.14` | pip |
| vibevoice | commit [`493b186f5b973477cadab0f93f4a5dd290cc9125`](https://github.com/vibevoice-community/VibeVoice/commit/493b186f5b973477cadab0f93f4a5dd290cc9125) | git |
| VibeVoice-7B weights | HF revision [`505114ae6ad17be74df98e6939707434ec49c187`](https://huggingface.co/vibevoice/VibeVoice-7B/commit/505114ae6ad17be74df98e6939707434ec49c187) | HF |
| Qwen2.5-7B tokenizer | HF revision [`d149729398750b98c0af14eb82c78cfe92750796`](https://huggingface.co/Qwen/Qwen2.5-7B/commit/d149729398750b98c0af14eb82c78cfe92750796) | HF |

---

## 7 · Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Could not find any implementation for operator "flash_attn_varlen..."` | flash-attn isn't matching torch. Confirm you're on `nvcr.io/nvidia/vllm:25.10-py3`. If you switched to `nvcr.io/nvidia/pytorch:25.10-py3`, you'll need to compile flash-attn from source for sm_120. |
| `_prepare_cache_for_generation() got an unexpected keyword argument ...` | transformers didn't get downgraded to 4.51.3. Run `docker run --rm --entrypoint pip vibevoice-7b-tts-recipe:latest show transformers` — must say `4.51.3`. Rebuild if not. |
| English-accented or static audio on Hebrew input | The reference didn't load, or isn't Hebrew. Confirm `REF_AUDIO` path, the file plays back clean in Hebrew when you open it locally, and no BGM/noise. |
| First run takes ~5 min extra | Expected — 18.7 GB weights download into the hf_cache volume. Subsequent runs are instant. |
| `OSError: [Errno 2] ... hf_cache/...` | hf_cache named volume isn't mounted. `./run.sh` sets this up; `docker volume ls` should show `vibevoice7b_hf_cache`. |
| `CUDA error: out of memory` | Reduce `CHUNK_CHAR_MAX=6000`. Check `nvidia-smi` for stray VRAM holders. Defaults fit comfortably in 32 GiB. |
| Output is truncated mid-thought, especially a few seconds long instead of minutes | The hallmark of VibeVoice's "early-EOS on non-EN/ZH" failure. Check the `[c01] NNNN chars -> X.XXs audio` lines in `logs_synth.txt`. If X is a handful of seconds, something reverted the multi-turn script format in `synthesize.py::main`; confirm `script = "\n".join(f"{SPEAKER_TAG}: {p}" for p in paragraphs)` is still there. If still broken, drop `CHUNK_CHAR_TARGET` to `1800` and try again. |
| Output is truncated mid-thought for a specific long-form English run | Same mechanism, less severe. Lower `CHUNK_CHAR_TARGET` (try 1800) and keep the multi-turn format. |
| `git+https://github.com/vibevoice-community/VibeVoice.git@493b186... Connection timed out` | Upstream hiccup. Retry `docker build` — the failed layer will re-run; prior layers are cached. |
| `MaxRetryError when downloading vibevoice/VibeVoice-7B` | HuggingFace throttle. Set `HF_HUB_ENABLE_HF_TRANSFER=1` (already set in the image) and retry. |

---

## 8 · Cleanup

```bash
# Remove the image THIS recipe built. Leaves the ~23.5 GB NGC vLLM base image
# in place, because the sibling VoxCPM recipe also uses it.
docker rmi vibevoice-7b-tts-recipe:latest

# If you no longer need the 18.7 GB weights cache:
docker volume rm vibevoice7b_hf_cache
```

---

## 9 · Credits + licensing

- **VibeVoice code**: MIT, via the
  [`vibevoice-community/VibeVoice`](https://github.com/vibevoice-community/VibeVoice)
  fork. Microsoft deleted the original repo in Sept 2025; the community fork
  is MIT-licensed and byte-clean vs. the last official commit.
- **VibeVoice-7B weights**: MIT, mirrored at
  [`vibevoice/VibeVoice-7B`](https://huggingface.co/vibevoice/VibeVoice-7B).
- **Qwen2.5-7B tokenizer**: Apache 2.0, via
  [`Qwen/Qwen2.5-7B`](https://huggingface.co/Qwen/Qwen2.5-7B).
- **This recipe**: MIT.

Microsoft's model card mentions watermarking + an audible "This segment was
generated by AI" disclaimer. A `grep -ri "watermark\|silentcipher\|disclaimer\|generated by AI"`
of the community fork returns zero matches in the inference path. The
published weights + open-source code produce **unmarked** audio. This is
documentation-only in the model card and not load-bearing code.
