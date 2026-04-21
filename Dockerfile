# VibeVoice-7B text-to-speech recipe for RTX 5090 (Blackwell sm_120) + CUDA 13.
#
# Base: nvcr.io/nvidia/vllm:25.10-py3 — already validated on this hardware by the
# sibling VoxCPM recipe. The important facts about this base image:
#   * PyTorch 2.9.0a0+<nv> with sm_120 kernels.
#   * CUDA 13.0.1 runtime, Python 3.12, Ubuntu 24.04.
#   * flash-attn 2.7.4 prebuilt for sm_120 — critical. VibeVoice's demo explicitly
#     warns that the SDPA fallback "may result in lower audio quality", so we
#     WANT the flash_attention_2 path, not sdpa. Picking a base that already has a
#     matching flash-attn wheel for Blackwell saves us from compiling one.
#   * transformers 4.56.1 preinstalled — we downgrade it to 4.51.3 below because
#     transformers >=4.52 breaks the private _prepare_cache_for_generation API
#     that VibeVoice's custom generate() monkey-patches. The community fork's
#     pyproject.toml comment says exactly this.

FROM nvcr.io/nvidia/vllm:25.10-py3

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/work/hf_cache \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1 \
    PYTORCH_ALLOC_CONF=expandable_segments:True \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST=12.0+PTX

# ffmpeg + libsndfile1 are needed by librosa/soundfile for reference-audio I/O.
# git is needed to install the vibevoice package from the community fork.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Snapshot NGC's deep-learning stack so subsequent pip installs cannot downgrade
# torch / flash-attn / flashinfer / numpy. Uses importlib.metadata so local-version
# labels on NGC-built wheels (e.g. "2.9.0a0+50eac811a6") are preserved verbatim —
# `pip freeze` collapses them to "@ file://..." which pip later refuses to resolve.
RUN python - <<'PY' > /opt/pins.txt
import importlib.metadata as md
keep = {
    "torch", "torchvision", "torchaudio", "torchcodec",
    "triton", "pytorch-triton",
    "flash-attn", "flash_attn",
    "flashinfer-python", "flashinfer",
    "xformers", "numpy", "pydantic",
}
for d in md.distributions():
    n = (d.metadata["Name"] or "").lower()
    if n in keep:
        print(f"{n}=={d.version}")
PY
ENV PIP_CONSTRAINT=/opt/pins.txt

# Downgrade the transformers/accelerate/tokenizers trio to exactly what VibeVoice
# was developed against. We uninstall first (the vllm base image ships
# transformers 4.56.1) rather than passing --force-reinstall, because
# --force-reinstall would make pip try to re-fetch torch, triton, and flash-attn
# from PyPI — those NGC-built wheels don't exist on PyPI and the PIP_CONSTRAINT
# would then fail to resolve.
RUN pip uninstall -y transformers accelerate tokenizers \
    && pip install \
        transformers==4.51.3 \
        accelerate==1.6.0 \
        tokenizers==0.21.4

# VibeVoice runtime dependencies. Every version is pinned exactly to what was
# verified end-to-end on the reference hardware (see README §6). We deliberately
# skip:
#   * av, aiortc, gradio, datasets — only used by the streaming-web / training /
#     Gradio demos which we never run (grep confirms our code path never imports).
#   * flash-attn — already in the base image (2.7.4.post1+25.10) at a version
#     matching this torch; PIP_CONSTRAINT keeps it in place.
RUN pip install \
        huggingface-hub==0.35.3 \
        safetensors==0.6.2 \
        hf_xet==1.1.10 \
        hf_transfer==0.1.9 \
        diffusers==0.32.2 \
        peft==0.14.0 \
        librosa==0.10.2.post1 \
        soundfile==0.12.1 \
        numba==0.62.1 \
        llvmlite==0.45.1 \
        ml-collections==1.1.0 \
        absl-py==2.3.1 \
        einops==0.8.1 \
        scipy==1.16.2 \
        num2words==0.5.14

# Install the vibevoice package from the community fork at a pinned commit. The
# original microsoft/VibeVoice repo was deleted in Sept 2025 (Microsoft citing
# misuse); the community fork is MIT-licensed and byte-clean vs. the last official
# commit. --no-deps because we installed everything by hand above, skipping av/
# aiortc/gradio/datasets from the fork's pyproject.
ARG VIBEVOICE_SHA=493b186f5b973477cadab0f93f4a5dd290cc9125
RUN pip install --no-deps \
        "git+https://github.com/vibevoice-community/VibeVoice.git@${VIBEVOICE_SHA}"

# Pre-cache the Qwen2.5-7B tokenizer at a pinned revision. VibeVoiceProcessor.
# from_pretrained() reads preprocessor_config.json from the VibeVoice-7B weights
# dir, which points at Qwen/Qwen2.5-7B for tokenizer files. Baking it in (a few
# MB) means a fresh hf_cache volume does not need that extra network call.
# Pinning to a specific commit prevents upstream Qwen tokenizer updates from
# silently changing tokenization behaviour between recipe runs.
ARG QWEN_TOKENIZER_REVISION=d149729398750b98c0af14eb82c78cfe92750796
RUN python -c "from transformers import AutoTokenizer; \
               AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B', \
                                             revision='${QWEN_TOKENIZER_REVISION}')"

WORKDIR /work
ENTRYPOINT ["python3", "-u"]
