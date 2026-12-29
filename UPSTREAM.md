# ComfyUI-MAGI2Wrapper

Run [Sand AI’s full 482B MAGI-2](https://huggingface.co/sand-ai/MAGI-2) on one GPU with weights streamed from a local SSD. The nodes generate video and stereo audio together from a prompt or a first frame. The sampler reads packed experts directly, so you can keep the smaller checkpoint on disk.

**Experimental release.** All four checkpoints are complete. All 164 shard checksums have been checked against Hugging Face. Each format has passed a real mixture-of-experts layer test in this wrapper. Full-length sample renders are in progress.

[Text to video workflow](examples/t2v.json) · [Image to video workflow](examples/i2v.json) · [INT4 weights](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot)

## Get started

Use a recent ComfyUI with the built-in Create Video and Save Video nodes, CUDA PyTorch 2.8+ and a BF16-capable NVIDIA GPU. Use the Python environment that runs ComfyUI. The prompt encoder uses Transformers 5.17.0, so check existing extension dependencies before installing it.

From your ComfyUI directory, run

```bash
git clone https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper custom_nodes/ComfyUI-MAGI2Wrapper
python -m pip install -r custom_nodes/ComfyUI-MAGI2Wrapper/requirements.txt
python custom_nodes/ComfyUI-MAGI2Wrapper/download.py --format int4 --i2v --dry-run
```

The last command checks sizes using Hub metadata only. **Remove `--dry-run` to download** the files. The example setup takes **304.28 GB**. Omit `--i2v` if you only need text to video. Use `--components-only` if you already have the transformer. You can put the models on another SSD with `--models-dir` and register the same directory as `magi2` in ComfyUI's extra model paths.

Restart ComfyUI and drag [t2v.json](examples/t2v.json) or [i2v.json](examples/i2v.json) onto the canvas. For image to video, choose your photo in Load Image and match the encoder and sampler dimensions. Describe motion, camera movement and sound in the prompt. Save Video writes an MP4 under `output/video/MAGI-2`. For the HTTP API, use [t2v_api.json](examples/t2v_api.json) or [i2v_api.json](examples/i2v_api.json) as the `prompt` object.

## Model files

Pick **one** transformer, keep its original filenames and select its folder in MAGI-2 Load Model. Sizes cover all 41 transformer shards in decimal GB. The shared text encoder and decoders add 56.61 GB. The optional first-frame encoder adds 2.82 GB.

| Download | Disk | Download flag |
| --- | ---: | --- |
| [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) | 244.85 GB | `--format int4` |
| [NVFP4](https://huggingface.co/mesmertech/MAGI-2-NVFP4) | 272.25 GB | `--format nvfp4` |
| [W4A8 ConvRot](https://huggingface.co/mesmertech/MAGI-2-W4A8-ConvRot) | 274.98 GB | `--format w4a8` |
| [INT8 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT8-ConvRot) | 485.84 GB | `--format int8` |
| [Official BF16](https://huggingface.co/sand-ai/MAGI-2) | 965.09 GB | `--format bf16` |

For manual installation, use this layout under `ComfyUI/models/magi2/`.

```text
MAGI-2-INT4-ConvRot/
    model.safetensors.index.json
    model-00001-of-00041.safetensors   (all 41 shards)
    audio_latent_stats.safetensors
text_encoder/                        (Qwen3.5-27B weights, index, configs and tokenizer)
turbo_vae/                           (model.safetensors and config.json)
ear_vae.pyt
Wan2.2_VAE.pth                       (first-frame input only)
```

The auxiliary models are [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B), [Turbo-VAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED), [EAR VAE 44 kHz](https://huggingface.co/earlab/EAR_VAE/blob/main/pretrained_weight/ear_vae_44k.pyt) and [Wan 2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/blob/main/Wan2.2_VAE.pth).

## Working with limited VRAM

The examples start at **640 × 352, 12.5 fps, 5 seconds and 16 steps**. This resolution is experimental. Sand AI targets 540p and 720p. The VAE frame grid rounds this example up to 65 frames (5.2 seconds). A single step can test the pipeline but cannot establish visual quality.

- **Block Swap** sets the number of experts decoded together. Reduce 16 to 8 or 4 if sampling runs out of memory. Token chunk controls temporary activations. Try 256 instead of 512.
- **RAM cache** keeps up to the selected number of GiB of packed weights in host RAM during a single run, then releases them. Use this to avoid reading the same weights on every step. Zero leaves caching to the OS. Start with a conservative limit such as 8 on a machine with 32 GiB of RAM. Leave room for other applications.
- **VRAM cache** can keep packed weights on the GPU between steps if you have spare memory. Leave it at zero on low-memory cards. The cache reserves at least 8 GiB of headroom at startup, and larger videos may need more.
- **Prefetch** reads the next expert batch in a background thread. Turn it off to reduce pinned RAM. Fast grouped multiplication uses Triton when available and falls back to PyTorch. No separate FlashAttention build is required.
- **Decode** uses temporal windows and overlapping spatial tiles. Lower tile size to 256 if decoding runs out of memory. Setting it to 0 requests full-frame width.
- If memory is still tight, reduce duration or resolution. Text encoding, sampling and decoding run separately. Only the small conditioning and latent tensors pass between stages.

**Disk speed matters.** Different tokens use different experts. A full denoising step can read nearly all 245 GB of the INT4 checkpoint. Sixteen cold passes can transfer about 3.9 TB. An NVMe drive and spare system RAM for the filesystem cache help. The wrapper keeps weights packed during transfer and performs matrix multiplication in BF16. The format names describe checkpoint storage. In particular, W4A8 does not force 8-bit activations here. No native FP4 hardware is needed to read the NVFP4 files.

## What has been tested

A [40-layer image-to-video run](tests/results/int4-i2v-smoke.json) used ComfyUI 0.50.0, PyTorch 2.11.0+cu130 and the INT4 ConvRot checkpoint on one RTX PRO 6000 Blackwell Server Edition. The run limited the PyTorch CUDA allocator to 8 GiB. It completed the first-frame encoder, Qwen, all transformer layers, both decoders and MP4 export in 199 seconds. The MP4 contains 65 frames at 640 × 352, 12.5 fps and 44.1 kHz stereo audio.

This was a **one-step pipeline check**. It produced blurry frames, as expected at one step. The allocator reserved up to 6.62 GiB and sampled GPU process memory peaked at 7.36 GiB. A software cap on a 96 GB GPU does not establish performance or compatibility on a physical 8 GB card.

## Credits and terms

This independent wrapper adapts [Sand AI’s MAGI-2 inference code](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) for single-device inference with streamed weights, attention sinks, tiled codecs and ComfyUI nodes. The separate configuration, loader, sampler and decode nodes follow the approach of [Kijai’s WanVideoWrapper](https://github.com/kijai/ComfyUI-WanVideoWrapper). The quantization layouts follow [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen).

MAGI-2 is for **non-commercial use** under the [MAGI Model Community License](LICENSE). Downloading or using the covered materials binds you to its restrictions, acceptable use policy, disclaimers and liability limits. Commercial use requires separate authorization from Sand AI. See [NOTICE](NOTICE) and [third-party licenses](THIRD_PARTY_LICENSES.md). Auxiliary models have separate terms.

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
