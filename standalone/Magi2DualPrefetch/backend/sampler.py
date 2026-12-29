# Local change: distinct timing log prefix.
"""Sand AI's MAGI-2 Euler schedules adapted for an interruptible ComfyUI sampler."""
import hashlib
import logging
import math
import time

import torch

from .data_proxy import References, Sequence
from .stream import StreamingTransformer, config

log = logging.getLogger(__name__)


def lengths(seconds, fps):
    if not math.isfinite(seconds) or seconds <= 0 or fps not in (12.5, 25.):
        raise ValueError("Expected positive duration at 12.5 or 25 fps")
    frames = seconds * fps
    if abs(frames - round(frames)) < 1e-6:
        frames = round(frames)
    tail = int(fps == 25)
    video = max(1, math.ceil((frames - 1 - tail) / 4) + 1)
    duration = (1 + 4*(video - 1) + tail) / fps
    return video, max(1, math.ceil(duration * 44100 / 1024))


def _noise(shape, seed, stream, device):
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    g = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63)-1))
    return torch.randn((1, *shape), generator=g, device="cpu", dtype=torch.float32)[0].to(device)


@torch.inference_mode()
def sample(root, swap, text, width, height, seconds, fps, steps, seed, device,
           first_frame=None, progress=lambda done, total: None, interrupt=lambda: None):
    """Joint audio and video denoising with optional clean first-frame conditioning."""
    if width % 16 or height % 16 or min(width, height) < 32 or steps < 1:
        raise ValueError("Width and height must be multiples of 16, and steps must be positive")
    if text.ndim != 2 or text.shape[1] != 5120 or not len(text):
        raise ValueError("Expected MAGI-2 Qwen prompt features [tokens, 5120]")
    t, a = lengths(seconds, fps)
    grid = (t, height // 16, width // 16)
    if first_frame is not None:
        if tuple(first_frame.shape) != (48, 1, *grid[1:]):
            raise ValueError("Match Encode Frame width and height to the sampler")
        first_frame = first_frame.to(device)
    cfg = config()
    ec = cfg.evaluation_config
    interrupt()
    video = _noise((48, *grid), seed, "base_video", device)
    audio = _noise((a, 64), seed, "base_audio", device)
    seq = Sequence(ec.data_proxy_config, grid=grid, fps=fps, stride=4, audio_len=a,
                   text=text.to(device), refs=References(), device=device)
    schedule = torch.linspace(1., 0., steps + 1, device="cpu")
    vt = ec.shift * schedule / (1 + (ec.shift - 1)*schedule)
    at = ec.audio_shift * schedule / (1 + (ec.audio_shift - 1)*schedule)
    layers = cfg.arch_config.num_layers
    done = 0

    def advance():
        nonlocal done
        done += 1
        progress(done, steps*layers)

    model = StreamingTransformer(root, swap, device, advance, interrupt, cfg.arch_config)
    log.info("MAGI-2 [DualPrefetch] sampling %d tokens, %d video latents and %d audio latents", seq.valid, t, a)
    for i in range(steps):
        start = time.perf_counter()
        times = vt[i].repeat(t)
        if first_frame is not None:
            video[:, :1].copy_(first_frame)
            times[0] = 0
        v, u = seq.forward(model, video, times, audio, float(at[i]))
        video.sub_(v * (vt[i] - vt[i+1]).to(device))
        audio.sub_(u * (at[i] - at[i+1]).to(device))
        if first_frame is not None:
            video[:, :1].copy_(first_frame)
        if not (torch.isfinite(video).all() & torch.isfinite(audio).all()).item():
            raise FloatingPointError(f"Nonfinite MAGI-2 latents after step {i+1}")
        log.info("MAGI-2 [DualPrefetch] step %d/%d in %.1f s", i+1, steps, time.perf_counter()-start)
    return video.cpu(), audio.cpu()
