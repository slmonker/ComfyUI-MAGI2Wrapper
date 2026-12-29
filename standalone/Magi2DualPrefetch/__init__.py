# Local sampler derived from ComfyUI-MAGI2Wrapper. See NOTICE.
def _prepare(gib):
    from comfy import model_management as mm

    mm.throw_exception_if_processing_interrupted()
    device = mm.get_torch_device()
    mm.free_memory(gib * 1024**3, device)
    return device, mm.throw_exception_if_processing_interrupted


def _dimensions():
    return {
        "width": ("INT", {"default": 848, "min": 64, "max": 2048, "step": 16}),
        "height": ("INT", {"default": 480, "min": 64, "max": 2048, "step": 16}),
    }


class MAGI2DualPrefetchSampler:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_SAMPLES",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "run"
    DESCRIPTION = "Generate video and audio latents together. An optional first frame fixes the opening image."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_MODEL",),
            "text": ("MAGI2_TEXT",),
            **_dimensions(),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 30.0, "step": 0.1,
                "tooltip": "Clip length rounds up to the nearest supported frame count."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 12.5, "max": 25.0, "step": 12.5, "round": 0.1}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 100}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
        }, "optional": {"first_frame": ("MAGI2_FRAME",)}}

    def run(self, model, text, width, height, seconds, fps, steps, seed, first_frame=None):
        from comfy.utils import ProgressBar
        from .backend.sampler import sample

        root, swap = model
        if fps not in (12.5, 25.0):
            raise ValueError("Choose 12.5 or 25 fps.")
        if first_frame is not None and tuple(first_frame.shape[-2:]) != (height // 16, width // 16):
            raise ValueError("Match the width and height in MAGI-2 Encode First Frame and MAGI-2 Sampler.")
        device, interrupt = _prepare(8 + swap.vram_cache_gb)
        bar = ProgressBar(40 * steps)
        video, audio = sample(
            root, swap, text, width, height, seconds, fps, steps, seed, device,
            first_frame=first_frame, progress=bar.update_absolute, interrupt=interrupt,
        )
        return ((video, audio, float(fps), root / "audio_latent_stats.safetensors"),)



NODE_CLASS_MAPPINGS = {"MAGI2DualPrefetchSampler": MAGI2DualPrefetchSampler}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2DualPrefetchSampler": "MAGI-2 Dual Prefetch Sampler"}
