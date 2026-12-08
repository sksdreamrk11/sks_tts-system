import functools
import torch


def install_inference_optimizer(model):

    cfm = model.ema_model
    transformer = cfm.transformer

    if getattr(cfm, "_sks_optimizer_installed", False):
        return

    original_sample = cfm.sample

    original_text_embed = transformer.text_embed.forward

    original_rotary_embed = (
        transformer.rotary_embed.forward_from_seq_len
    )

    text_cache = {}
    rotary_cache = {}

    sampling_active = False

    # Text embedding optimization
    @functools.wraps(original_text_embed)
    def cached_text_embedding(
        text,
        seq_len,
        drop_text=False
    ):

        if not sampling_active:
            return original_text_embed(
                text,
                seq_len,
                drop_text=drop_text
            )

        key = (
            id(text),
            int(seq_len),
            bool(drop_text)
        )

        if key not in text_cache:
            text_cache[key] = original_text_embed(
                text,
                seq_len,
                drop_text=drop_text
            )

        return text_cache[key]

    # Rotary embedding optimization
    @functools.wraps(original_rotary_embed)
    def cached_rotary_embedding(seq_len):

        if not sampling_active:
            return original_rotary_embed(seq_len)

        key = int(seq_len)

        if key not in rotary_cache:
            rotary_cache[key] = (
                original_rotary_embed(seq_len)
            )

        return rotary_cache[key]

    # Sampling lifecycle
    @functools.wraps(original_sample)
    def optimized_sample(*args, **kwargs):

        nonlocal sampling_active

        text_cache.clear()
        rotary_cache.clear()

        sampling_active = True

        try:
            return original_sample(*args, **kwargs)

        finally:
            sampling_active = False

            print(
                "[TTS OPTIMIZER] "
                f"Text embeddings: {len(text_cache)} | "
                f"Rotary embeddings: {len(rotary_cache)}",
                flush=True
            )

            text_cache.clear()
            rotary_cache.clear()

    transformer.text_embed.forward = (
        cached_text_embedding
    )

    transformer.rotary_embed.forward_from_seq_len = (
        cached_rotary_embedding
    )

    cfm.sample = optimized_sample

    cfm._sks_optimizer_installed = True

    print(
        "[TTS OPTIMIZER V2] "
        "Text + Rotary embedding reuse enabled",
        flush=True
    )


def install_cpu_bf16_optimizer(model):

    cfm = model.ema_model
    transformer = cfm.transformer

    if getattr(
        cfm,
        "_sks_bf16_installed",
        False
    ):
        return

    if not torch.backends.mkldnn.is_available():
        raise RuntimeError(
            "BF16 requires MKLDNN support"
        )

    original_forward = transformer.forward

    @functools.wraps(original_forward)
    def bf16_forward(*args, **kwargs):

        with torch.autocast(
            device_type="cpu",
            dtype=torch.bfloat16,
            enabled=True,
            cache_enabled=True
        ):

            result = original_forward(
                *args,
                **kwargs
            )

        return result.float()

    transformer.forward = bf16_forward

    cfm._sks_bf16_installed = True

    print(
        "[TTS BF16] CPU transformer "
        "autocast enabled",
        flush=True
    )