import functools
import torch
import torch.nn.functional as F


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
    projection_cache = {}

    input_embed = transformer.input_embed
    original_input_embed = input_embed.forward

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


        # Static input projection optimization
    @functools.wraps(original_input_embed)
    def cached_input_embedding(
        x,
        cond,
        text_embed,
        drop_audio_cond=False
    ):

        if (
            not sampling_active
            or x.device.type != "cpu"
            or x.dtype != torch.float32
            or cond.dtype != torch.float32
            or text_embed.dtype != torch.float32
            or torch.is_autocast_cpu_enabled()
            or input_embed.training
        ):
            return original_input_embed(
                x,
                cond,
                text_embed,
                drop_audio_cond=drop_audio_cond
            )

        key = (
            id(cond),
            id(text_embed),
            bool(drop_audio_cond),
            tuple(x.shape)
        )

        weight = input_embed.proj.weight
        bias = input_embed.proj.bias
        x_dim = x.shape[-1]

        if key not in projection_cache:

            static_cond = (
                torch.zeros_like(cond)
                if drop_audio_cond
                else cond
            )

            static_input = torch.cat(
                (static_cond, text_embed),
                dim=-1
            )

            static_projection = F.linear(
                static_input,
                weight[:, x_dim:],
                bias
            )

            projection_cache[key] = (
                cond,
                text_embed,
                static_projection
            )

        static_projection = projection_cache[key][2]

        dynamic_projection = F.linear(
            x,
            weight[:, :x_dim],
            None
        )

        projected = (
            dynamic_projection + static_projection
        )

        return (
            input_embed.conv_pos_embed(projected)
            + projected
        )

    # Sampling lifecycle
    # @functools.wraps(original_sample)
    # def optimized_sample(*args, **kwargs):

    #     nonlocal sampling_active

    #     text_cache.clear()
    #     rotary_cache.clear()

    #     sampling_active = True

    #     try:
    #         return original_sample(*args, **kwargs)

    #     finally:
    #         sampling_active = False

    #         print(
    #             "[TTS OPTIMIZER] "
    #             f"Text embeddings: {len(text_cache)} | "
    #             f"Rotary embeddings: {len(rotary_cache)}",
    #             flush=True
    #         )

    #         text_cache.clear()
    #         rotary_cache.clear()



    @functools.wraps(original_sample)
    def optimized_sample(*args, **kwargs):

        nonlocal sampling_active

        text_cache.clear()
        rotary_cache.clear()
        projection_cache.clear()

        sampling_active = True

        try:
            return original_sample(*args, **kwargs)

        finally:
            sampling_active = False

            print(
                "[TTS OPTIMIZER V3] "
                f"Text embeddings: {len(text_cache)} | "
                f"Rotary embeddings: {len(rotary_cache)} | "
                f"Static projections: {len(projection_cache)}",
                flush=True
            )

            text_cache.clear()
            rotary_cache.clear()
            projection_cache.clear()

    transformer.text_embed.forward = (
        cached_text_embedding
    )

    transformer.rotary_embed.forward_from_seq_len = (
        cached_rotary_embedding
    )

    input_embed.forward = cached_input_embedding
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


def install_cpu_int8_optimizer(model):

    from torch import nn
    from torch.ao.quantization import quantize_dynamic

    cfm = model.ema_model
    transformer = cfm.transformer

    if getattr(cfm, "_sks_int8_installed", False):
        return

    if next(transformer.parameters()).device.type != "cpu":
        raise RuntimeError("INT8 requires CPU inference")

    # if "fbgemm" not in torch.backends.quantized.supported_engines:
    #     raise RuntimeError("FBGEMM is not supported")

    # torch.backends.quantized.engine = "fbgemm"

    backend = "x86"

    if backend not in torch.backends.quantized.supported_engines:
        raise RuntimeError(
            f"INT8 backend {backend} is not supported"
        )

    torch.backends.quantized.engine = backend

    print(
        f"[TTS INT8] Quantization backend: {backend}",
        flush=True
    )

    blocks = transformer.transformer_blocks

    linear_count = sum(
        isinstance(module, nn.Linear)
        for module in blocks.modules()
    )

    print(
        f"[TTS INT8] Quantizing {linear_count} linear layers",
        flush=True
    )

    blocks.eval()

    quantize_dynamic(
        blocks,
        {nn.Linear},
        dtype=torch.qint8,
        inplace=True
    )

    quantized_count = sum(
        isinstance(module, torch.ao.nn.quantized.dynamic.Linear)
        for module in blocks.modules()
    )

    if quantized_count == 0:
        raise RuntimeError("No INT8 layers installed")

    cfm._sks_int8_installed = True

    print(
        f"[TTS OPTIMIZER V4] "
        f"INT8 enabled | Layers: {quantized_count}",
        flush=True
    )