
import time
import inspect

import torch
import numpy as np
import soundfile as sf
import torchaudio

import config

from engine import DivineTTSEngine


engine = DivineTTSEngine()
engine.load_model()

voice = engine.voices["narendra"]

TEST_TEXT = (
    "मन शांत ठेवून प्रत्येक संकटावर मात करता येते."
)

EXTRA_DURATION = 0.35
SEED = 42

forward_globals = engine.model.forward.__globals__

existing_wrapper = forward_globals["infer_process"]

original_infer = inspect.getclosurevars(
    existing_wrapper
).nonlocals["original_infer_process"]


def diagnostic_infer(*args, **kwargs):

    ref_audio = args[0]
    ref_text = args[1]
    gen_text = args[2]

    audio, sr = torchaudio.load(ref_audio)

    if not ref_text.endswith(" "):
        raise RuntimeError(
            "Unexpected reference text format"
        )

    if sr != config.SAMPLE_RATE:
        raise RuntimeError(
            "Unexpected reference sample rate"
        )

    hop_length = 256

    ref_frames = audio.shape[-1] // hop_length

    ref_bytes = len(
        (ref_text + " ").encode("utf-8")
    )

    gen_bytes = len(
        gen_text.encode("utf-8")
    )

    speed = kwargs.get("speed", 1.0)

    gen_frames = int(
        ref_frames / ref_bytes
        * gen_bytes / speed
    )

    original_duration = (
        (ref_frames + gen_frames)
        * hop_length / sr
    )

    kwargs["fix_duration"] = (
        original_duration + EXTRA_DURATION
    )

    kwargs["nfe_step"] = config.NFE_STEPS
    kwargs["device"] = engine.device

    print("\n===== DURATION DIAGNOSTIC =====")

    print("Reference bytes:", ref_bytes)
    print("Target bytes:", gen_bytes)

    print(
        "Estimated generated seconds:",
        round(gen_frames * hop_length / sr, 3)
    )

    print("Extra duration:", EXTRA_DURATION)

    return original_infer(*args, **kwargs)


forward_globals["infer_process"] = diagnostic_infer

torch.manual_seed(SEED)
np.random.seed(SEED)

start = time.perf_counter()

try:

    with torch.inference_mode():

        audio = engine.model(
            TEST_TEXT,
            ref_audio_path=voice["audio"],
            ref_text=voice["transcript"]
        )

    audio = engine.prepare_audio(audio)

    output_file = (
        config.OUTPUT_DIR
        / "narendra_boundary_extra350ms.wav"
    )

    sf.write(
        str(output_file),
        audio,
        config.SAMPLE_RATE,
        subtype="PCM_16"
    )

    print("\n===== TEST COMPLETED =====")

    print(
        "Audio seconds:",
        round(len(audio) / config.SAMPLE_RATE, 3)
    )

    print(
        "Generation seconds:",
        round(time.perf_counter() - start, 2)
    )

    print("Saved:", output_file)

finally:

    forward_globals["infer_process"] = existing_wrapper
