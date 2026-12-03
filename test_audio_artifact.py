
import time

import torch
import numpy as np
import soundfile as sf

import config

from engine import DivineTTSEngine


engine = DivineTTSEngine()

engine.load_model()

voice = engine.voices["narendra"]

TEST_TEXT = (
    "मन शांत ठेवून प्रत्येक संकटावर मात करता येते."
)

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

print("\nARTIFACT DIAGNOSTIC TEST")

print("Voice: Narendra")
print("Seed:", SEED)
print("NFE:", config.NFE_STEPS)
print("Text:", TEST_TEXT)

start = time.perf_counter()

with torch.inference_mode():

    audio = engine.model(
        TEST_TEXT,
        ref_audio_path=voice["audio"],
        ref_text=voice["transcript"]
    )

audio = engine.prepare_audio(audio)

output_file = (
    config.OUTPUT_DIR
    / "narendra_artifact_seed42.wav"
)

sf.write(
    str(output_file),
    audio,
    config.SAMPLE_RATE,
    subtype="PCM_16"
)

print("\nGENERATION COMPLETED")

print(
    "Generation seconds:",
    round(time.perf_counter() - start, 2)
)

print(
    "Audio seconds:",
    round(len(audio) / config.SAMPLE_RATE, 3)
)

print("Saved:", output_file)
