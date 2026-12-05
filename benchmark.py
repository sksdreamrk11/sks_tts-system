import os
import argparse
import tempfile
import time
import json
import random
import statistics
from pathlib import Path

import shutil


parser = argparse.ArgumentParser()

parser.add_argument(
    "--threads",
    type=int,
    choices=[1, 2, 4, 6],
    required=True
)

parser.add_argument(
    "--runs",
    type=int,
    default=1
)

args = parser.parse_args()

if args.runs < 1:
    parser.error("--runs must be at least 1")


# Configure threads before importing PyTorch

os.environ["TTS_DEVICE"] = "cpu"
os.environ["TTS_CPU_THREADS"] = str(args.threads)
os.environ["OMP_NUM_THREADS"] = str(args.threads)
os.environ["MKL_NUM_THREADS"] = str(args.threads)


import config
from engine import DivineTTSEngine

import torch
import numpy as np


# Fixed benchmark configuration

VOICE = "narendra"
SEED = 42

TEXT = (
    "याठिकाणी सांख्य म्हणजे शरीर आणि आत्म्याचे "
    "पृथक्करण होय. श्रीकृष्णांनी आत्म्याचे "
    "विस्तृत विवेचन केले आहे."
)


def reset_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def main():

    results = []

    original_cache = config.CACHE_DIR

    with tempfile.TemporaryDirectory(
        prefix="sks_tts_benchmark_"
    ) as temp_dir:

        benchmark_root = Path(temp_dir)

        try:

            config.CACHE_DIR = (
                benchmark_root / "warmup"
            )

            config.CACHE_DIR.mkdir()

            print("\n========== BENCHMARK ==========")

            print("CPU threads:", args.threads)
            print("NFE steps:", config.NFE_STEPS)
            print("Voice:", VOICE)
            print("Seed:", SEED)
            print("Text characters:", len(TEXT))
            print("Text bytes:", len(TEXT.encode("utf-8")))
            print("Production cache:", original_cache)
            print("Temporary cache:", benchmark_root)

            engine = DivineTTSEngine()

            load_start = time.perf_counter()

            engine.load_model()

            load_seconds = (
                time.perf_counter() - load_start
            )

            print(
                "Model loading seconds:",
                round(load_seconds, 3)
            )

            print(
                "Actual PyTorch threads:",
                torch.get_num_threads()
            )

            print("\n========== WARM-UP ==========")

            reset_seed()

            warmup = engine.generate(
                text=TEXT,
                voice_id=VOICE
            )

            if warmup.get("cached"):
                raise RuntimeError(
                    "Unexpected warm-up cache hit"
                )

            print("\nWarm-up completed")

            for run in range(1, args.runs + 1):

                print(
                    f"\n========== RUN {run} =========="
                )

                config.CACHE_DIR = (
                    benchmark_root / f"run_{run}"
                )

                config.CACHE_DIR.mkdir()

                reset_seed()

                start = time.perf_counter()

                result = engine.generate(
                    text=TEXT,
                    voice_id=VOICE
                )

                elapsed = (
                    time.perf_counter() - start
                )

                if result.get("cached"):
                    raise RuntimeError(
                        "Invalid benchmark: cache hit"
                    )

                record = {
                    "run": run,
                    "threads": args.threads,
                    "nfe_steps": config.NFE_STEPS,
                    "voice": VOICE,
                    "cached": result["cached"],
                    "generation_seconds":
                        result["generation_seconds"],
                    "audio_seconds":
                        result["audio_seconds"],
                    "rtf": result["rtf"],
                    "total_seconds": round(elapsed, 3)
                }

                results.append(record)

                quality_dir = Path("benchmark_audio")
                quality_dir.mkdir(exist_ok=True)

                saved_audio = quality_dir / (
                    f"{VOICE}_nfe{config.NFE_STEPS}"
                    f"_threads{args.threads}_run{run}.mp3"
                )

                shutil.copy2(
                    config.CACHE_DIR / result["audio_file"],
                    saved_audio
                )

                print("Quality test audio:", saved_audio)

                print(
                    json.dumps(record, indent=2)
                )

            summary = {
                "threads": args.threads,
                "runs": len(results),
                "model_load_seconds":
                    round(load_seconds, 3),
                "average_generation_seconds": round(
                    statistics.mean(
                        r["generation_seconds"]
                        for r in results
                    ), 3
                ),
                "average_audio_seconds": round(
                    statistics.mean(
                        r["audio_seconds"]
                        for r in results
                    ), 3
                ),
                "average_rtf": round(
                    statistics.mean(
                        r["rtf"]
                        for r in results
                    ), 3
                ),
                "results": results
            }

            print("\n========== FINAL RESULT ==========")

            print(
                json.dumps(summary, indent=2)
            )

        finally:

            config.CACHE_DIR = original_cache


if __name__ == "__main__":
    main()