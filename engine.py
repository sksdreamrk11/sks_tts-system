
import os
import time
import json
import hashlib
import threading
import subprocess
import uuid
import re
import secrets


from tts_diagnostics import (
    install_diagnostics,
    start_watchdog,
    stop_watchdog
)

from pathlib import Path
import config
# from inference_optimizer import install_inference_optimizer

# from inference_optimizer import (
#     install_inference_optimizer,
#     install_cpu_bf16_optimizer
# )

# import config

# os.environ["OMP_NUM_THREADS"] = str(
#     config.CPU_THREADS
# )

# os.environ["MKL_NUM_THREADS"] = str(
#     config.CPU_THREADS
# )

os.environ["OMP_NUM_THREADS"] = str(
    config.CPU_THREADS
)

os.environ["MKL_NUM_THREADS"] = str(
    config.CPU_THREADS
)

import torch

from inference_optimizer import (
    install_inference_optimizer,
    install_cpu_bf16_optimizer,
    install_cpu_int8_optimizer
)

# import torch
import numpy as np
import soundfile as sf
import psutil

from transformers import AutoModel


# ==========================================
# ENGINE EXCEPTIONS
# ==========================================

class EngineBusyError(Exception):
    pass


# ==========================================
# INDICF5 V12 ENGINE
# ==========================================

class DivineTTSEngine:

    def __init__(self):

        self.model = None
        self.voices = {}

        self.generation_lock = threading.Lock()
        self.load_lock = threading.Lock()

        self.device = self.detect_device()

        self.metrics = {
            "generated": 0,
            "cache_hits": 0,
            "failed": 0,
            "last_generation_seconds": 0,
            "last_audio_seconds": 0,
            "last_rtf": 0,
            "peak_vram_gb": 0,
            "peak_reserved_vram_gb": 0
        }

        torch.set_num_threads(
            config.CPU_THREADS
        )

        torch.set_num_interop_threads(1)

        torch.set_default_device("cpu")

        self.load_voices()


    # ======================================
    # DEVICE DETECTION
    # ======================================

    def detect_device(self):

        if config.DEVICE_MODE == "cpu":
            return "cpu"

        if config.DEVICE_MODE == "cuda":

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA requested but unavailable"
                )

            return "cuda"

        return (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )


    # ======================================
    # LOAD AND VERIFY VOICES
    # ======================================

    def load_voices(self):

        with open(
            config.VOICE_CONFIG_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            saved_voices = json.load(file)

        print("\nVERIFYING VOICE REFERENCES")

        for voice_id in config.ALLOWED_VOICES:

            voice = saved_voices[voice_id]

            if not voice.get("enabled_for_demo"):
                raise RuntimeError(
                    f"Voice disabled: {voice_id}"
                )

            audio_path = (
                config.BACKUP_DIR / voice["audio"]
            ).resolve()

            if not audio_path.is_file():
                raise FileNotFoundError(audio_path)

            reference_hash = hashlib.sha256(
                audio_path.read_bytes()
            ).hexdigest()

            expected_hash = (
                config.EXPECTED_VOICE_HASHES[voice_id]
            )

            if not reference_hash.startswith(
                expected_hash
            ):
                raise RuntimeError(
                    f"Voice hash mismatch: {voice_id}"
                )

            info = sf.info(str(audio_path))

            if info.samplerate != config.SAMPLE_RATE:
                raise RuntimeError(
                    f"Invalid sample rate: {voice_id}"
                )

            if info.channels != 1:
                raise RuntimeError(
                    f"Invalid channels: {voice_id}"
                )

            if not 2 <= info.duration < 15:
                raise RuntimeError(
                    f"Invalid duration: {voice_id}"
                )

            transcript = voice["transcript"].strip()

            if not any(
                "\u0900" <= char <= "\u097f"
                for char in transcript
            ):
                raise RuntimeError(
                    f"Invalid transcript: {voice_id}"
                )

            speed = (
                float(voice.get("speed", 1.0))
                if voice_id == "about_male"
                else 1.0
            )

            if not 0.5 <= speed <= 2.0:
                raise RuntimeError(
                    f"Invalid speaking speed: {voice_id}"
                )

            # self.voices[voice_id] = {
            #     "name": voice["name"],
            #     "audio": str(audio_path),
            #     "transcript": transcript,
            #     "speed": 1.0,
            #     "duration": info.duration,
            #     "reference_hash": reference_hash
            # }

            speed = (
                float(voice.get("speed", 1.0))
                if voice_id == "about_male"
                else 1.0
            )

            if not 0.5 <= speed <= 2.0:
                raise RuntimeError(
                    f"Invalid speaking speed: {voice_id}"
                )

            self.voices[voice_id] = {
                "name": voice["name"],
                "audio": str(audio_path),
                "transcript": transcript,
                "speed": speed,
                "duration": info.duration,
                "reference_hash": reference_hash
            }

            print(
                f"{voice_id}: VERIFIED | "
                f"{info.duration:.2f}s | "
                f"{reference_hash[:16]}"
            )


    # ======================================
    # LOAD MODEL ONCE
    # ======================================

    def load_model(self):

        with self.load_lock:

            if self.model is not None:
                return

            print("\nLoading IndicF5 V12...")

            print("Device:", self.device)

            start = time.perf_counter()

            model = AutoModel.from_pretrained(
                config.MODEL_ID,
                revision=config.MODEL_REVISION,
                trust_remote_code=True,
                cache_dir=str(config.MODEL_DIR),
                low_cpu_mem_usage=False
            ).to(self.device).eval()

            forward_globals = (
                model.forward.__globals__
            )

            original_infer_process = (
                forward_globals.get("infer_process")
            )

            if not callable(original_infer_process):
                raise RuntimeError(
                    "infer_process not found"
                )

            def optimized_infer_process(
                *args,
                **kwargs
            ):

                kwargs["nfe_step"] = (
                    config.NFE_STEPS
                )

                kwargs["device"] = self.device

                return original_infer_process(
                    *args,
                    **kwargs
                )

            # forward_globals["infer_process"] = (
            #     optimized_infer_process
            # )

            # self.model = model

            forward_globals["infer_process"] = (
                optimized_infer_process
            )

            install_diagnostics(
                model,
                original_infer_process
            )
            # install_inference_optimizer(model)

            if os.getenv("TTS_INFERENCE_OPTIMIZER", "false").strip().lower() == "true":
                install_inference_optimizer(model)

            if config.CPU_BF16_ENABLED:
                if self.device != "cpu":

                    raise RuntimeError(
                        "CPU BF16 require CPU device"
                    )

                install_cpu_bf16_optimizer(model)


            if os.getenv(
                "TTS_CPU_INT8", "false"
            ).strip().lower() == "true":

                if self.device != "cpu":
                    raise RuntimeError(
                        "INT8 requires CPU device"
                    )

                if config.CPU_BF16_ENABLED:
                    raise RuntimeError(
                        "INT8 and BF16 cannot be combined"
                    )

                install_cpu_int8_optimizer(model)

            self.model = model

            print("MODEL LOADED SUCCESSFULLY")

            print(
                "Loading time:",
                round(time.perf_counter() - start, 2),
                "seconds"
            )

            print("NFE Steps:", config.NFE_STEPS)


    # ======================================
    # NORMALIZE TEXT
    # ======================================

    @staticmethod
    def normalize_text(text):

        return " ".join(text.split())


    # ======================================
    # SENTENCE-AWARE 600 BYTE CHUNKING
    # ======================================

    def split_text(self, text):

        text = self.normalize_text(text)

        if not text:
            return []

        words = text.split(" ")

        chunks = []

        sentence_pattern = re.compile(
            r"""[।॥.!?]["'”’»)\]]*$"""
        )

        phrase_pattern = re.compile(
            r"""[,;:—–]["'”’»)\]]*$"""
        )

        index = 0

        while index < len(words):

            end = index

            while end < len(words):

                candidate = " ".join(
                    words[index:end + 1]
                )

                size = len(
                    candidate.encode("utf-8")
                )

                if size > config.MAX_CHUNK_BYTES:
                    break

                end += 1

            if end == index:

                raise ValueError(
                    "Single word exceeds chunk limit"
                )

            cut = end

            if end < len(words):

                sentence_cut = None
                phrase_cut = None

                for position in range(index, end):

                    word = words[position]

                    if sentence_pattern.search(word):

                        sentence_cut = position + 1

                    elif phrase_pattern.search(word):

                        phrase_cut = position + 1

                if sentence_cut is not None:
                    cut = sentence_cut

                elif phrase_cut is not None:
                    cut = phrase_cut

            chunk = " ".join(
                words[index:cut]
            )

            chunks.append(chunk)

            index = cut

        if " ".join(chunks) != text:

            raise RuntimeError(
                "Chunk text integrity failed"
            )

        if any(
            len(chunk.encode("utf-8"))
            > config.MAX_CHUNK_BYTES
            for chunk in chunks
        ):

            raise RuntimeError(
                "Chunk byte limit exceeded"
            )

        return chunks


    # ======================================
    # PREPARE GENERATED AUDIO
    # ======================================

    @staticmethod
    def prepare_audio(audio):

        if isinstance(audio, torch.Tensor):

            audio = (
                audio.detach().cpu().numpy()
            )

        audio = np.asarray(audio)

        if np.issubdtype(
            audio.dtype,
            np.signedinteger
        ):

            info = np.iinfo(audio.dtype)

            audio = (
                audio.astype(np.float32)
                / abs(float(info.min))
            )

        else:

            audio = audio.astype(np.float32)

        audio = np.squeeze(audio)

        if audio.ndim != 1 or audio.size == 0:
            raise ValueError("Invalid audio shape")

        if not np.isfinite(audio).all():
            raise ValueError("Invalid audio values")

        peak = np.max(np.abs(audio))

        if peak == 0:
            raise ValueError("Silent audio")

        if peak > 0.98:
            audio = audio * (0.98 / peak)

        return audio.astype(np.float32)


    # ======================================
    # PERSISTENT CACHE KEY
    # ======================================

    def get_cache_key(self, text, voice_id):

        voice = self.voices[voice_id]

        payload = {
            "version": config.CACHE_VERSION,
            "voice": voice_id,
            "speed": voice["speed"],
            "reference_hash": voice["reference_hash"],
            "transcript": voice["transcript"],
            "text": text
        }

        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()


    # ======================================
    # CACHE RESPONSE
    # ======================================

    def cached_response(
        self,
        voice_id,
        audio_path
    ):

        self.metrics["cache_hits"] += 1

        print(
            "[V12 CACHE HIT]",
            audio_path.name
        )

        return {
            "success": True,
            "cached": True,
            "voice": voice_id,
            "audio_file": audio_path.name,
            "quality_verified": False
        }


    # ======================================
    # GENERATE SPEECH
    # ======================================

    def generate(self, text, voice_id):

        text = self.normalize_text(text)

        if not text:
            raise ValueError("Text is empty")

        if len(text) > config.MAX_TEXT_LENGTH:
            raise ValueError("Text too long")

        if voice_id not in self.voices:
            raise ValueError("Invalid voice")

        cache_key = self.get_cache_key(
            text,
            voice_id
        )

        audio_path = (
            config.CACHE_DIR
            / f"{cache_key}.mp3"
        )

        if (
            audio_path.is_file()
            and audio_path.stat().st_size > 0
        ):

            return self.cached_response(
                voice_id,
                audio_path
            )

        if not self.generation_lock.acquire(
            blocking=False
        ):

            raise EngineBusyError(
                "TTS engine is busy"
            )

        temp_id = uuid.uuid4().hex

        temp_wav = (
            config.CACHE_DIR / f"{temp_id}.wav"
        )

        temp_mp3 = (
            config.CACHE_DIR / f"{temp_id}.mp3"
        )

        try:

            if (
                audio_path.is_file()
                and audio_path.stat().st_size > 0
            ):

                return self.cached_response(
                    voice_id,
                    audio_path
                )

            self.load_model()

            voice = self.voices[voice_id]

            chunks = self.split_text(text)

            print("\n[V12 GENERATION START]")

            print("Device:", self.device)
            print("Voice:", voice_id)
            print("Chunks:", len(chunks))

            if self.device == "cuda":

                torch.cuda.synchronize()

                torch.cuda.reset_peak_memory_stats()

            start = time.perf_counter()

            generated_parts = []

            pause = np.zeros(
                int(
                    config.SAMPLE_RATE
                    * config.INTERNAL_PAUSE_SECONDS
                ),
                dtype=np.float32
            )

            for index, chunk in enumerate(chunks):

                print(
                    f"Generating chunk "
                    f"{index + 1}/{len(chunks)}"
                )

                # chunk_start = time.perf_counter()

                # with torch.inference_mode():

                #     audio = self.model(
                #         chunk,
                #         ref_audio_path=voice["audio"],
                #         ref_text=voice["transcript"]
                #     )

                # audio = self.prepare_audio(audio)


                chunk_start = time.perf_counter()

                print(
                    "[TTS DIAGNOSTICS] External chunk bytes:",
                    len(chunk.encode("utf-8")),
                    flush=True
                )

                start_watchdog()

                try:

                    with torch.inference_mode():

                        audio = self.model(
                            chunk,
                            ref_audio_path=voice["audio"],
                            ref_text=voice["transcript"]
                        )

                finally:

                    stop_watchdog()             

                print(
                    "[TTS DIAGNOSTICS] Model forward completed:",
                    round(time.perf_counter() - chunk_start, 2),
                    "seconds",
                    flush=True
                )

                audio = self.prepare_audio(audio)

                generated_parts.append(audio)

                if index < len(chunks) - 1:
                    generated_parts.append(pause)

                print(
                    "Chunk completed:",
                    round(
                        time.perf_counter()
                        - chunk_start,
                        2
                    ),
                    "seconds"
                )

            combined = self.prepare_audio(
                np.concatenate(generated_parts)
            )

            audio_seconds = (
                len(combined)
                / config.SAMPLE_RATE
            )

            sf.write(
                str(temp_wav),
                combined,
                config.SAMPLE_RATE,
                subtype="PCM_16"
            )

            # subprocess.run(
            #     [
            #         "ffmpeg",
            #         "-y",
            #         "-v", "error",
            #         "-i", str(temp_wav),
            #         "-ar", str(config.SAMPLE_RATE),
            #         "-ac", "1",
            #         "-c:a", "libmp3lame",
            #         "-b:a", config.MP3_BITRATE,
            #         str(temp_mp3)
            #     ],
            #     check=True,
            #     timeout=60
            # )

            speed = voice["speed"]

            ffmpeg_command = [
                "ffmpeg",
                "-y",
                "-v", "error",
                "-i", str(temp_wav)
            ]


            if voice_id == "about_male" and speed != 1.0:

                ffmpeg_command.extend([
                    "-af", f"atempo={speed}"
                ])

                print(
                    f"Speaking speed applied: "
                    f"{voice_id} | {speed}x"
                )


            ffmpeg_command.extend([
                "-ar", str(config.SAMPLE_RATE),
                "-ac", "1",
                "-c:a", "libmp3lame",
                "-b:a", config.MP3_BITRATE,
                str(temp_mp3)
            ])

            subprocess.run(
                ffmpeg_command,
                check=True,
                timeout=60
            )

            audio_seconds = float(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v", "error",
                        "-show_entries", "format=duration",
                        "-of", "default=noprint_wrappers=1:nokey=1",
                        str(temp_mp3)
                    ],
                    text=True,
                    timeout=30
                ).strip()
            )



            if (
                not temp_mp3.is_file()
                or temp_mp3.stat().st_size == 0
            ):

                raise RuntimeError(
                    "MP3 conversion failed"
                )

            os.replace(temp_mp3, audio_path)

            peak_vram = 0
            peak_reserved = 0

            if self.device == "cuda":

                torch.cuda.synchronize()

                peak_vram = (
                    torch.cuda.max_memory_allocated()
                    / 1024**3
                )

                peak_reserved = (
                    torch.cuda.max_memory_reserved()
                    / 1024**3
                )

            generation_seconds = (
                time.perf_counter() - start
            )

            rtf = (
                generation_seconds
                / audio_seconds
            )

            self.metrics["generated"] += 1

            self.metrics.update({
                "last_generation_seconds": round(
                    generation_seconds, 3
                ),
                "last_audio_seconds": round(
                    audio_seconds, 3
                ),
                "last_rtf": round(rtf, 3),
                "peak_vram_gb": round(
                    peak_vram, 3
                ),
                "peak_reserved_vram_gb": round(
                    peak_reserved, 3
                )
            })

            print("[V12 GENERATION COMPLETE]")

            print(
                f"Generation: {generation_seconds:.2f}s"
            )

            print(
                f"Audio: {audio_seconds:.2f}s"
            )

            print(f"RTF: {rtf:.3f}")

            print("Saved:", audio_path)

            return {
                "success": True,
                "cached": False,
                "voice": voice_id,
                "audio_file": audio_path.name,
                "audio_seconds": round(
                    audio_seconds, 3
                ),
                "generation_seconds": round(
                    generation_seconds, 3
                ),
                "rtf": round(rtf, 3),
                "peak_vram_gb": round(
                    peak_vram, 3
                ),
                "external_chunks": len(chunks),
                "quality_verified": False
            }

        except Exception:

            self.metrics["failed"] += 1

            raise

        finally:

            try:

                temp_wav.unlink(missing_ok=True)
                temp_mp3.unlink(missing_ok=True)

            finally:

                self.generation_lock.release()


    # ======================================
    # ENGINE HEALTH
    # ======================================

    def health(self):

        ram = psutil.virtual_memory()

        result = {
            "success": True,
            "engine": "IndicF5",
            "version": config.API_VERSION,
            "model_loaded": self.model is not None,
            "device": self.device,
            "cuda": self.device == "cuda",
            "voices": len(self.voices),
            "status": (
                "ready"
                if self.model is not None
                else "not_loaded"
            ),
            "nfe_steps": config.NFE_STEPS,
            "max_chunk_bytes": config.MAX_CHUNK_BYTES,
            "chunk_strategy": "sentence_aware",
            "reference_version": "V12",
            "gpu_busy": self.generation_lock.locked(),
            "total_ram_gb": round(
                ram.total / 1024**3, 2
            ),
            "available_ram_gb": round(
                ram.available / 1024**3, 2
            ),
            "cache_version": config.CACHE_VERSION
        }

        if self.device == "cuda":

            free, total = torch.cuda.mem_get_info()

            result.update({
                "gpu": torch.cuda.get_device_name(0),
                "total_vram_gb": round(
                    total / 1024**3, 2
                ),
                "free_vram_gb": round(
                    free / 1024**3, 2
                )
            })

        return result


    # ======================================
    # AVAILABLE VOICES
    # ======================================

    def list_voices(self):

        return [
            {
                "id": voice_id,
                "name": voice["name"],
                "engine": "indicf5",
                "speed": voice["speed"],
                "experimental": True
            }

            for voice_id, voice
            in self.voices.items()
        ]


    # ======================================
    # ENGINE METRICS
    # ======================================

    def get_metrics(self):

        return {
            "success": True,
            "version": config.API_VERSION,
            "device": self.device,
            "gpu_busy": self.generation_lock.locked(),
            "max_chunk_bytes": config.MAX_CHUNK_BYTES,
            **self.metrics
        }
