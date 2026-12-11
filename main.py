
# import re
# import secrets
# import logging
# import shutil

# from contextlib import asynccontextmanager
# from typing import Optional

# from fastapi import (
#     FastAPI,
#     Header,
#     HTTPException,
#     Depends
# )

# from fastapi.responses import FileResponse

# from pydantic import BaseModel, Field

# from starlette.concurrency import run_in_threadpool

# import uvicorn

# import config

# from engine import (
#     DivineTTSEngine,
#     EngineBusyError
# )


# # ==========================================
# # LOGGING
# # ==========================================

# logging.basicConfig(
#     level=logging.INFO,
#     format=(
#         "%(asctime)s | "
#         "%(levelname)s | "
#         "%(message)s"
#     )
# )

# logger = logging.getLogger("SKS-TTS")


# # ==========================================
# # ENGINE INSTANCE
# # ==========================================

# engine = DivineTTSEngine()


# # ==========================================
# # APPLICATION STARTUP
# # ==========================================

# @asynccontextmanager
# async def lifespan(app: FastAPI):

#     logger.info("Starting SKS Dream TTS V12")

#     if shutil.which("ffmpeg") is None:
#         raise RuntimeError(
#             "FFmpeg not found in system PATH"
#         )

#     await run_in_threadpool(
#         engine.load_model
#     )

#     logger.info("TTS engine ready")
#     logger.info("Device: %s", engine.device)
#     logger.info("Voices: %s", len(engine.voices))
#     logger.info("NFE: %s", config.NFE_STEPS)

#     yield

#     logger.info("SKS Dream TTS stopped")


# # ==========================================
# # API APPLICATION
# # ==========================================

# app = FastAPI(
#     title="SKS Dream IndicF5 TTS",
#     version="12.0",
#     lifespan=lifespan,
#     docs_url=None,
#     redoc_url=None,
#     openapi_url=None
# )


# # ==========================================
# # API AUTHENTICATION
# # ==========================================

# def verify_api_token(
#     authorization: Optional[str] = Header(
#         default=None
#     )
# ):

#     expected = f"Bearer {config.API_TOKEN}"

#     if not authorization:
#         raise HTTPException(
#             status_code=401,
#             detail="Authorization required",
#             headers={
#                 "WWW-Authenticate": "Bearer"
#             }
#         )

#     if not secrets.compare_digest(
#         authorization.encode("utf-8"),
#         expected.encode("utf-8")
#     ):

#         raise HTTPException(
#             status_code=401,
#             detail="Invalid API token",
#             headers={
#                 "WWW-Authenticate": "Bearer"
#             }
#         )

#     return True


# # ==========================================
# # REQUEST SCHEMA
# # ==========================================

# class TTSRequest(BaseModel):

#     text: str = Field(
#         ...,
#         min_length=1,
#         max_length=config.MAX_TEXT_LENGTH
#     )

#     voice: str = Field(
#         default=config.DEFAULT_VOICE
#     )


# # ==========================================
# # HEALTH ENDPOINT
# # ==========================================

# @app.get(
#     "/health",
#     dependencies=[
#         Depends(verify_api_token)
#     ]
# )
# def health():

#     return engine.health()


# # ==========================================
# # VOICES ENDPOINT
# # ==========================================

# @app.get(
#     "/voices",
#     dependencies=[
#         Depends(verify_api_token)
#     ]
# )
# def voices():

#     return {
#         "success": True,
#         "voices": engine.list_voices()
#     }


# # ==========================================
# # GENERATE AUDIO ENDPOINT
# # ==========================================

# @app.post(
#     "/generate",
#     dependencies=[
#         Depends(verify_api_token)
#     ]
# )
# def generate(request: TTSRequest):

#     text = engine.normalize_text(
#         request.text
#     )

#     voice_id = request.voice

#     if not text:

#         raise HTTPException(
#             status_code=400,
#             detail="Text cannot be empty"
#         )

#     if voice_id not in engine.voices:

#         raise HTTPException(
#             status_code=400,
#             detail="Invalid voice"
#         )

#     try:

#         engine.split_text(text)

#     except ValueError as error:

#         raise HTTPException(
#             status_code=400,
#             detail=str(error)
#         ) from error

#     if engine.model is None:

#         raise HTTPException(
#             status_code=503,
#             detail="TTS engine unavailable"
#         )

#     try:

#         return engine.generate(
#             text=text,
#             voice_id=voice_id
#         )

#     except EngineBusyError:

#         raise HTTPException(
#             status_code=503,
#             detail="TTS engine is busy",
#             headers={
#                 "Retry-After": "3"
#             }
#         )

#     except Exception:

#         logger.exception(
#             "TTS generation failed"
#         )

#         raise HTTPException(
#             status_code=500,
#             detail="Audio generation failed"
#         )


# # ==========================================
# # DOWNLOAD GENERATED AUDIO
# # ==========================================

# @app.get(
#     "/audio/{filename}",
#     dependencies=[
#         Depends(verify_api_token)
#     ]
# )
# def get_audio(filename: str):

#     if not re.fullmatch(
#         r"[a-f0-9]{64}\.mp3",
#         filename
#     ):

#         raise HTTPException(
#             status_code=400,
#             detail="Invalid audio filename"
#         )

#     audio_path = (
#         config.CACHE_DIR / filename
#     ).resolve()

#     if (
#         audio_path.parent
#         != config.CACHE_DIR.resolve()
#     ):

#         raise HTTPException(
#             status_code=400,
#             detail="Invalid audio path"
#         )

#     if (
#         not audio_path.is_file()
#         or audio_path.stat().st_size == 0
#     ):

#         raise HTTPException(
#             status_code=404,
#             detail="Audio file not found"
#         )

#     return FileResponse(
#         path=str(audio_path),
#         media_type="audio/mpeg",
#         headers={
#             "Cache-Control": "private, no-store",
#             "X-Content-Type-Options": "nosniff"
#         }
#     )


# # ==========================================
# # ENGINE METRICS
# # ==========================================

# @app.get(
#     "/metrics",
#     dependencies=[
#         Depends(verify_api_token)
#     ]
# )
# def metrics():

#     return engine.get_metrics()


# # ==========================================
# # START LOCAL SERVER
# # ==========================================

# if __name__ == "__main__":

#     uvicorn.run(
#         app,
#         host=config.API_HOST,
#         port=config.API_PORT,
#         workers=1,
#         reload=False,
#         log_level="info"
#     )




import re
import secrets
import logging
import shutil
import asyncio

import os
import platform
from pathlib import Path

import psutil

import os
import re
import hmac
import base64
import hashlib
import tempfile
import subprocess





from fastapi import Request

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import (
    FastAPI,
    Header,
    HTTPException,
    Depends
)

from fastapi.responses import FileResponse

from pydantic import BaseModel, Field

from starlette.concurrency import run_in_threadpool

import uvicorn

import config

from engine import (
    DivineTTSEngine,
    EngineBusyError
)

import torch


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(message)s"
    )
)

logger = logging.getLogger("SKS-TTS")


# ==========================================
# ENGINE INSTANCE
# ==========================================

engine = DivineTTSEngine()

# ========================================
# GENERATION REQUEST MANAGEMENT
# ========================================

MAX_PENDING_GENERATIONS = 10
# MAX_BACKGROUND_GENERATIONS = 2
MAX_BACKGROUND_GENERATIONS = 1

PRIORITY_ACTIVE = 0
PRIORITY_SELECTED = 1
PRIORITY_PREFETCH = 2
PRIORITY_BACKGROUND = 3

generation_queue_lock = asyncio.Lock()

generation_condition = asyncio.Condition(
    generation_queue_lock
)


# generation_queue_lock = asyncio.Lock()

pending_generations = {}
generation_waiters = {}
generation_priorities = {}

running_generations = set()
async_generation_keys = set()

generation_queue = asyncio.Lock()

# ==========================================
# APPLICATION STARTUP
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting SKS Dream TTS V12")

    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg not found in system PATH"
        )

    await run_in_threadpool(
        engine.load_model
    )

    logger.info("TTS engine ready")
    logger.info("Device: %s", engine.device)
    logger.info("Voices: %s", len(engine.voices))
    logger.info("NFE: %s", config.NFE_STEPS)

    yield

    logger.info("SKS Dream TTS stopped")


# ==========================================
# API APPLICATION
# ==========================================

app = FastAPI(
    title="SKS Dream IndicF5 TTS",
    version="12.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None
)


# ==========================================
# API AUTHENTICATION
# ==========================================

def verify_api_token(
    authorization: Optional[str] = Header(
        default=None
    )
):

    expected = f"Bearer {config.API_TOKEN}"

    if not authorization:
        raise HTTPException(
            status_code=401,
            detail="Authorization required",
            headers={
                "WWW-Authenticate": "Bearer"
            }
        )

    if not secrets.compare_digest(
        authorization.encode("utf-8"),
        expected.encode("utf-8")
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid API token",
            headers={
                "WWW-Authenticate": "Bearer"
            }
        )

    return True


# ==========================================
# REQUEST SCHEMA
# ==========================================

class TTSRequest(BaseModel):

    text: str = Field(
        ...,
        min_length=1,
        max_length=config.MAX_TEXT_LENGTH
    )

    voice: str = Field(
        default=config.DEFAULT_VOICE
    )

    priority: int = Field(
        default=PRIORITY_ACTIVE,
        ge=PRIORITY_ACTIVE,
        le=PRIORITY_BACKGROUND
    )



class AudioCacheImportRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=3000
    )

    voice: str

    cache_key: str = Field(
        min_length=64,
        max_length=64
    )

    cache_version: str

    audio_base64: str = Field(
        min_length=1,
        max_length=2800000
    )

    sha256: str = Field(
        min_length=64,
        max_length=64
    )

# ==========================================
# HEALTH ENDPOINT
# ==========================================

@app.get(
    "/health",
    dependencies=[
        Depends(verify_api_token)
    ]
)
def health():

    return engine.health()


# ==========================================
# VOICES ENDPOINT
# ==========================================

@app.get(
    "/voices",
    dependencies=[
        Depends(verify_api_token)
    ]
)
def voices():

    return {
        "success": True,
        "voices": engine.list_voices()
    }


# ==========================================
# MANAGED AUDIO GENERATION
# ==========================================

# async def managed_generation(
#     cache_key,
#     text,
#     voice_id
# ):

#     try:

#         async with generation_queue:

#             logger.info(
#                 "Generation processing | Voice: %s | Key: %s",
#                 voice_id,
#                 cache_key[:12]
#             )

#             result = await run_in_threadpool(
#                 engine.generate,
#                 text,
#                 voice_id
#             )

#             return result

#     finally:

#         async with generation_queue_lock:

#             pending_generations.pop(
#                 cache_key,
#                 None
#             )



# async def managed_generation(
#     cache_key,
#     text,
#     voice_id
# ):

#     current_task = asyncio.current_task()

#     try:

#         async with generation_queue:

#             async with generation_queue_lock:

#                 running_generations.add(
#                     cache_key
#                 )

#             logger.info(
#                 "Generation processing | Voice: %s | Key: %s",
#                 voice_id,
#                 cache_key[:12]
#             )

#             result = await run_in_threadpool(
#                 engine.generate,
#                 text,
#                 voice_id
#             )

#             return result

#     finally:

#         async with generation_queue_lock:

#             if (
#                 pending_generations.get(cache_key)
#                 is current_task
#             ):

#                 pending_generations.pop(
#                     cache_key,
#                     None
#                 )

#                 generation_waiters.pop(
#                     cache_key,
#                     None
#                 )

#                 running_generations.discard(
#                     cache_key
#                 )

#                 async_generation_keys.discard(
#                     cache_key
#                 )



async def managed_generation(
    cache_key,
    text,
    voice_id
):
    current_task = asyncio.current_task()

    def can_start():
        if running_generations:
            return False

        if pending_generations.get(cache_key) is not current_task:
            return False

        next_key = min(
            pending_generations,
            key=lambda key: generation_priorities.get(
                key,
                PRIORITY_ACTIVE
            ),
            default=None
        )

        return next_key == cache_key

    try:
        async with generation_condition:

            await generation_condition.wait_for(
                can_start
            )

            running_generations.add(cache_key)

            priority = generation_priorities.get(
                cache_key,
                PRIORITY_ACTIVE
            )

        logger.info(
            "Generation processing | Voice: %s | Priority: %s | Key: %s",
            voice_id,
            priority,
            cache_key[:12]
        )

        return await run_in_threadpool(
            engine.generate,
            text,
            voice_id
        )

    finally:
        async with generation_condition:

            if (
                pending_generations.get(cache_key)
                is current_task
            ):
                pending_generations.pop(
                    cache_key, None
                )

                generation_waiters.pop(
                    cache_key, None
                )

                generation_priorities.pop(
                    cache_key, None
                )

                running_generations.discard(
                    cache_key
                )

                async_generation_keys.discard(
                    cache_key
                )

            generation_condition.notify_all()




def observe_generation_result(task):

    if task.cancelled():
        return

    error = task.exception()

    if error is not None:

        logger.error(
            "Managed generation failed: %s",
            error
        )


# async def get_managed_audio(
#     text,
#     voice_id,
#     request
# ):

#     cache_key = engine.get_cache_key(
#         text,
#         voice_id
#     )

#     audio_path = (
#         config.CACHE_DIR / f"{cache_key}.mp3"
#     )

#     # Existing cached audio returns immediately.

#     if (
#         audio_path.is_file()
#         and audio_path.stat().st_size > 0
#     ):

#         return engine.cached_response(
#             voice_id,
#             audio_path
#         )

#     async with generation_queue_lock:

#         task = pending_generations.get(
#             cache_key
#         )

#         if task is None:

#             if (
#                 len(pending_generations)
#                 >= MAX_PENDING_GENERATIONS
#             ):

#                 raise HTTPException(
#                     status_code=503,
#                     detail="TTS generation queue is full",
#                     headers={
#                         "Retry-After": "3"
#                     }
#                 )

#             task = asyncio.create_task(
#                 managed_generation(
#                     cache_key,
#                     text,
#                     voice_id
#                 )
#             )

#             task.add_done_callback(
#                 observe_generation_result
#             )

#             pending_generations[cache_key] = task

#             logger.info(
#                 "Generation queued | Voice: %s | Pending: %s",
#                 voice_id,
#                 len(pending_generations)
#             )

#         else:

#             logger.info(
#                 "Reusing existing generation | Voice: %s | Key: %s",
#                 voice_id,
#                 cache_key[:12]
#             )

#     # Disconnecting a client must not cancel
#     # a generation shared by other clients.

#     while True:

#         if await request.is_disconnected():

#             logger.info(
#                 "Client disconnected | Voice: %s",
#                 voice_id
#             )

#             raise HTTPException(
#                 status_code=499,
#                 detail="Client disconnected"
#             )

#         try:

#             return await asyncio.wait_for(
#                 asyncio.shield(task),
#                 timeout=2.0
#             )

#         except asyncio.TimeoutError:

#             if task.done():
#                 return task.result()

#             continue




async def get_managed_audio(
    text,
    voice_id,
    request
):

    cache_key = engine.get_cache_key(
        text,
        voice_id
    )

    audio_path = (
        config.CACHE_DIR / f"{cache_key}.mp3"
    )

    # Return cached audio immediately.

    if (
        audio_path.is_file()
        and audio_path.stat().st_size > 0
    ):

        return engine.cached_response(
            voice_id,
            audio_path
        )

    async with generation_queue_lock:

        task = pending_generations.get(
            cache_key
        )

        if task is None:

            if (
                len(pending_generations)
                >= MAX_PENDING_GENERATIONS
            ):

                raise HTTPException(
                    status_code=503,
                    detail="TTS generation queue is full",
                    headers={
                        "Retry-After": "3"
                    }
                )

            task = asyncio.create_task(
                managed_generation(
                    cache_key,
                    text,
                    voice_id
                )
            )

            task.add_done_callback(
                observe_generation_result
            )

            pending_generations[cache_key] = task
            generation_priorities[cache_key] = PRIORITY_ACTIVE

            generation_waiters[cache_key] = 0

            logger.info(
                "Generation queued | Voice: %s | Pending: %s",
                voice_id,
                len(pending_generations)
            )

        else:

            logger.info(
                "Reusing existing generation | Voice: %s | Key: %s",
                voice_id,
                cache_key[:12]
            )

        generation_priorities[cache_key] = PRIORITY_ACTIVE

        generation_condition.notify_all()

        generation_waiters[cache_key] = (
            generation_waiters.get(
                cache_key,
                0
            ) + 1
        )

    try:

        while True:

            if await request.is_disconnected():

                logger.info(
                    "Client disconnected | Voice: %s",
                    voice_id
                )

                raise HTTPException(
                    status_code=499,
                    detail="Client disconnected"
                )

            try:

                return await asyncio.wait_for(
                    asyncio.shield(task),
                    timeout=2.0
                )

            except asyncio.TimeoutError:

                if task.done():

                    return task.result()

                continue

    finally:

        async with generation_queue_lock:

            if (
                pending_generations.get(cache_key)
                is task
            ):

                remaining_waiters = max(
                    0,
                    generation_waiters.get(
                        cache_key,
                        1
                    ) - 1
                )

                generation_waiters[cache_key] = (
                    remaining_waiters
                )

                # Cancel only queued generations
                # that no client needs anymore.

                if (
                      remaining_waiters == 0
                      and cache_key not in running_generations
                      and cache_key not in async_generation_keys
                      and not task.done()
                ):

                    pending_generations.pop(
                        cache_key,
                        None
                    )

                    generation_waiters.pop(
                        cache_key,
                        None
                    )

                    generation_priorities.pop(
                        cache_key, None
                    )
                    task.cancel()
                    generation_condition.notify_all()

                    logger.info(
                        "Pending generation cancelled | Voice: %s | Key: %s",
                        voice_id,
                        cache_key[:12]
                    )

                elif (
                    remaining_waiters == 0
                    and cache_key in running_generations
                ):

                    logger.info(
                        "Running generation retained for cache | Voice: %s",
                        voice_id
                    )

# ==========================================
# GENERATE AUDIO ENDPOINT
# ==========================================

# @app.post(
#     "/generate",
#     dependencies=[
#         Depends(verify_api_token)
#     ]
# )


# ==========================================
# GENERATE AUDIO ENDPOINT
# ==========================================

@app.post(
    "/generate",
    dependencies=[
        Depends(verify_api_token)
    ]
)

async def generate(
    request: TTSRequest,
    http_request: Request
):

    text = engine.normalize_text(
        request.text
    )

    voice_id = request.voice

    if not text:

        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty"
        )

    if voice_id not in engine.voices:

        raise HTTPException(
            status_code=400,
            detail="Invalid voice"
        )

    try:

        engine.split_text(text)

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    if engine.model is None:

        raise HTTPException(
            status_code=503,
            detail="TTS engine unavailable"
        )

    try:

        return await get_managed_audio(
            text=text,
            voice_id=voice_id,
            request=http_request
        )

    except HTTPException:

        raise

    except EngineBusyError:

        raise HTTPException(
            status_code=503,
            detail="TTS engine is busy",
            headers={
                "Retry-After": "3"
            }
        )

    except Exception:

        logger.exception(
            "TTS generation failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Audio generation failed"
        )


# def generate(request: TTSRequest):

    text = engine.normalize_text(
        request.text
    )

    voice_id = request.voice

    if not text:

        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty"
        )

    if voice_id not in engine.voices:

        raise HTTPException(
            status_code=400,
            detail="Invalid voice"
        )

    try:

        engine.split_text(text)

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    if engine.model is None:

        raise HTTPException(
            status_code=503,
            detail="TTS engine unavailable"
        )

    try:

        return engine.generate(
            text=text,
            voice_id=voice_id
        )

    except EngineBusyError:

        raise HTTPException(
            status_code=503,
            detail="TTS engine is busy",
            headers={
                "Retry-After": "3"
            }
        )

    except Exception:

        logger.exception(
            "TTS generation failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Audio generation failed"
        )





# ==========================================
# ASYNCHRONOUS AUDIO GENERATION
# ==========================================

@app.post(
    "/generate-async",
    dependencies=[Depends(verify_api_token)],
    status_code=202
)
async def generate_async(request: TTSRequest):

    text = engine.normalize_text(request.text)
    voice_id = request.voice

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty"
        )

    if voice_id not in engine.voices:
        raise HTTPException(
            status_code=400,
            detail="Invalid voice"
        )

    try:
        engine.split_text(text)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    if engine.model is None:
        raise HTTPException(
            status_code=503,
            detail="TTS engine unavailable"
        )

    cache_key = engine.get_cache_key(
        text,
        voice_id
    )

    audio_path = (
        config.CACHE_DIR / f"{cache_key}.mp3"
    )

    async with generation_queue_lock:

        if (
            audio_path.is_file()
            and audio_path.stat().st_size > 0
        ):
            result = engine.cached_response(
                voice_id,
                audio_path
            )

            return {
                **result,
                "status": "completed",
                "job_id": cache_key
            }

        # task = pending_generations.get(cache_key)

        # if task is None:

        #     if (
        #         len(pending_generations)
        #         >= MAX_PENDING_GENERATIONS
        #     ):
        #         raise HTTPException(
        #             status_code=503,
        #             detail="TTS generation queue is full",
        #             headers={"Retry-After": "3"}
        #         )

        #     task = asyncio.create_task(
        #         managed_generation(
        #             cache_key,
        #             text,
        #             voice_id
        #         )
        #     )

        #     task.add_done_callback(
        #         observe_generation_result
        #     )

        #     pending_generations[cache_key] = task
        #     generation_waiters[cache_key] = 0

        # async_generation_keys.add(cache_key)

        # return {
        #     "success": True,
        #     "status": (
        #         "processing"
        #         if cache_key in running_generations
        #         else "queued"
        #     ),
        #     "job_id": cache_key,
        #     "cached": False
        # }


        task = pending_generations.get(cache_key)
        priority = request.priority

        if task is None:

            background_count = sum(
                1
                for key in pending_generations
                if generation_priorities.get(key)
                == PRIORITY_BACKGROUND
            )

            # Admit full-book background work only when idle.
            if (
                priority == PRIORITY_BACKGROUND
                and pending_generations
            ):
                raise HTTPException(
                    status_code=503,
                    detail="Background generation limit reached",
                    headers={"Retry-After": "10"},
                )


            if (
                priority == PRIORITY_BACKGROUND
                and background_count >= MAX_BACKGROUND_GENERATIONS
            ):
                raise HTTPException(
                    status_code=503,
                    detail="Background generation limit reached",
                    headers={"Retry-After": "10"}
                )

            if (
                priority != PRIORITY_ACTIVE
                and len(pending_generations)
                >= MAX_PENDING_GENERATIONS - 2
            ):
                raise HTTPException(
                    status_code=503,
                    detail="Reserved capacity for active requests",
                    headers={"Retry-After": "5"}
                )

            if (
                len(pending_generations)
                >= MAX_PENDING_GENERATIONS
            ):
                raise HTTPException(
                    status_code=503,
                    detail="TTS generation queue is full",
                    headers={"Retry-After": "3"}
                )

            task = asyncio.create_task(
                managed_generation(
                    cache_key,
                    text,
                    voice_id
                )
            )

            task.add_done_callback(
                observe_generation_result
            )

            pending_generations[cache_key] = task
            generation_waiters[cache_key] = 0
            generation_priorities[cache_key] = priority

        else:

            old_priority = generation_priorities.get(
                cache_key,
                PRIORITY_ACTIVE
            )

            new_priority = min(
                old_priority,
                priority
            )

            generation_priorities[cache_key] = new_priority

            if new_priority < old_priority:
                logger.info(
                    "Priority upgraded | Voice: %s | %s -> %s | Key: %s",
                    voice_id,
                    old_priority,
                    new_priority,
                    cache_key[:12]
                )

        async_generation_keys.add(cache_key)

        generation_condition.notify_all()

        return {
            "success": True,
            "status": (
                "processing"
                if cache_key in running_generations
                else "queued"
            ),
            "job_id": cache_key,
            "cached": False,
            "priority": generation_priorities[cache_key]
        }


# ==========================================
# ASYNCHRONOUS JOB STATUS
# ==========================================

@app.get(
    "/jobs/{job_id}",
    dependencies=[Depends(verify_api_token)]
)
async def get_job_status(job_id: str):

    if not re.fullmatch(
        r"[a-f0-9]{64}",
        job_id
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid job ID"
        )

    audio_path = (
        config.CACHE_DIR / f"{job_id}.mp3"
    )

    async with generation_queue_lock:

        if (
            audio_path.is_file()
            and audio_path.stat().st_size > 0
        ):
            return {
                "success": True,
                "status": "completed",
                "job_id": job_id,
                "audio_file": audio_path.name
            }

        if job_id in running_generations:
            return {
                "success": True,
                "status": "processing",
                "job_id": job_id
            }

        if job_id in pending_generations:
            return {
                "success": True,
                "status": "queued",
                "job_id": job_id
            }

        raise HTTPException(
            status_code=404,
            detail="Job unavailable or generation failed"
        )





@app.post(
    "/cache/import",
    dependencies=[Depends(verify_api_token)]
)
def import_audio_cache(request: AudioCacheImportRequest):

    if os.getenv("TTS_CACHE_IMPORT_ENABLED") != "true":
        raise HTTPException(
            status_code=403,
            detail="Cache import disabled"
        )

    if request.cache_version != config.CACHE_VERSION:
        raise HTTPException(
            status_code=409,
            detail="Cache version mismatch"
        )

    if request.voice not in engine.voices:
        raise HTTPException(
            status_code=400,
            detail="Invalid voice"
        )

    if not all(
        re.fullmatch(r"[a-f0-9]{64}", value)
        for value in (request.cache_key, request.sha256)
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid hash"
        )

    text = engine.normalize_text(request.text)

    if (
        not text
        or len(text.encode("utf-8")) > config.MAX_CHUNK_BYTES
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid speech chunk"
        )

    expected_key = engine.get_cache_key(
        text,
        request.voice
    )

    if not hmac.compare_digest(
        expected_key,
        request.cache_key
    ):
        raise HTTPException(
            status_code=409,
            detail="Cache key mismatch"
        )

    try:
        audio = base64.b64decode(
            request.audio_base64,
            validate=True
        )
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid audio encoding"
        )

    if not audio or len(audio) > 2 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Invalid audio size"
        )

    checksum = hashlib.sha256(audio).hexdigest()

    if not hmac.compare_digest(
        checksum,
        request.sha256
    ):
        raise HTTPException(
            status_code=400,
            detail="Checksum mismatch"
        )

    target = config.CACHE_DIR / f"{expected_key}.mp3"

    temp_path = None

    def validate_mp3(file_path):

        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=codec_name",
                "-of", "default=nw=1:nk=1",
                str(file_path)
            ],
            capture_output=True,
            text=True,
            timeout=15
        )

        if (
            probe.returncode != 0
            or probe.stdout.strip() != "mp3"
        ):
            raise HTTPException(
                status_code=400,
                detail="Invalid MP3"
            )

        decoded = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-xerror",
                "-i", str(file_path),
                "-map", "0:a:0",
                "-f", "null", "-"
            ],
            capture_output=True,
            timeout=30
        )

        if decoded.returncode != 0:
            raise HTTPException(
                status_code=400,
                detail="Audio decoding failed"
            )

        duration = float(
            subprocess.check_output(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=nw=1:nk=1",
                    str(file_path)
                ],
                text=True,
                timeout=15
            ).strip()
        )

        if not math.isfinite(duration) or duration <= 0:
            raise HTTPException(
                status_code=400,
                detail="Invalid duration"
            )

        return duration

    try:

        with tempfile.NamedTemporaryFile(
            dir=config.CACHE_DIR,
            suffix=".mp3",
            delete=False
        ) as temp:

            temp_path = temp.name
            temp.write(audio)

        validate_mp3(temp_path)

        # try:
        #     os.link(temp_path, target)
        #     imported = True

        # except FileExistsError:
        #     imported = False

        # duration = validate_mp3(target)

        if not engine.generation_lock.acquire(
            blocking=False
        ):
            raise HTTPException(
                status_code=503,
                detail="TTS engine busy. Retry cache import."
            )

        try:
            try:
                os.link(temp_path, target)
                imported = True

            except FileExistsError:
                imported = False

            duration = validate_mp3(target)

            published_checksum = hashlib.sha256(
                target.read_bytes()
            ).hexdigest()

        finally:
            engine.generation_lock.release()

        return {
            "success": True,
            "imported": imported,
            "cache_key": expected_key,
            "audio_file": target.name,
            "cache_version": config.CACHE_VERSION,
            "audio_seconds": round(duration, 3),
            # "sha256": hashlib.sha256(
            #     target.read_bytes()
            # ).hexdigest()
            "sha256": published_checksum
        }

    except (
        OSError,
        ValueError,
        subprocess.SubprocessError
    ):
        raise HTTPException(
            status_code=500,
            detail="Cache import failed"
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)




# ==========================================
# DOWNLOAD GENERATED AUDIO
# ==========================================

@app.get(
    "/audio/{filename}",
    dependencies=[
        Depends(verify_api_token)
    ]
)
def get_audio(filename: str):

    if not re.fullmatch(
        r"[a-f0-9]{64}\.mp3",
        filename
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid audio filename"
        )

    audio_path = (
        config.CACHE_DIR / filename
    ).resolve()

    if (
        audio_path.parent
        != config.CACHE_DIR.resolve()
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid audio path"
        )

    if (
        not audio_path.is_file()
        or audio_path.stat().st_size == 0
    ):

        raise HTTPException(
            status_code=404,
            detail="Audio file not found"
        )

    return FileResponse(
        path=str(audio_path),
        media_type="audio/mpeg",
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff"
        }
    )


# ==========================================
# ENGINE METRICS
# ==========================================

@app.get(
    "/metrics",
    dependencies=[
        Depends(verify_api_token)
    ]
)

# def metrics():

#     return engine.get_metrics()


# async def metrics():

#     return {
#         **engine.get_metrics(),

#         "pending_generations": len(
#             pending_generations
#         ),

#         "max_pending_generations":
#             MAX_PENDING_GENERATIONS,

#         "queue_enabled": True,

#         "duplicate_request_reuse": True
#     }



async def metrics():

    return {

        **engine.get_metrics(),

        "pending_generations": len(
            pending_generations
        ),

        "running_generations": len(
            running_generations
        ),

        "queued_generations": max(
            0,
            len(pending_generations)
            - len(running_generations)
        ),

        "waiting_clients": sum(
            generation_waiters.values()
        ),

        "max_pending_generations":
            MAX_PENDING_GENERATIONS,

        "queue_enabled": True,

                "priority_queue_enabled": True,

        "max_background_generations":
            MAX_BACKGROUND_GENERATIONS,

        "priority_counts": {
            str(priority): sum(
                1
                for key in pending_generations
                if generation_priorities.get(key)
                == priority
            )
            for priority in range(4)
        },

        "duplicate_request_reuse": True,

        "pending_cancellation_enabled": True
    }



# ==========================================
# READ-ONLY RESOURCE DIAGNOSTICS
# ==========================================

@app.get(
    "/resources",
    dependencies=[Depends(verify_api_token)]
)
def resources():

    def read_system_file(path):
        try:
            return Path(path).read_text(
                encoding="utf-8"
            ).strip()
        except (OSError, UnicodeError):
            return None

    cpu_model = platform.processor() or None

    cpu_info = read_system_file("/proc/cpuinfo")

    if cpu_info:
        for line in cpu_info.splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    process = psutil.Process()

    try:
        affinity = process.cpu_affinity()
        affinity_count = len(affinity)
    except (AttributeError, OSError, psutil.Error):
        affinity_count = None

    ram = psutil.virtual_memory()

     # Container CPU usage and throttling statistics
    cpu_stat_raw = read_system_file(
        "/sys/fs/cgroup/cpu.stat"
    )

    cpu_stats = {}

    if cpu_stat_raw:
        for line in cpu_stat_raw.splitlines():
            parts = line.split()

            if len(parts) == 2:
                try:
                    cpu_stats[parts[0]] = int(parts[1])
                except ValueError:
                    continue

    # Actual container memory consumption
    memory_current_raw = read_system_file(
        "/sys/fs/cgroup/memory.current"
    )

    memory_current_bytes = None

    if memory_current_raw:
        try:
            memory_current_bytes = int(
                memory_current_raw
            )
        except ValueError:
            pass


    cache_path = config.CACHE_DIR.resolve()

    cache_files = [
        file
        for file in cache_path.glob("*.mp3")
        if file.is_file()
    ]

    cache_size_bytes = sum(
        file.stat().st_size
        for file in cache_files
    )

    cache_disk = shutil.disk_usage(cache_path)

    return {
        "success": True,
        "device": engine.device,
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "physical_cpu_count": psutil.cpu_count(
            logical=False
        ),
        "cpu_affinity_count": affinity_count,

        "configured_cpu_threads": config.CPU_THREADS,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads":
            torch.get_num_interop_threads(),

        "omp_threads": os.getenv("OMP_NUM_THREADS"),
        "mkl_threads": os.getenv("MKL_NUM_THREADS"),

        "cpu_quota_v2": read_system_file(
            "/sys/fs/cgroup/cpu.max"
        ),

        "cpu_usage_usec":
            cpu_stats.get("usage_usec"),

        "cpu_user_usec":
            cpu_stats.get("user_usec"),

        "cpu_system_usec":
            cpu_stats.get("system_usec"),

        "cpu_nr_periods":
            cpu_stats.get("nr_periods"),

        "cpu_nr_throttled":
            cpu_stats.get("nr_throttled"),

        "cpu_throttled_usec":
            cpu_stats.get("throttled_usec"),

        "container_memory_used_gb": (
            round(memory_current_bytes / 1024**3, 3)
            if memory_current_bytes is not None
            else None
        ),

        "cpu_quota_v1": read_system_file(
            "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"
        ),

        "cpu_period_v1": read_system_file(
            "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
        ),

        "memory_limit_v2": read_system_file(
            "/sys/fs/cgroup/memory.max"
        ),

        "memory_limit_v1": read_system_file(
            "/sys/fs/cgroup/memory/memory.limit_in_bytes"
        ),

        "system_ram_gb": round(
            ram.total / 1024**3, 2
        ),

        "available_ram_gb": round(
            ram.available / 1024**3, 2
        ),

        "process_ram_gb": round(
            process.memory_info().rss / 1024**3, 2
        ),

        "torch_version": str(torch.__version__),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),

        "mkldnn_available": torch.backends.mkldnn.is_available(),

        "cpu_avx512_bf16": bool(
            re.search(r"\bavx512_bf16\b", cpu_info or "")
        ),

        "cpu_avx512f": bool(
            re.search(r"\bavx512f\b", cpu_info or "")
        ),

        "inference_optimizer_enabled": bool(
            getattr(
                getattr(engine.model, "ema_model", None),
                "_sks_optimizer_installed",
                False
            )
        ),

        "cpu_bf16_configured": config.CPU_BF16_ENABLED,

        "cpu_bf16_enabled": bool(
            getattr(
                getattr(
                    engine.model,
                    "ema_model",
                    None
                ),
                "_sks_bf16_installed",
                False
            )
        ),

        "cache_version": config.CACHE_VERSION,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),

        "generation_busy":
            engine.generation_lock.locked(),

        "audio_cache": {
            "path": str(cache_path),
            "total_files": len(cache_files),
            "size_mb": round(
                cache_size_bytes / 1024**2, 2
            ),
            "disk_free_gb": round(
                cache_disk.free / 1024**3, 2
            ),
        },
    }




# ==========================================
# START LOCAL SERVER
# ==========================================

if __name__ == "__main__":

    uvicorn.run(
        app,
        host=config.API_HOST,
        port=config.API_PORT,
        workers=1,
        reload=False,
        log_level="info"
    )
