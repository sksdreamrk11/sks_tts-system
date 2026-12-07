import time
import functools
import faulthandler
import inspect


def log(message):
    print(f"[TTS DIAGNOSTICS] {message}", flush=True)


def timed_function(name, original):

    @functools.wraps(original)
    def wrapped(*args, **kwargs):

        start = time.perf_counter()

        log(f"{name} START")

        try:
            result = original(*args, **kwargs)

            log(
                f"{name} COMPLETE | "
                f"{time.perf_counter() - start:.2f}s"
            )

            return result

        except Exception as exc:

            log(f"{name} FAILED | {exc!r}")
            raise

    return wrapped


def install_diagnostics(model, original_infer):

    forward_globals = model.forward.__globals__
    infer_globals = original_infer.__globals__

    log("Installing diagnostic wrappers")

    log(
        f"Model source: "
        f"{inspect.getfile(type(model))}"
    )

    log(
        f"Inference source: "
        f"{inspect.getfile(original_infer)}"
    )

    # Reference preprocessing
    original_preprocess = forward_globals[
        "preprocess_ref_audio_text"
    ]

    forward_globals["preprocess_ref_audio_text"] = (
        timed_function(
            "REFERENCE PREPROCESS",
            original_preprocess
        )
    )

    # Internal text chunking
    original_chunk_text = infer_globals["chunk_text"]

    @functools.wraps(original_chunk_text)
    def diagnostic_chunk_text(text, max_chars=135):

        chunks = original_chunk_text(
            text,
            max_chars=max_chars
        )

        log(f"Input bytes: {len(text.encode('utf-8'))}")
        log(f"Internal byte target: {max_chars}")
        log(f"Internal batches: {len(chunks)}")

        for index, chunk in enumerate(chunks, 1):

            size = len(chunk.encode("utf-8"))

            log(f"Batch {index}: {size} bytes")

            if size > max_chars:
                log(
                    f"WARNING: Batch {index} "
                    "exceeds internal target"
                )

        return chunks

    infer_globals["chunk_text"] = diagnostic_chunk_text

    # Internal inference
    original_batch = infer_globals[
        "infer_batch_process"
    ]

    infer_globals["infer_batch_process"] = (
        timed_function(
            "INTERNAL INFERENCE AND VOCODER",
            original_batch
        )
    )

    # Measure actual model sampling time
    original_sample = model.ema_model.sample

    model.ema_model.sample = timed_function(
        "MODEL SAMPLING",
        original_sample
    )

    # Measure actual vocoder decoding time

    original_decode = model.vocoder.decode

    model.vocoder.decode = timed_function(
        "VOCODER DECODE",
        original_decode
    )

    log("Diagnostics installed successfully")


def start_watchdog():

    # faulthandler.enable()

    # faulthandler.dump_traceback_later(
    #     120,
    #     repeat=True
    # )

    pass


def stop_watchdog():

    # faulthandler.cancel_dump_traceback_later()
    pass