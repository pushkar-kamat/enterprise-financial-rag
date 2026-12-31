import asyncio
import functools
import runpy
import threading
import time

from google.genai import models

MIN_INTERVAL = 6.0

lock = threading.Lock()
last_request = None
request_count = 0


def wait_for_slot():
    global last_request, request_count

    with lock:
        now = time.monotonic()

        if last_request is not None:
            wait = MIN_INTERVAL - (now - last_request)

            if wait > 0:
                print(
                    f"  [Rate limiter] Waiting {wait:.1f}s",
                    flush=True,
                )
                time.sleep(wait)

        last_request = time.monotonic()
        request_count += 1

        print(
            f"  [Gemini request #{request_count}]",
            flush=True,
        )


original_sync = models.Models.generate_content
original_async = models.AsyncModels.generate_content


@functools.wraps(original_sync)
def rate_limited_sync(self, *args, **kwargs):
    wait_for_slot()
    return original_sync(self, *args, **kwargs)


@functools.wraps(original_async)
async def rate_limited_async(self, *args, **kwargs):
    await asyncio.to_thread(wait_for_slot)
    return await original_async(self, *args, **kwargs)


models.Models.generate_content = rate_limited_sync
models.AsyncModels.generate_content = rate_limited_async


if __name__ == "__main__":
    print("GEMINI RATE LIMITER ENABLED")
    print("Minimum request interval: 6 seconds")
    print("Target request rate: 10 RPM")
    print("Existing checkpoints will be preserved.")

    runpy.run_module(
        "evals.evaluate_remaining_rag_metrics_v1",
        run_name="__main__",
    )
