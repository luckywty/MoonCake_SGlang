"""Dedicated blocking-stream executor: health/control retain the default executor."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial


class StreamExecutor:
    def __init__(self, max_inflight_requests=128, workers=None):
        workers = max(64, max_inflight_requests * 2) if workers is None else workers
        if type(workers) is not int or workers < 1:
            raise ValueError("stream worker count must be positive")
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pd-stream")

    async def run(self, fn, *args, **kwargs):
        return await asyncio.get_running_loop().run_in_executor(
            self.executor, partial(fn, *args, **kwargs)
        )

    async def close(self):
        await asyncio.to_thread(self.executor.shutdown, wait=True, cancel_futures=False)
