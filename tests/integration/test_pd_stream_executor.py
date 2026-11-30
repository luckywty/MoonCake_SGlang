"""Blocking stream pulls leave default-executor health/control jobs runnable."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

from minisgl.disagg.async_bridge import StreamExecutor


def test_32_blocked_streams_do_not_starve_health_on_one_default_worker():
    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        streams = StreamExecutor(max_inflight_requests=32)
        gate, ready, lock = threading.Event(), threading.Event(), threading.Lock()
        count = 0

        def pull():
            nonlocal count
            with lock:
                count += 1
                if count == 32:
                    ready.set()
            gate.wait(5)
            return threading.current_thread().name

        tasks = [asyncio.create_task(streams.run(pull)) for _ in range(32)]
        try:
            assert await asyncio.wait_for(asyncio.to_thread(ready.wait, 3), 4)
            assert await asyncio.wait_for(asyncio.to_thread(lambda: "healthy"), 1) == "healthy"
        finally:
            gate.set()
            names = await asyncio.gather(*tasks)
            await streams.close()
        assert all(name.startswith("pd-stream") for name in names)

    asyncio.run(run())
