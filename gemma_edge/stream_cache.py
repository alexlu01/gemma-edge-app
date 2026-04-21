import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

TTL_SECONDS = 300  # 5 minutes
CLEANUP_INTERVAL = 60


@dataclass
class CachedStream:
    stream_id: str
    chunks: list[str] = field(default_factory=list)
    done: bool = False
    created_at: float = field(default_factory=time.monotonic)
    last_activity: float = field(default_factory=time.monotonic)
    waiters: list[asyncio.Event] = field(default_factory=list)

    def notify_waiters(self):
        for event in self.waiters:
            event.set()


class StreamCache:
    def __init__(self):
        self._streams: dict[str, CachedStream] = {}
        self._cleanup_task: asyncio.Task | None = None

    def create_stream(self) -> str:
        stream_id = uuid.uuid4().hex[:16]
        self._streams[stream_id] = CachedStream(stream_id=stream_id)
        self._ensure_cleanup()
        return stream_id

    def get_stream(self, stream_id: str) -> CachedStream | None:
        return self._streams.get(stream_id)

    def append_chunk(self, stream_id: str, chunk: str):
        stream = self._streams.get(stream_id)
        if stream is None:
            return
        stream.chunks.append(chunk)
        stream.last_activity = time.monotonic()
        stream.notify_waiters()

    def mark_done(self, stream_id: str):
        stream = self._streams.get(stream_id)
        if stream is None:
            return
        stream.done = True
        stream.last_activity = time.monotonic()
        stream.notify_waiters()

    def register_waiter(self, stream_id: str) -> asyncio.Event | None:
        stream = self._streams.get(stream_id)
        if stream is None:
            return None
        event = asyncio.Event()
        stream.waiters.append(event)
        return event

    def unregister_waiter(self, stream_id: str, event: asyncio.Event):
        stream = self._streams.get(stream_id)
        if stream is not None:
            try:
                stream.waiters.remove(event)
            except ValueError:
                pass

    def _ensure_cleanup(self):
        if self._cleanup_task is not None and not self._cleanup_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
            self._cleanup_task = loop.create_task(self._cleanup_loop())
        except RuntimeError:
            pass

    async def _cleanup_loop(self):
        while True:
            await asyncio.sleep(CLEANUP_INTERVAL)
            now = time.monotonic()
            expired = [
                sid
                for sid, s in self._streams.items()
                if now - s.last_activity > TTL_SECONDS
            ]
            for sid in expired:
                del self._streams[sid]
            if expired:
                logger.info("Stream cache cleanup: removed %d expired streams", len(expired))


stream_cache = StreamCache()
