"""Small shared utilities; importing this module never imports torch or initializes CUDA."""

from __future__ import annotations

import asyncio
import hashlib
import json
import ssl
import struct
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
OFFICIAL_SHA = "9a91cfafe754aa85daee49998176275667eb58f2"
PROTOCOL = "bench-token-v1"
GIB = 1024**3


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def token_digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def csv_values(value, kind=str):
    return [kind(v.strip()) for v in value.split(",") if v.strip()]


def model_geometry(model_path):
    """Same MHA geometry as ModelConfig.from_hf; no weight reads or downloads."""
    path = Path(model_path).resolve()
    config = json.loads((path / "config.json").read_text())
    config = config.get("text_config") or config
    if config.get("quantization_config"):
        raise ValueError("This benchmark requires unquantized BF16 MHA/GQA weights")
    heads = int(config.get("num_key_value_heads", config["num_attention_heads"]))
    dim = int(config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"])
    layers = int(config["num_hidden_layers"])
    weights = sorted(path.glob("*.safetensors"))
    if not weights:
        raise ValueError(f"No safetensors weights in the existing model mount: {path}")
    return {
        "model_path": str(path),
        "layers": layers,
        "kv_heads": heads,
        "head_dim": dim,
        "bytes_per_token": 2 * layers * heads * dim * 2,
        "vocab_size": int(config["vocab_size"]),
        "config_sha256": hashlib.sha256((path / "config.json").read_bytes()).hexdigest(),
        "weight_bytes": sum(p.stat().st_size for p in weights),
        "weights": [{"name": p.name, "bytes": p.stat().st_size} for p in weights],
    }


@dataclass
class HttpResponse:
    """HTTP/1.1 response reader for local benchmark services (identity encoding only)."""

    reader: object
    writer: object
    status: int
    headers: dict
    timeout: float

    async def _read(self, method, *args):
        return await asyncio.wait_for(method(*args), self.timeout)

    async def chunks(self):
        if self.headers.get("content-encoding", "identity") != "identity":
            raise ValueError("Unexpected compressed HTTP response")
        transfer = self.headers.get("transfer-encoding", "").lower()
        if transfer and transfer != "chunked":
            raise ValueError(f"Unsupported HTTP transfer encoding: {transfer}")
        if transfer == "chunked":
            while True:
                line = await self._read(self.reader.readline)
                if not line.endswith(b"\r\n"):
                    raise EOFError("Truncated HTTP chunk header")
                size = int(line.split(b";", 1)[0].strip(), 16)
                if size < 0 or size > 16 * 1024**2:
                    raise ValueError("HTTP chunk exceeds benchmark limit")
                if not size:
                    while True:
                        trailer = await self._read(self.reader.readline)
                        if trailer == b"\r\n":
                            return
                        if not trailer:
                            raise EOFError("Truncated HTTP trailers")
                yield await self._read(self.reader.readexactly, size)
                if await self._read(self.reader.readexactly, 2) != b"\r\n":
                    raise ValueError("Invalid HTTP chunk terminator")
        elif "content-length" in self.headers:
            remaining = int(self.headers["content-length"])
            if remaining < 0:
                raise ValueError("Invalid HTTP Content-Length")
            while remaining:
                chunk = await self._read(self.reader.read, min(65536, remaining))
                if not chunk:
                    raise EOFError("Truncated HTTP body")
                remaining -= len(chunk)
                yield chunk
        else:
            while chunk := await self._read(self.reader.read, 65536):
                yield chunk

    async def body(self, limit=16 * 1024**2):
        data = bytearray()
        async for chunk in self.chunks():
            data.extend(chunk)
            if len(data) > limit:
                raise ValueError("HTTP body exceeds benchmark limit")
        return bytes(data)

    async def close(self):
        self.writer.close()
        with suppress(OSError, asyncio.TimeoutError):
            await asyncio.wait_for(self.writer.wait_closed(), 2)


@asynccontextmanager
async def http_request(url, *, method="GET", body=b"", timeout=300, headers=None):
    """No extra HTTP client package, retries, connection pool or hidden concurrency cap."""
    target = urlsplit(url)
    if target.scheme not in ("http", "https") or not target.hostname or target.username:
        raise ValueError("Expected an http(s) URL without embedded credentials")
    port = target.port or (443 if target.scheme == "https" else 80)
    tls = ssl.create_default_context() if target.scheme == "https" else None
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(target.hostname, port, ssl=tls, limit=65536), timeout
    )
    response = None
    try:
        path = target.path or "/"
        if target.query:
            path += "?" + target.query
        fields = {
            "Host": target.netloc,
            "Connection": "close",
            "Accept-Encoding": "identity",
            "Content-Length": str(len(body)),
            **(headers or {}),
        }
        if any("\r" in str(v) or "\n" in str(v) for v in [path, *fields, *fields.values()]):
            raise ValueError("Invalid HTTP request header")
        wire = f"{method} {path} HTTP/1.1\r\n"
        wire += "".join(f"{k}: {v}\r\n" for k, v in fields.items()) + "\r\n"
        writer.write(wire.encode("ascii") + body)
        await asyncio.wait_for(writer.drain(), timeout)
        raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout)
        lines = raw.decode("iso-8859-1").split("\r\n")
        version, status, *_ = lines[0].split(" ")
        if version not in ("HTTP/1.0", "HTTP/1.1"):
            raise ValueError("Invalid upstream HTTP version")
        response = HttpResponse(
            reader,
            writer,
            int(status),
            {k.lower(): v.strip() for k, v in (s.split(":", 1) for s in lines[1:] if s)},
            timeout,
        )
        yield response
    finally:
        if response:
            await response.close()
        else:
            writer.close()
            with suppress(OSError, asyncio.TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), 2)


async def get_json(url, *, timeout=5):
    async with http_request(url, timeout=timeout) as response:
        body = await response.body()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {body[:2000].decode(errors='replace')}")
        return json.loads(body)


async def sse_data(chunks):
    """Parse SSE events across arbitrary HTTP/TCP chunk boundaries."""
    buffer = b""
    async for chunk in chunks:
        buffer = (buffer + chunk).replace(b"\r\n", b"\n")
        if len(buffer) > 2 * 1024**2:
            raise ValueError("SSE event exceeds benchmark limit")
        while b"\n\n" in buffer:
            event, buffer = buffer.split(b"\n\n", 1)
            data = [
                line[5:].lstrip(b" ") for line in event.split(b"\n") if line.startswith(b"data:")
            ]
            if data:
                yield b"\n".join(data).decode("utf-8")
    if buffer.strip():
        raise EOFError("Truncated SSE event")
