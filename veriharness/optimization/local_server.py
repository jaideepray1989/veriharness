from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


@contextmanager
def serve_gguf(path: Path) -> Iterator[dict[str, str]]:
    """Run a bounded, loopback-only llama.cpp server for a single campaign."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    name = f"{path.stem}-{digest.hexdigest()}"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    process = subprocess.Popen(
        [
            "llama-server",
            "--model",
            str(path.resolve()),
            "--alias",
            name,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--offline",
            "--no-webui",
            "--gpu-layers",
            "0",
            "--threads",
            "2",
            "--threads-batch",
            "2",
            "--parallel",
            "2",
            "--ctx-size",
            "32768",
            "--no-context-shift",
            "--verbosity",
            "1",
        ]
    )
    try:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"llama-server exited with status {process.returncode}")
            try:
                with urllib.request.urlopen(f"{url}/models", timeout=2) as response:
                    if any(model["id"] == name for model in json.load(response)["data"]):
                        break
            except urllib.error.HTTPError as exc:
                if exc.code != 503:
                    raise
            except (urllib.error.URLError, TimeoutError):
                if process.poll() is not None:
                    raise
            time.sleep(0.15)
        else:
            raise TimeoutError("llama-server did not load the requested model within 120s")
        yield {"client": "local", "model_name": name, "endpoint": f"{url}/chat/completions"}
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
