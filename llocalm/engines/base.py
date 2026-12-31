"""An engine is an OpenAI-compatible server (vllm serve / mlx_lm server / llama-server) run as a child process."""

import asyncio
import logging
import os
import re
import secrets
import signal
import time
from collections import deque
from pathlib import Path

import httpx

from ..catalog import Adapter, Model
from ..config import Settings
from ..hardware import Hardware

log = logging.getLogger("llocalm.engine")

STARTUP_TIMEOUT = 30 * 60  # first vLLM start can compile kernels for a long time
MAX_ATTEMPTS = 4
# "ValueError: ..." as the text of a line, after any "(EngineCore pid=1) ERROR ... [core.py:1]" prefix.
EXCEPTION = re.compile(r"(?:^|[\])]\s+)[\w.]*(?:Error|Exception)(?:: .*)?$")
WRAPPER = "Engine core initialization failed"  # vLLM's last error: only says that the cause is further up


class EngineError(RuntimeError):
    pass


class Engine:
    name = "base"
    key_env = "LLOCALM_ENGINE_KEY"  # env var the server reads its API key from

    def __init__(self, settings: Settings, hardware: Hardware):
        self.settings = settings
        self.hardware = hardware
        self.base_url = f"http://127.0.0.1:{settings.engine_port}"
        # Only LLocaLM knows the key, so web pages and other programs cannot use the engine port directly.
        self._key = secrets.token_urlsafe(32)
        self.headers = {"Authorization": f"Bearer {self._key}"}
        self.state = "idle"  # idle | loading | ready | error
        self.model: Model | None = None
        self.adapters: list[Adapter] = []
        self.context: int | None = None
        self.error: str | None = None
        self.notes: list[str] = []  # automatic fixes applied while loading, shown in the UI
        self.logs: deque[str] = deque(maxlen=300)
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()

    # --- implemented by subclasses -------------------------------------------------
    def options(self, model: Model) -> dict:
        """Start options for this model; `fix` may change them between attempts."""
        return {}

    def command(self, model: Model, adapters: list[Adapter], opts: dict) -> list[str]:
        raise NotImplementedError

    def fix(self, logs: str, opts: dict) -> str | None:
        """Look at a failed start, adjust opts and return what was changed, or None to give up."""
        return None

    def active_adapters(self, adapters: list[Adapter], opts: dict) -> list[Adapter]:
        """The adapters this engine really loads."""
        return []

    def request_fields(self, adapter: str | None, priority: int) -> dict:
        """Engine-specific fields merged into every chat request."""
        return {}

    # --- lifecycle -----------------------------------------------------------------
    def status(self) -> dict:
        return {
            "engine": self.name,
            "state": self.state,
            "model": self.model.id if self.model else None,
            "thinking": bool(self.model and self.model.thinking),
            "thinking_toggle": bool(self.model and self.model.thinking_toggle),
            "adapters": [a.id for a in self.adapters],
            "context": self.context,
            "error": self.error,
            "notes": self.notes,
        }

    async def load(self, model: Model, adapters: list[Adapter]) -> None:
        async with self._lock:
            await self._stop()
            self.model, self.adapters, self.state = model, [], "loading"
            self.error, self.context, self.notes = None, None, []
            opts = self.options(model)
            try:
                for attempt in range(1, MAX_ATTEMPTS + 1):
                    if await self._start(self.command(model, adapters, opts)):
                        self.context = await self._context() or model.context
                        self.adapters = self.active_adapters(adapters, opts)
                        self.state = "ready"
                        log.info("%s ready with %s", self.name, model.id)
                        return
                    tail = "\n".join(self.logs)
                    change = self.fix(tail, opts) if attempt < MAX_ATTEMPTS else None
                    if not change:
                        raise EngineError(self._last_error(tail))
                    log.warning("start failed, retrying: %s", change)
                    self.notes.append(change)
            except asyncio.CancelledError:
                await self._stop()
                self.state = "idle"
                raise
            except Exception as e:
                await self._stop()
                self.state, self.error = "error", str(e)
                log.error("could not load %s: %s", model.id, e)

    async def unload(self) -> None:
        async with self._lock:
            await self._stop()
            self.model, self.adapters, self.context, self.state = None, [], None, "idle"

    async def _start(self, cmd: list[str]) -> bool:
        self.logs.clear()
        log.info("starting: %s", " ".join(cmd))
        log_file = (self.settings.home / "engine.log").open("a")
        log_file.write(f"\n=== {time.ctime()} {' '.join(cmd)}\n")
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,  # own process group, so workers die with it
            env={**os.environ, "PYTHONUNBUFFERED": "1", self.key_env: self._key},
        )
        asyncio.create_task(self._pump(self._proc, log_file))

        deadline = time.monotonic() + STARTUP_TIMEOUT
        async with httpx.AsyncClient(timeout=2) as client:
            while time.monotonic() < deadline:
                if self._proc.returncode is not None:
                    await asyncio.sleep(0.5)  # let the pump read the last lines
                    return False
                try:
                    if (await client.get(f"{self.base_url}/health")).status_code == 200:
                        return True
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(1)
        await self._stop()
        self.logs.append("Timeout: the model server did not start in time.")
        return False

    async def _pump(self, proc: asyncio.subprocess.Process, log_file) -> None:
        assert proc.stdout
        async for raw in proc.stdout:
            line = raw.decode(errors="replace").rstrip()
            self.logs.append(line)
            log_file.write(line + "\n")
        log_file.close()
        if proc is self._proc and self.state == "ready":  # crashed while serving
            self.state, self.error = "error", self._last_error("\n".join(self.logs))

    async def _stop(self) -> None:
        proc, self._proc = self._proc, None
        if not proc or proc.returncode is not None:
            return
        for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 5)):
            try:
                os.killpg(proc.pid, sig)
                await asyncio.wait_for(proc.wait(), wait)
                return
            except (TimeoutError, ProcessLookupError):
                continue

    async def _context(self) -> int | None:
        try:
            async with httpx.AsyncClient(timeout=5, headers=self.headers) as client:
                data = (await client.get(f"{self.base_url}/v1/models")).json()["data"]
            return next((m["max_model_len"] for m in data if m.get("max_model_len")), None)
        except (httpx.HTTPError, KeyError, ValueError):
            return None

    @staticmethod
    def _last_error(logs: str) -> str:
        lines = [l for l in logs.splitlines() if l.strip()]
        errors = [l for l in lines if "Error" in l or "error" in l]
        causes = [l for l in lines if EXCEPTION.search(l) and WRAPPER not in l]
        return (causes or errors or lines or ["The model server exited without any message."])[-1][-500:]


def find_executable(name: str, hint: str = "run `uv sync`") -> str:
    """Prefer the tool installed in our own virtualenv."""
    import shutil
    import sys

    local = Path(sys.executable).parent / name
    found = str(local) if local.exists() else shutil.which(name)
    if not found:
        raise EngineError(f"'{name}' is not installed: {hint}.")
    return found
