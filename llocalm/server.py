"""HTTP API for the web UI, plus /v1 passthrough so other tools can use the loaded model."""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.background import BackgroundTask

from . import catalog, hub
from .config import load_settings
from .engines import Engine, EngineError, create_engines
from .engines.llamacpp import INSTALL_HINT
from .hardware import detect
from .llm import LLM, PRIORITY_BACKGROUND, sampling_for
from .security import LocalOnly
from .store import Store
from .tts import VOICES, Speech, speakable

log = logging.getLogger("llocalm")
WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"
HISTORY_SHARE = 0.7  # share of the context window the chat history may use
CHARS_PER_TOKEN = 3.5

settings = load_settings()
hardware = detect(settings.engine)
engines = create_engines(settings, hardware)
ENGINE_NAMES = [e.name for e in engines]
engine = engines[0] if engines else None  # the active one: it holds the loaded model
llm = LLM(engine) if engine else None
store = Store(settings.home / "llocalm.db")
speech = Speech()
models: dict[str, catalog.Model] = {}
adapters: dict[str, catalog.Adapter] = {}
downloads: dict[str, dict] = {}
_tasks: set[asyncio.Task] = set()


def background(coro) -> None:
    task = asyncio.create_task(coro)
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


def rescan() -> None:
    global models, adapters
    models, adapters = catalog.scan(settings.model_dirs)


def engine_for(model: catalog.Model) -> Engine | None:
    return next((e for e in engines if e.name in model.engines), None)


async def activate(eng: Engine) -> Engine:
    """Make `eng` the active engine, unloading the model of the previous one (one model at a time)."""
    global engine
    if eng is not engine:
        if engine:
            await engine.unload()
        engine = eng
        assert llm
        llm.engine = eng
    return eng


@asynccontextmanager
async def lifespan(_: FastAPI):
    rescan()
    if (model := models.get(settings.default_model or "")) and (eng := engine_for(model)):
        background((await activate(eng)).load(model, []))
    yield
    for eng in engines:
        await eng.unload()


app = FastAPI(title="LLocaLM", lifespan=lifespan)
app.add_middleware(LocalOnly, hosts=[settings.host, *settings.allowed_hosts])


def require_engine():
    if not engine or not llm:
        raise HTTPException(503, f"No engine available on {hardware.description}.")
    return engine


# --- status & models -----------------------------------------------------------------------
@app.get("/api/status")
def status():
    return {
        "hardware": {"description": hardware.description, "memory_gb": hardware.memory_gb,
                     "engine": hardware.engine, "engines": ENGINE_NAMES},
        "engine": engine.status() if engine else None,
    }


@app.get("/api/engine/logs")
def engine_logs():
    return {"lines": list(engine.logs) if engine else []}


@app.get("/api/models")
def list_models():
    rescan()
    loaded = engine.model if engine else None
    return {
        "models": sorted((m.public(hardware.memory_gb, ENGINE_NAMES) for m in models.values()),
                         key=lambda m: (not m["loadable"], m["id"].lower())),
        "adapters": [{**vars(a), "fits_loaded": a.fits(loaded) if loaded else None} for a in adapters.values()],
    }


class LoadRequest(BaseModel):
    model: str
    adapters: list[str] = []


@app.post("/api/models/load")
async def load_model(req: LoadRequest):
    require_engine()
    if req.model not in models:
        raise HTTPException(404, f"Model not found: {req.model}")
    model = models[req.model]
    if not (eng := engine_for(model)):
        if "llamacpp" in model.engines and settings.engine == "auto":
            raise HTTPException(400, f"{model.id} needs `llama-server`: {INSTALL_HINT}.")
        raise HTTPException(400, f"{model.id} ({model.quant}) requires {'/'.join(model.engines)}, "
                                 f"not available here ({', '.join(ENGINE_NAMES) or 'no engine'}).")
    chosen = [adapters[a] for a in req.adapters if a in adapters]
    if bad := [a.id for a in chosen if not a.fits(model)]:
        raise HTTPException(400, f"Adapter for a different base model: {', '.join(bad)}")
    await activate(eng)
    background(eng.load(model, chosen))
    await asyncio.sleep(0)
    return eng.status()


@app.post("/api/models/unload")
async def unload_model():
    eng = require_engine()
    await eng.unload()
    return eng.status()


def lookup_repo(repo: str) -> list[hub.Variant]:
    from huggingface_hub.errors import HfHubHTTPError, HFValidationError

    try:
        return hub.lookup(repo)
    except HFValidationError as e:
        raise HTTPException(400, "Write the repo as owner/name.") from e
    except HfHubHTTPError as e:
        code = e.response.status_code if e.response is not None else 502
        if code in (401, 403, 404):
            raise HTTPException(404, "Repo not found, or private/gated: check the name and your Hugging Face "
                                     "login (`hf auth login`).") from e
        raise HTTPException(502, f"Hugging Face error: {e}") from e
    except Exception as e:  # offline, timeout, …
        raise HTTPException(502, f"Hugging Face is not reachable: {e}") from e


@app.get("/api/models/repo")
def repo_variants(repo: str):
    """What can be downloaded from a Hugging Face repo, with sizes."""
    return {"repo": repo, "free_gb": hub.free_gb(),
            "variants": [v.public(hardware.memory_gb) for v in lookup_repo(repo)]}


class DownloadRequest(BaseModel):
    repo: str
    variant: str | None = None  # an id from /api/models/repo; None: the whole repo


@app.post("/api/models/download")
async def download_model(req: DownloadRequest):
    variant, name = None, req.repo
    if req.variant is not None:
        found = await asyncio.to_thread(lookup_repo, req.repo)
        if not (variant := next((v for v in found if v.id == req.variant), None)):
            raise HTTPException(400, f"{req.repo} has no variant {req.variant}")
        name = f"{req.repo} ({variant.label})"

    async def run():
        try:
            await asyncio.to_thread(hub.download, req.repo, variant)
            downloads[name] = {"state": "done"}
        except Exception as e:
            downloads[name] = {"state": "error", "error": str(e)}

    if downloads.get(name, {}).get("state") != "downloading":
        downloads[name] = {"state": "downloading"}
        background(run())
    return {"name": name, "state": "downloading"}


@app.get("/api/downloads")
def list_downloads():
    return downloads


# --- personalities -------------------------------------------------------------------------
class PersonalityIn(BaseModel):
    name: str
    prompt: str
    roleplay: bool = False


@app.get("/api/personalities")
def personalities():
    return store.personalities()


@app.post("/api/personalities")
def create_personality(p: PersonalityIn):
    return store.save_personality(p.model_dump())


@app.put("/api/personalities/{pid}")
def update_personality(pid: str, p: PersonalityIn):
    if not store.personality(pid):
        raise HTTPException(404, "Personality not found")
    return store.save_personality(p.model_dump(), pid)


@app.delete("/api/personalities/{pid}")
def delete_personality(pid: str):
    store.delete_personality(pid)
    return {"ok": True}


# --- chats ---------------------------------------------------------------------------------
class ChatIn(BaseModel):
    personality_id: str | None = None
    settings: dict = {}


class ChatPatch(BaseModel):
    title: str | None = None
    personality_id: str | None = None
    settings: dict | None = None


@app.get("/api/chats")
def chats():
    return store.chats()


@app.post("/api/chats")
def create_chat(c: ChatIn):
    return store.create_chat(c.personality_id, c.settings)


def get_chat(chat_id: str) -> dict:
    if not (chat := store.chat(chat_id)):
        raise HTTPException(404, "Chat not found")
    return chat


@app.get("/api/chats/{chat_id}")
def read_chat(chat_id: str):
    return get_chat(chat_id)


@app.patch("/api/chats/{chat_id}")
def patch_chat(chat_id: str, patch: ChatPatch):
    get_chat(chat_id)
    store.update_chat(chat_id, **patch.model_dump(exclude_unset=True))
    return get_chat(chat_id)


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str):
    store.delete_chat(chat_id)
    return {"ok": True}


@app.delete("/api/chats/{chat_id}/messages/{message_id}")
def truncate_chat(chat_id: str, message_id: int):
    """Delete a message and all later ones: used to edit or regenerate."""
    store.truncate(chat_id, message_id)
    return get_chat(chat_id)


def system_prompt(personality: dict | None) -> str | None:
    if not personality:
        return None
    if personality["roleplay"]:
        return (f"You are {personality['name']}. Stay in character for the whole conversation: speak, think "
                f"and react as {personality['name']} would, with a natural voice and without mentioning that "
                f"you are an AI or describing these instructions.\n\nCharacter:\n{personality['prompt']}")
    return personality["prompt"]


def build_messages(chat: dict, context: int | None) -> list[dict]:
    """System prompt + as much recent history as fits in the history share of the context."""
    system = system_prompt(store.personality(chat["personality_id"]))
    budget = int((context or 8192) * HISTORY_SHARE * CHARS_PER_TOKEN) - len(system or "")
    history: list[dict] = []
    for m in reversed(chat["messages"]):
        budget -= len(m["content"])
        if budget < 0 and history:
            break
        history.insert(0, {"role": m["role"], "content": m["content"]})
    return ([{"role": "system", "content": system}] if system else []) + history


class ReplyIn(BaseModel):
    content: str | None = None  # None: answer the last user message again (regenerate)
    thinking: bool = True
    adapter: str | None = None


def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chats/{chat_id}/reply")
async def reply(chat_id: str, req: ReplyIn):
    eng = require_engine()
    assert llm
    if eng.state != "ready" or not eng.model:
        raise HTTPException(409, "Load a model first.")
    if req.adapter and req.adapter not in (a.id for a in eng.adapters):
        raise HTTPException(400, f"Adapter not loaded: {req.adapter}")
    chat = get_chat(chat_id)
    if req.content:
        store.add_message(chat_id, "user", req.content)
        chat = get_chat(chat_id)
    if not chat["messages"] or chat["messages"][-1]["role"] != "user":
        raise HTTPException(400, "There is no message to reply to.")

    model = eng.model
    thinking = req.thinking if model.thinking_toggle else model.thinking
    messages = build_messages(chat, eng.context)
    params = sampling_for(model.path, thinking, {k: chat["settings"].get(k) for k in ("temperature", "max_tokens")})

    async def events():
        reasoning: list[str] = []
        content: list[str] = []
        try:
            async for kind, text in llm.stream(messages, thinking=thinking, adapter=req.adapter, **params):
                (reasoning if kind == "reasoning" else content).append(text)
                yield sse({"type": kind, "text": text})
        except Exception as e:  # engine errors reach the UI instead of a broken stream
            log.exception("generation failed")
            yield sse({"type": "error", "text": str(e)})
        finally:  # also runs when the user presses stop: keep what was generated
            saved = None
            if content or reasoning:
                saved = store.add_message(chat_id, "assistant", "".join(content).strip(),
                                          "".join(reasoning).strip(), model.id)
        yield sse({"type": "done", "message": saved})

        if not chat["title"] and content:
            first = chat["messages"][0]["content"][:500]
            try:
                title = await llm.complete([{"role": "user", "content":
                    f"Write a 3-6 word title for a conversation that starts with: «{first}». "
                    "Reply with the title only, in the language of the message."}],
                    priority=PRIORITY_BACKGROUND, max_tokens=24)
                title = title.strip().strip('"«»*#').splitlines()[0][:80]
            except Exception:
                title = first[:60]
            store.update_chat(chat_id, title=title)
            yield sse({"type": "title", "text": title})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# --- text to speech ----------------------------------------------------------------------------
class SpeechIn(BaseModel):
    text: str
    voice: str | None = None
    lang: str = "auto"
    style: str | None = None
    pace: str | None = None
    markdown: bool = False  # True for chat answers: markup is stripped before reading


class OpenAISpeechIn(BaseModel):
    input: str
    voice: str | None = None
    model: str | None = None
    instructions: str | None = None  # a Libra style, e.g. "calm"
    response_format: str = "wav"


@app.get("/api/tts")
def tts_status():
    return speech.status()


async def synthesize(text: str, **options) -> Response:
    if not text.strip():
        raise HTTPException(400, "No text to read.")
    try:
        wav = await speech.synthesize(text, **options)
    except ValueError as e:  # unknown voice, style or language
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        log.exception("text to speech failed")
        raise HTTPException(500, f"Speech synthesis failed: {e}") from e
    return Response(wav, media_type="audio/wav")


@app.post("/api/tts")
async def tts(req: SpeechIn):
    text = speakable(req.text) if req.markdown else req.text
    return await synthesize(text, voice=req.voice, lang=req.lang, style=req.style, pace=req.pace)


@app.post("/v1/audio/speech")
async def openai_speech(req: OpenAISpeechIn):
    if req.response_format != "wav":
        raise HTTPException(400, "Supported format: wav.")
    voice = req.voice if req.voice in VOICES else None  # OpenAI names (alloy, …) get the default voice
    return await synthesize(req.input, voice=voice, style=req.instructions)


# --- OpenAI-compatible passthrough -----------------------------------------------------------
@app.api_route("/v1/{path:path}", methods=["GET", "POST"])
async def openai_proxy(path: str, request: Request):
    eng = require_engine()
    if eng.state != "ready":
        raise HTTPException(409, "No model loaded.")
    body = await request.body()
    if body and eng.name == "mlx":  # mlx_lm would try to download any model name it doesn't know
        try:
            body = json.dumps({**json.loads(body), "model": "default_model"}).encode()
        except ValueError:
            pass
    client = httpx.AsyncClient(timeout=None, headers=eng.headers)
    try:
        upstream = await client.send(
            client.build_request(request.method, f"{eng.base_url}/v1/{path}", content=body,
                                 headers={"content-type": request.headers.get("content-type", "application/json")}),
            stream=True)
    except httpx.HTTPError as e:
        await client.aclose()
        raise HTTPException(502, f"The engine did not answer: {e}") from e

    async def close():
        await upstream.aclose()
        await client.aclose()

    return StreamingResponse(upstream.aiter_raw(), status_code=upstream.status_code,
                             media_type=upstream.headers.get("content-type"), background=BackgroundTask(close))


@app.exception_handler(EngineError)
async def engine_error(_, exc: EngineError):
    from fastapi.responses import JSONResponse
    return JSONResponse({"detail": str(exc)}, status_code=502)


if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
