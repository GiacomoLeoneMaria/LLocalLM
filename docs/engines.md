# How LLocaLM works inside: engines, memory, caches, long chats

This document explains what really happens when you load a model and write a message: which processes run, where the
memory goes, how the caches work, what happens when a chat gets long and what differs between MLX and vLLM. Code
references have the form `file.py` → `function`.

## Contents

1. [Overview: processes and ports](#1-overview-processes-and-ports)
2. [Hardware and engine choice](#2-hardware-and-engine-choice)
3. [Model catalog](#3-model-catalog)
4. [Engine life cycle](#4-engine-life-cycle)
5. [The journey of a message](#5-the-journey-of-a-message)
6. [Long chats and the context window](#6-long-chats-and-the-context-window)
7. [KV cache and prompt cache](#7-kv-cache-and-prompt-cache)
8. [Memory: where it goes and how much you need](#8-memory-where-it-goes-and-how-much-you-need)
9. [Parallel requests and priority](#9-parallel-requests-and-priority)
10. [Thinking (reasoning)](#10-thinking-reasoning)
11. [LoRA](#11-lora)
12. [MLX details](#12-mlx-details)
13. [vLLM details](#13-vllm-details)
14. [Voice (Libra-TTS)](#14-voice-libra-tts)
15. [Data on disk and configuration](#15-data-on-disk-and-configuration)
16. [Common problems](#16-common-problems)
17. [Adding an engine](#17-adding-an-engine)

---

## 1. Overview: processes and ports

LLocaLM does not load the text model's weights in its own process. It starts a **server compatible with the OpenAI API**
as a child process and talks to it over HTTP.

```text
browser ──HTTP──▶ LLocaLM (FastAPI, :4000) ──HTTP──▶ engine (child process, :4001)
                  server.py  llm.py  store.py        mlx_lm | vllm | llama-server
                  tts.py (Libra-TTS, in the same process)
```

| Process | Port | What it holds |
| --- | --- | --- |
| LLocaLM | `port` (4000) | API for the UI, built UI, SQLite, `/v1` proxy, text to speech |
| Engine | `engine_port` (4001) | model weights, KV cache, prompt cache, generation |

Why a separate process:

- the engine can crash (out of memory, incompatible model) without taking down LLocaLM and the chats;
- switching model means stopping one process and starting another: all the GPU memory is really released;
- `mlx_lm server` and `vllm serve` are already optimized (batching, caches): LLocaLM does not have to reimplement them.

| File in `llocalm/engines/` | Role |
| --- | --- |
| `__init__.py` | `create_engines()`: the engines available on this machine |
| `base.py` | `Engine`: process life cycle, start with retries, logs, stop |
| `mlx.py` | `MlxEngine`: command line of `mlx_lm server` |
| `mlx_server.py` | `mlx_lm server` with an API key, which it does not support by itself |
| `llamacpp.py` | `LlamaCppEngine`: command line of `llama-server`, for GGUF files |
| `vllm.py` | `VllmEngine`: command line of `vllm serve`, per-GPU options, self-healing |

## 2. Hardware and engine choice

At startup `server.py` calls `hardware.py` → `detect()` and then `engines/__init__.py` → `create_engines()`.

| Machine | Engine | Memory considered "usable" |
| --- | --- | --- |
| macOS on Apple Silicon | MLX | 75% of the RAM: the limit macOS gives the GPU by default |
| NVIDIA GPU visible to `nvidia-smi` (vLLM is only installed on Linux) | vLLM | sum of the VRAM of all GPUs |
| Other | only llama.cpp, if `llama-server` is installed; otherwise the chat API answers 503 | not detected (0) |

`engine = "mlx" | "vllm" | "llamacpp"` in `~/.llocalm/config.toml` (or the `LLOCALM_ENGINE` variable) forces the choice.

Next to MLX or vLLM there is **llama.cpp**, used for GGUF files if `llama-server` is installed. **One engine at a time is
active, with one model**: loading a model of the other engine unloads the previous one (`server.py` → `activate`).

## 3. Model catalog

`catalog.py` → `scan()` looks for models on disk, without loading them:

- the Hugging Face cache (`~/.cache/huggingface/hub`, `HF_HOME`, `HF_HUB_CACHE`): all the snapshots of each repo (for the
  same name, the most recent wins) and their subfolders with GGUF files;
- `~/models`, `~/.lmstudio/models` and the folders in `model_dirs`, up to 4 levels deep.

A folder is a **model** if it has a `config.json` and weights (`*.safetensors` / `*.bin`); it is a **LoRA** if it has an
`adapter_config.json`. From these files LLocaLM derives:

| Field | From | Use |
| --- | --- | --- |
| `quant` | `quantization` (MLX) or `quantization_config.quant_method` | which engine can load it |
| `engines` | `mlx-*` → MLX only; AWQ/GPTQ/FP8/… → vLLM only; bf16/fp16 → both | whether the model can be loaded here |
| `size_gb` | sum of the weight files | memory estimate |
| `fits` | `size_gb × 1.1 < usable memory` | "may not fit" warning (rough estimate, see §8) |
| `context` | `max_position_embeddings` | declared maximum context |
| `thinking` | the chat template contains `<think>`, `enable_thinking` or `reasoning_effort` | shows the reasoning |
| `thinking_toggle` | the template contains `enable_thinking` | shows the *Thinking* button |
| `chat` | there is a chat template | base models are listed but cannot be loaded |

For GGUF files the same fields come from the file's own header (`gguf.py`), and every quantization is a separate model.

## 4. Engine life cycle

### States

```text
        load()                 /health = 200
idle ───────────▶ loading ─────────────────────▶ ready
  ▲                  │                             │
  │ unload()         │ failed after the retries    │ the process dies while serving
  │                  ▼                             ▼
  └────────────── error ◀──────────────────────────┘
```

The state is the colored dot in the UI header.

### Loading: `base.py` → `Engine.load()`

`POST /api/models/load` checks model, engine and adapters, then runs `load()` **in the background**: the response comes
back at once with state `loading`, and the UI polls `/api/status` every 1.5 s.

1. Takes a lock: two loads never overlap.
2. Stops the previous process (`_stop`): the old model's memory is released before the new one is loaded.
3. Prepares the options with `options(model)`.
4. Up to **4 attempts** (`MAX_ATTEMPTS`):
   1. `command()` builds the command line;
   2. `_start()` starts the process and waits for `GET /health` to answer 200;
   3. if it starts: reads the real context from the engine (`max_model_len` in `/v1/models` on vLLM, `/props` on
      llama.cpp; on MLX it stays `max_position_embeddings`), state `ready`;
   4. if it fails: `fix(log, opts)` may correct the options (e.g. a shorter context). The correction, written for the
      user, goes in `notes` (visible in the *Models* window) and the start is retried. If `fix` returns `None` the error
      is final.
5. On error: process stopped, state `error`, message = the most meaningful log line (`_last_error`).

### The child process: `_start()`, `_pump()`, `_stop()`

- `start_new_session=True`: the server and its workers have **their own process group**, so they all stop together (vLLM
  creates several).
- `PYTHONUNBUFFERED=1`: logs arrive immediately.
- Each engine receives a **random API key** in an environment variable, and LLocaLM sends it with every request: web pages
  and other programs cannot use the engine port directly.
- `_pump` reads stdout+stderr line by line and puts them in the **last 300 lines in memory** (used by `fix`, by the errors
  and by `GET /api/engine/logs`) and in **`~/.llocalm/engine.log`**, with the date and command of every start.
- Waiting for `/health` takes at most **30 minutes** (`STARTUP_TIMEOUT`): the first vLLM start may compile kernels for a
  long time.
- If the process dies **after** `ready`, the state becomes `error` with the last error in the logs.
- `_stop()`: `SIGTERM` to the whole group, a 20 s wait, then `SIGKILL` and another 5 s.

## 5. The journey of a message

`POST /api/chats/{id}/reply` (`server.py` → `reply`):

1. The user message is **saved** in SQLite.
2. The **prompt is built** (`build_messages`):
   - the personality's system prompt, if any (for roleplay it is wrapped in fixed instructions asking to stay in
     character);
   - the chat history, cut if too long (§6);
   - only the **text** of previous answers is sent, never their reasoning.
3. **Sampling parameters** (`llm.py` → `sampling_for`), in order of precedence:
   1. temperature and max tokens set in the chat (settings icon in the header);
   2. the model's `generation_config.json` (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`);
   3. presets for Qwen3-style models: `0.6 / 0.95 / 20` with thinking, `0.7 / 0.8 / 20` without.
4. **Request to the engine** (`llm.py` → `LLM.stream`): streaming `POST /v1/chat/completions`, with
   `chat_template_kwargs.enable_thinking` if the model supports it and the engine-specific fields (`request_fields`:
   priority on vLLM, model name on MLX).
5. **Streaming to the UI** with server-sent events: each chunk is `reasoning` or `content` (§10).
6. The **answer is saved**, even if you press *Stop*: what was generated up to then is kept.
7. **Title** (first exchange only): a second short request (24 tokens, thinking off, low priority).

Regenerating or editing a message deletes that message and all the later ones (`DELETE .../messages/{id}`) and repeats
step 2.

## 6. Long chats and the context window

### The context window

The model only sees a limited number of tokens per request: prompt + answer. LLocaLM uses this limit:

| Engine | Value of `context` |
| --- | --- |
| vLLM | the `max_model_len` the server started with: it may be **lower** than the model's if memory is short (§13) |
| MLX | the model's `max_position_embeddings` (e.g. 40960 for Qwen3). MLX enforces no limit: it is the maximum the model was trained for |
| llama.cpp | the `ctx_size` it started with (32768 by default, capped at the model's context) |

### How LLocaLM shortens the history: `server.py` → `build_messages`

```text
budget (characters) = context × 0.7 (HISTORY_SHARE) × 3.5 (CHARS_PER_TOKEN) − length of the system prompt
```

- **70%** of the context is for the history, **30%** is left for the answer (and the reasoning).
- Tokens are estimated at **3.5 characters each**, without tokenizing: fast but approximate. It is cautious for English
  text; in code, Chinese or Japanese a token covers fewer characters, and the estimate may exceed the limit.
- It starts from the most recent message and goes back while there is budget. Older messages are **left out** whole, not
  summarized or cut in half.
- The **system prompt is always included**: the personality is never lost, even in very long chats.
- The last message is always included, even if it exceeds the budget by itself.
- Messages left out stay in the database and in the UI: the model simply no longer sees them.

Example: Qwen3 with a 40960 context → about 100,000 characters of history, some fifty pages.

### What happens past the limit

| Situation | vLLM | MLX |
| --- | --- | --- |
| Prompt longer than the context (wrong estimate) | error 400 shown in the chat | it generates anyway; past the training context the quality drops |
| Prompt + answer past the context | the answer stops at the limit | it goes on while there is memory (or up to `max_tokens`) |

### Limits of this approach

- There is no long-term memory and no summary: what leaves the window is forgotten.
- Once a chat starts being cut, **the prompt changes from the beginning** at every new message: the prompt cache (§7) no
  longer finds a common prefix and the model has to read the whole history again. Very long chats are therefore slower at
  every answer.

## 7. KV cache and prompt cache

### What the KV cache is

To generate each new token the model needs the "keys" and "values" (K, V) of **all** the previous tokens, for every
layer. Computing them again each time would be very slow, so they are kept in memory: this is the KV cache. It grows
linearly with the length of the conversation:

```text
bytes per token = 2 (K and V) × layers × KV heads × head size × bytes per value
```

Example with Qwen3-8B (36 layers, 8 KV heads, head size 128):

| KV format | Per token | 8,000 tokens | 32,000 tokens |
| --- | --- | --- | --- |
| bf16 (2 bytes) | 144 KB | 1.2 GB | 4.7 GB |
| fp8 / 8 bit (1 byte) | 72 KB | 0.6 GB | 2.4 GB |
| 4 bit | ~36 KB | 0.3 GB | 1.2 GB |

Generating an answer has two phases:

- **prefill**: the model reads the whole prompt and fills the KV cache. This is the pause before the first token, and it
  grows with the length of the chat;
- **decode**: one token at a time, each added to the KV cache.

### Prompt cache: reusing work between messages

In a chat, every request contains the whole previous conversation plus the new message. If the engine keeps the KV cache
of the previous request, it only has to prefill the new tokens. MLX and vLLM both do it, in different ways.

#### MLX: LRU cache by prefix (`--prompt-cache-size 4`)

`mlx_lm server` keeps in memory a tree (trie) of the token sequences already processed, each with its KV cache. On every
request (`LRUPromptCache.fetch_nearest_cache`):

1. if the exact same sequence exists, it is reused whole;
2. if there is a longer sequence with a common prefix, its cache is copied and **trimmed** to the common prefix (this
   happens when you regenerate or edit a message);
3. otherwise the longest sequence that is a prefix of the new prompt is used (the normal case: a new message at the end
   of the chat);
4. only the remaining tokens are processed.

LLocaLM starts MLX with **at most 4 entries** in the cache (`[mlx] prompt_cache_size`). When they are full the least
recently used entry is removed, preferring those that end with a model answer over those that end with a user message or a
system prompt. In practice the last ~4 active chats answer at once; going back to an old chat means reading it all again.

Note: LLocaLM sets no limit in bytes (`--prompt-cache-bytes`), so 4 very long chats can take several GB of unified memory
(see the table above). If needed, add one with `[mlx] extra_args = ["--prompt-cache-bytes", "4GB"]`.

#### vLLM: automatic prefix caching in blocks

vLLM divides the KV cache in fixed-size **blocks** of tokens (PagedAttention), taken from an area of GPU memory reserved
at startup (§8). With automatic prefix caching (on by default in recent versions):

- every full block is identified by a hash of its content and of everything before it;
- a new request that starts with the same tokens reuses those blocks without computing them again, even if it comes from
  another chat (for example, the same system prompt of a personality);
- blocks no longer in use stay cached until the space is needed, then they are freed starting from the least recent.

There is no maximum number of chats: only the space in the KV area matters.

### Quantizing the KV cache

| Engine | Option | Effect |
| --- | --- | --- |
| vLLM | `[vllm] kv_cache_dtype = "fp8"` (default) | half the memory, more context or more requests together. Turned off automatically on GPUs that do not support it |
| MLX | `[mlx] kv_bits = 4` or `8` (off by default) | quantizes the KV cache from token 5000 on. **Turns batching off**: requests are served one at a time |

## 8. Memory: where it goes and how much you need

### Mac (MLX, unified memory)

RAM is shared between CPU and GPU. With a model loaded, memory is taken by:

| Item | How much |
| --- | --- |
| Weights | about the size of the files (`size_gb`) |
| KV cache of running requests | grows with the length (§7), no fixed limit |
| Prompt cache | up to 4 whole KV caches of past chats |
| Libra-TTS, if used | about 2 GB, in LLocaLM's process, until LLocaLM is closed |
| macOS and other apps | the rest |

`mlx_lm` raises the GPU's "wired" memory limit to the value recommended by Metal. If memory runs out, macOS uses swap and
generation gets much slower: there is no clear error as on NVIDIA.

The catalog's `fits` check (`size_gb × 1.1 < 75% of the RAM`) only considers the weights plus 10%: a model that "fits" may
still be tight with long chats.

### NVIDIA (vLLM)

vLLM decides everything at startup:

```text
memory for the KV cache = VRAM × gpu_memory_utilization (0.92) − weights − activations − CUDA graphs
```

- The KV space is **all reserved at once**: `nvidia-smi` shows the GPU almost full even without requests. This is normal.
- `max_model_len` must fit in the KV area for at least one request. If it does not, vLLM refuses to start and reports the
  possible length: LLocaLM reads it and tries again (§13).
- More KV space means more parallel requests and more prompt cache.
- With several GPUs, the weights are split between them (tensor parallel) and each has its share of the KV cache.

The rest of the GPU (8%) is left to other processes. If the GPU is shared, lower `gpu_memory_utilization`.

## 9. Parallel requests and priority

Requests that arrive together (several chats, title generation, external tools on `/v1`) are processed **in a batch**: a
single pass of the model produces one token for each request. It costs little more than a single one.

| | MLX | vLLM |
| --- | --- | --- |
| Batching | up to 4 requests in decode (`decode_concurrency`) and 8 prompts in prefill | continuous batching: requests enter and leave the batch at every step, limited by the KV memory |
| When there is no batching | with `kv_bits` on, or with models `mlx_lm` cannot batch | always on |
| Priority | ignored | `--scheduling-policy priority`: chat `0`, background work `1`; the chat goes first |

On vLLM, if the KV memory runs out during generation, the lowest priority requests are **suspended** (preemption) and
resumed later, computing their cache again.

## 10. Thinking (reasoning)

1. The catalog finds out whether the model reasons (`thinking`) and whether reasoning can be switched off
   (`thinking_toggle`) by reading the chat template.
2. With the *Thinking* button, LLocaLM sends `chat_template_kwargs: {"enable_thinking": true|false}`: it is the model's
   template that decides whether to open the `<think>` block.
3. Reasoning can arrive in three ways, and `llm.py` merges them into a single `reasoning` stream:
   - the `reasoning_content` field (vLLM with `--reasoning-parser`, llama.cpp);
   - the `reasoning` field (`mlx_lm server`, which separates the reasoning by itself);
   - `<think>…</think>` tags in the text: `ThinkSplitter` separates them, even when a tag is split between two chunks of
     the stream.
4. Reasoning is saved and shown, but **not sent back** to the model in later turns: it saves context, and it is what the
   templates of reasoning models expect.
5. Internal requests (the title) have thinking off, and any `<think>` is removed from the text.

## 11. LoRA

| | MLX | vLLM |
| --- | --- | --- |
| Format | MLX (`adapters.safetensors`) | PEFT (`adapter_model.safetensors`) |
| How many | one | several (`max_loras`, maximum rank `max_lora_rank`) |
| When it is chosen | when the model is loaded (`--adapter-path`) | per request, from the menu next to the message box: the adapter name goes in the `model` field |
| Switching adapter | reload the model | immediate |

LLocaLM checks, loosely, that the adapter's base model has the same name as the loaded model (`Adapter.fits`).

## 12. MLX details

```text
python -m llocalm.engines.mlx_server --model <path> --host 127.0.0.1 --port 4001
  --max-tokens 32768 --decode-concurrency 4 --prompt-cache-size 4 --allowed-origins http://127.0.0.1:4001
  [--trust-remote-code] [--kv-bits N] [--adapter-path <lora>] [extra_args]
```

- It uses LLocaLM's own interpreter (`sys.executable`), hence the `mlx_lm` installed by `uv sync`.
- `--max-tokens 32768`: the server's default (512) would cut answers short. The chat's value, if set, wins.
- No `fix`: if the start fails, the error is shown as it is.
- Every request has `"model": "default_model"` (`request_fields`): with any other name `mlx_lm` would try to download a
  model with that name. For the same reason the `/v1` proxy in `server.py` rewrites the field.

## 13. vLLM details

### Initial options (`options`)

They start from `[vllm]` in the configuration and are adapted to the oldest GPU present:

| Compute capability | What changes |
| --- | --- |
| ≥ 8.0 (Ampere and later) | defaults: bfloat16, fp8 KV cache, LoRA |
| 7.5 (Turing) | float16, KV cache in the model's format |
| < 7.5 (Volta) | as above, and no LoRA |

### Command line (`command`)

```text
vllm serve <path> --served-model-name <id> --host 127.0.0.1 --port 4001
  --tensor-parallel-size <N> --gpu-memory-utilization 0.92 --kv-cache-dtype fp8
  --scheduling-policy priority --allowed-origins '["http://127.0.0.1:4001"]'
  [--trust-remote-code] [--max-model-len] [--dtype] [--enforce-eager] [--reasoning-parser]
  [--enable-lora --max-loras --max-lora-rank --lora-modules id=path ...] [extra_args]
```

- **Tensor parallel**: the largest power of 2 not above the number of GPUs (3 GPUs → 2).
- **CUDA graphs**: captured at startup, they make generation faster but take memory and lengthen the start.
  `enforce_eager = true` turns them off.
- **Reasoning parser**: only for models with thinking. Chosen from `model_type` (`REASONING_PARSERS`), otherwise `qwen3`.
  It can be forced with `[vllm] reasoning_parser`.

### Self-healing (`fix`)

It only reads the error lines of the log (at startup vLLM also prints its own arguments, which would give false
positives) and applies **one** correction per attempt:

| Error in the logs | Correction |
| --- | --- |
| the context does not fit in the KV cache (vLLM reports the possible length) | `max_model_len` = that value, rounded down to a multiple of 1024 |
| the model does not support LoRA | LoRA turned off |
| fp8 / `kv_cache_dtype` not supported | KV cache in the model's format (`auto`) |
| bfloat16 not supported | `--dtype float16` |
| out of GPU memory | first `--enforce-eager`, then the context is halved down to 4096 |

After 4 attempts, or if no rule applies, the load fails with the last error.

## 14. Voice (Libra-TTS)

Text to speech is **not** an engine: `tts.py` → `Speech` loads Libra-TTS inside LLocaLM's process.

- It is loaded on first use (a download of about 1 GB the first time), then stays in memory (~2 GB).
- Backends: MLX on Apple Silicon, PyTorch CUDA on Linux, ONNX Runtime on CPU elsewhere.
- One synthesis at a time (lock), run in a thread so the server is not blocked.
- For chat answers the Markdown is cleaned up (`speakable`): no code blocks, tables or symbols.
- Text in Latin script is read as English when the language is "automatic": other languages must be chosen.
- Exposed on `POST /api/tts` (UI) and `POST /v1/audio/speech` (OpenAI compatible, WAV only).

## 15. Data on disk and configuration

| Path | Content |
| --- | --- |
| `~/.llocalm/llocalm.db` | SQLite: chats, messages (with reasoning and the model used), personalities |
| `~/.llocalm/engine.log` | log of every engine start |
| `~/.llocalm/config.toml` | configuration (optional) |
| `~/.cache/huggingface/hub` | downloaded models and Libra-TTS weights |

`LLOCALM_HOME` moves `~/.llocalm`. The options in `config.toml` (`config.py`):

| Key | Default | Effect |
| --- | --- | --- |
| `host`, `port` | `127.0.0.1`, `4000` | where LLocaLM listens |
| `engine_port` | `4001` | the engine's internal port |
| `engine` | `auto` | `mlx`, `vllm`, `llamacpp` or `auto` |
| `trust_remote_code` | `false` | run the Python code included in model repos |
| `allowed_hosts` | `[]` | other host names LLocaLM can be reached with |
| `model_dirs` | `~/models`, `~/.lmstudio/models` | folders to look for models in |
| `default_model` | none | model loaded at startup |
| `[vllm] gpu_memory_utilization` | `0.92` | share of VRAM vLLM may use |
| `[vllm] max_model_len` | the model's own | maximum context (reduced automatically if it does not fit) |
| `[vllm] kv_cache_dtype` | `fp8` | KV cache format |
| `[vllm] enforce_eager` | `false` | turns CUDA graphs off |
| `[vllm] max_loras`, `max_lora_rank` | `4`, `64` | multi-LoRA limits |
| `[vllm] reasoning_parser` | automatic | forces the reasoning parser |
| `[mlx] kv_bits` | none | 4 or 8 bit KV cache (turns batching off) |
| `[mlx] decode_concurrency` | `4` | requests generated in parallel |
| `[mlx] prompt_cache_size` | `4` | chats kept in the prompt cache |
| `[llamacpp] ctx_size` | `32768` | context, capped at the model's own and halved if it does not fit |
| `[llamacpp] n_gpu_layers` | `999` | layers on the GPU; `0` for CPU only |
| `[llamacpp] parallel` | automatic | number of parallel requests |
| `[llamacpp] vision` | `true` | load the `mmproj` file when there is one |
| `extra_args` in `[vllm]`, `[mlx]`, `[llamacpp]` | `[]` | arguments added to the engine's command line |

Environment variables: `LLOCALM_HOST`, `LLOCALM_PORT`, `LLOCALM_ENGINE_PORT`, `LLOCALM_ENGINE`, `LLOCALM_DEFAULT_MODEL`.

## 16. Common problems

| Symptom | Likely cause | What to do |
| --- | --- | --- |
| Long pause before the answer in a long chat | prefill of the whole history; cache lost because the chat was cut or dropped from the cache | normal; new chat or smaller model |
| The model "forgets" the start of the chat | the history exceeded 70% of the context (§6) | summarize by hand and start a new chat |
| Slow Mac, a lot of memory in use | large model + KV cache + prompt cache + voice | smaller model, `kv_bits = 8`, `--prompt-cache-bytes` |
| vLLM starts with a shorter context than expected | the KV cache did not fit: see the notes in the *Models* window | more GPUs, `kv_cache_dtype = "fp8"`, a quantized model |
| GPU full even without requests | vLLM reserves the KV cache at startup | normal; lower `gpu_memory_utilization` if you need space |
| The model does not follow the personality | model too small (below ~4B) | a larger model |
| Error at startup | see the *Models* window and `~/.llocalm/engine.log` | depends on the error |

## 17. Adding an engine

1. Write a subclass of `Engine` with `name`, `command()` and, if needed, `options()`, `fix()`, `active_adapters()` and
   `request_fields()`. The server must expose `/health` and the OpenAI API on `engine_port`, and read its API key from the
   `key_env` variable.
2. Register it in `create_engines()` and let `hardware.detect()` choose it.
3. Teach `catalog.py` the weight formats it can load (`model.engines`).
