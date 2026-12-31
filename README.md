<p align="center"><img src="assets/logo.svg" alt="LLocaLM" width="120"></p>

# LLocaLM

A web interface to chat with language models running **on your own computer**. It finds the models you already have,
picks the right engine for your machine and starts it for you. No account, no database to install.

- [Requirements](#requirements) · [Getting started](#getting-started) · [Models](#models) · [Features](#features) ·
  [API](#openai-api)
- [**Security: read before use**](#security-and-privacy) · [Known limitations](#known-limitations)
- [Configuration](#configuration) · [Troubleshooting](#troubleshooting) · [Contributing](#contributing) ·
  [License](#license)

## Requirements

| Machine | Engine | Formats | Status |
|---|---|---|---|
| Apple Silicon Mac | **MLX** (`mlx_lm`) | MLX, bf16/fp16 safetensors | tested |
| Apple Silicon Mac | **llama.cpp** (`llama-server`) | GGUF | tested |
| Linux + NVIDIA GPU | **vLLM** | safetensors, AWQ, GPTQ, FP8 | **not yet tested in this version** |
| Linux | **llama.cpp** (`llama-server`) | GGUF, on CUDA or CPU | **not yet tested in this version** |

Windows is not supported: stopping the engine relies on features only macOS and Linux have.

You need:
- [uv](https://docs.astral.sh/uv/), which also installs Python 3.12 and the dependencies;
- [Node.js](https://nodejs.org/), to build the UI on first start;
- for GGUF models, `llama-server` in your `PATH`: `brew install llama.cpp` on a Mac,
  [a build with CUDA](#llamacpp-on-linux) on Linux.

### llama.cpp on Linux

vLLM does not need this: only GGUF models do. With an NVIDIA GPU and the CUDA toolkit (`nvcc --version` must work), on
Debian/Ubuntu as root:

```bash
apt-get update && apt-get install -y git cmake build-essential libssl-dev
git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
cmake -B build -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j"$(nproc)" --target llama-server
ln -sf ~/llama.cpp/build/bin/llama-server /usr/local/bin/llama-server
llama-server --list-devices    # must list the GPU
```

Then restart LLocaLM: it looks for `llama-server` only at startup. For a CPU-only build, leave out `-DGGML_CUDA=ON`.
On RunPod, use `/workspace/llama.cpp` instead of `~/llama.cpp` to keep the build on the volume; on a new pod, only the
`ln` command is needed again.

## Getting started

From the project folder:

```bash
uv sync           # installs mlx-lm on a Mac, vLLM on Linux
uv run llocalm    # builds the UI if needed, starts everything and opens http://127.0.0.1:4000
```

On first start the *Models* window opens: load a model you already have, or search for one on Hugging Face.

| Option | Effect |
|---|---|
| `--port 4000` | port of the UI and the API |
| `--host 127.0.0.1` | address to listen on ([read this first](#security-and-privacy)) |
| `--no-browser` | do not open the browser |
| `--rebuild-ui` | rebuild the UI: needed after every code update |

## Models

LLocaLM looks for models in:
- the Hugging Face cache (`~/.cache/huggingface/hub`, or `HF_HOME` / `HF_HUB_CACHE`)
- `~/models` and `~/.lmstudio/models`
- the folders in `model_dirs` in the [configuration](#configuration)

For each one it shows size, quantization, context and whether it can run on your machine. One model is loaded at a time.
Every GGUF quantization is a model of its own, for example `org/repo:Q4_K_M`.

**Downloading.** In *Models*, type the repo name (`owner/name`) and press *Search*: you see its size and, for GGUF repos,
every quantization. For private or gated repos, run `uv run hf auth login` first.

**Which one to choose:**
- on a Mac, `mlx-community` repos, for example `mlx-community/Qwen3-8B-4bit`;
- for GGUF, `Q4_K_M` is a good starting point. 1-2 bit quantizations, especially of small models, may give nonsensical
  answers;
- leave some memory free on top of the model size: long chats need more.

**LoRA.** Folders with an `adapter_config.json` are listed in *Models*. MLX applies one, when the model is loaded; vLLM can
load several, and you pick one from the menu next to the message box. llama.cpp does not use them.

## Features

- **Thinking**: reasoning is kept separate from the answer. If the model allows it, the *Thinking* button turns it off.
- **Personalities**: reusable instructions for the model, including roleplay characters.
- **Voice** ([Libra-TTS](https://huggingface.co/Ekam/Libra-TTS)): reads answers, or any text, aloud in 16 languages. The
  model (~1 GB) is downloaded on first use. Choose the language: in automatic mode, text in Latin script is read as
  English.
- **Per-chat settings**: temperature and maximum length; when empty, the model's recommended values are used.
- **Edit and regenerate**: rewriting a message or regenerating an answer **deletes** everything after it.

## OpenAI API

Other tools can use the loaded model at `http://127.0.0.1:4000/v1`:

```bash
curl http://127.0.0.1:4000/v1/models
curl http://127.0.0.1:4000/v1/audio/speech -H 'content-type: application/json' \
  -d '{"input": "Hello there"}' -o voice.wav
```

Chats go through `/v1/chat/completions`; speech is WAV only. Always use port 4000: port 4001 is internal and protected by
a key.

## Security and privacy

**What to watch out for:**

- **There is no login.** By default only your computer can reach LLocaLM. With `--host 0.0.0.0`, anyone on your network
  can read and delete your chats, use your models and download more. Only do this on networks you trust, and **never
  expose it to the Internet**.
- **Keep `trust_remote_code` off.** When it is on, models can run the Python code in their repo on your computer. Some
  models need it: turn it on only if you trust **every** model you load.
- **Download from authors you know.** LLocaLM does not check who published a model or what it contains.
- **Chats are not encrypted.** They are stored in `~/.llocalm/llocalm.db`, readable only by your user. If you share
  `~/.llocalm/engine.log` to report a problem, check what is in it first.
- **Models make mistakes.** Check their answers, especially before running commands or code they suggest.

**What LLocaLM does to protect you:** it rejects requests from other sites open in your browser and from unknown host
names, protects the engine port with a random key on every start, and shows remote images in answers as links, since
loading them could leak data.

**What leaves your computer:** chats are processed locally. LLocaLM connects to Hugging Face when you search for or
download a model, and the first time you use the voice; `uv` and `npm` download the dependencies. vLLM collects usage
statistics on its own: set `VLLM_NO_USAGE_STATS=1` to turn them off.

**Found a vulnerability?** Please do not open a public issue: use *Security → Report a vulnerability* on the project's
GitHub page.

## Known limitations

- vLLM, the LoRA menu on vLLM and llama.cpp on Linux have not been tested in this version. Reports are welcome.
- The UI only sends text. Vision models load, but images can only be sent through the API.
- A vision GGUF in a subfolder does not find its `mmproj` file if that is in the main folder.
- Downloads show no percentage and cannot be cancelled from the UI.
- Without a supported GPU the memory is not detected: every model shows "may not fit in memory", even when it does fit.
- When a chat exceeds about 70% of the context, the oldest messages are no longer sent to the model.
- Switching model or pressing *Unload* during a load only takes effect once that load is over.
- `~/.llocalm/engine.log` grows with every start: you can delete it while LLocaLM is not running.

## Configuration

Optional, in `~/.llocalm/config.toml`:

```toml
port = 4000
engine = "auto"                 # auto | mlx | vllm | llamacpp (llama.cpp only)
model_dirs = ["~/models", "/data/llm"]
default_model = "mlx-community/Qwen3-8B-4bit"   # loaded at startup
trust_remote_code = false       # true: run the Python code included in model repos
allowed_hosts = []              # other names LLocaLM is reached with, e.g. ["mac-mini.local"]

[vllm]
gpu_memory_utilization = 0.92
max_model_len = 32768           # if omitted: the model's own, reduced automatically if it does not fit
kv_cache_dtype = "fp8"
enforce_eager = false
extra_args = ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]

[mlx]
kv_bits = 8                     # quantized KV cache for long contexts (turns batching off)
decode_concurrency = 4

[llamacpp]
ctx_size = 32768                # capped at the model's context; halved automatically if it does not fit in memory
n_gpu_layers = 999              # everything on the GPU; 0 for CPU only
vision = true                   # load the mmproj when there is one
extra_args = ["--flash-attn", "on"]
```

All the options are in [docs/engines.md](docs/engines.md#15-data-on-disk-and-configuration). `LLOCALM_HOME` moves the
`~/.llocalm` folder.

### Self-healing vLLM start

If vLLM does not start, LLocaLM reads the error, fixes the options and tries again (up to 4 attempts). The fixes are
shown in the *Models* window:
- the context does not fit in the KV cache: use the maximum length estimated by vLLM
- out of memory: first turn CUDA graphs off, then halve the context
- fp8 KV cache or bfloat16 not supported: switch to `auto` / `float16`
- the model does not support LoRA: turn the adapters off

On GPUs with a compute capability below 8.0 it uses float16 and no fp8 KV cache from the start, and LoRA only from 7.5
up.

## Troubleshooting

| Symptom | What to do |
|---|---|
| The model does not load | read the error in *Models* and in `~/.llocalm/engine.log` |
| GGUF models are listed as not usable | install `llama-server` ([on Linux](#llamacpp-on-linux)) and restart LLocaLM |
| "requires … custom module" | the model needs its own code: see `trust_remote_code` in [Security](#security-and-privacy) |
| "Host or origin not allowed" | add the name you open LLocaLM with to `allowed_hosts` |
| Port already in use | use `--port`; for the internal port, `engine_port` in the configuration |
| The page does not open or is outdated | `uv run llocalm --rebuild-ui` |
| Slow Mac or full memory | a smaller model, or `kv_bits = 8` in `[mlx]` |

### On a Mac, `uv run llocalm` cannot find the `llocalm` module

This can happen when the project is in a folder synced with iCloud, such as Desktop or Documents. The files in `.venv` may
end up hidden (the macOS `hidden` flag), and Python ignores hidden `.pth` files, including the one that makes `llocalm`
importable.

The solution is to keep the environment in `.venv.nosync`, which iCloud does not sync, and make `.venv` a link to it. From
the project folder, if `.venv` is a real folder and not a link:

```bash
rm -rf .venv.nosync                  # deletes the previous environment, if any
mv .venv .venv.nosync
chflags -R nohidden .venv.nosync     # removes the "hidden" flag from the files
ln -s .venv.nosync .venv
```

You only need to do it again if you delete `.venv` and recreate it with `uv sync`. Git ignores both `.venv` and
`.venv.nosync`.

## Contributing

Bug reports, fixes and ideas are welcome.

**Reporting a problem.** Open an issue with your system and GPU, the full model name, what you did and what happened, and
the relevant lines of `~/.llocalm/engine.log`. Remove paths and personal data first.

**Proposing a change.** For large changes, please open an issue first so we can discuss them. Then:

1. fork the repo and create a branch;
2. add a test if you fix a bug or change a behavior;
3. check that everything passes:

   ```bash
   uv run pytest
   uv run ruff check .
   cd web && npm install && npm run build
   ```

4. open a pull request explaining what changes, why, and which machine you tested it on.

To work on the UI with hot reload, run `uv run llocalm --no-browser` in one terminal and `cd web && npm run dev` in
another, then open `http://localhost:5173`.

**Conventions:** code, comments, UI and documentation are in English. Few dependencies and simple code. Do not include
model weights, chats, keys or personal configuration files. Changes to `security.py`, `mlx_server.py` or the `/v1` proxy
need a test.

**Where to start:** testing vLLM and llama.cpp on Linux, download progress and cancellation, images in the chat, memory
detection without a GPU.

```text
llocalm/
  config.py      settings
  hardware.py    Apple Silicon / NVIDIA GPU detection
  catalog.py     models and LoRAs on disk
  gguf.py        GGUF metadata reader
  hub.py         Hugging Face variants and downloads
  engines/       MLX, vLLM and llama.cpp processes: start and self-healing
  security.py    Host and Origin checks
  llm.py         OpenAI client, reasoning normalization
  tts.py         text to speech (Libra-TTS)
  store.py       SQLite
  server.py      HTTP API and /v1 proxy
web/             React + Vite
tests/           tests
```

How it works inside is explained in [docs/engines.md](docs/engines.md).

## License

LLocaLM is open source under the [Apache 2.0](LICENSE) license: you may use, modify and redistribute it, including in
commercial products, under its terms. Unless stated otherwise, contributions are accepted under the same license.

The software is provided as is, without warranties. **Models have their own licenses**, sometimes with usage
restrictions: check them on the model's page before using or distributing it.
# LLocalLM
