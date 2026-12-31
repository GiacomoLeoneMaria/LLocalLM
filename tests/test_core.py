import json

from llocalm.catalog import scan
from llocalm.config import Settings
from llocalm.engines.llamacpp import LlamaCppEngine
from llocalm.engines.mlx import MlxEngine
from llocalm.engines.vllm import VllmEngine
from llocalm.hardware import Gpu, Hardware
from llocalm.llm import ThinkSplitter, sampling_for
from llocalm.store import Store
from llocalm.tts import speakable


def split(chunks):
    s, out = ThinkSplitter(), []
    for c in chunks:
        out += s.feed(c)
    out += s.flush()
    joined: dict[str, str] = {}
    for kind, text in out:
        joined[kind] = joined.get(kind, "") + text
    return joined


def test_think_tags_split_across_chunks():
    assert split(["<thi", "nk>rea", "son</thi", "nk>Answer <b>x</b>"]) == {
        "reasoning": "reason", "content": "Answer <b>x</b>"}


def test_no_think_tags_is_plain_content():
    assert split(["hello ", "<", "how are you"]) == {"content": "hello <how are you"}


def make_model_dir(root, name, config, template="{{ messages }}"):
    d = root / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(config))
    (d / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    (d / "model.safetensors").write_bytes(b"0" * 1024)
    return d


def test_catalog_detects_formats_and_thinking(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty"))
    make_model_dir(tmp_path, "org/qwen-mlx", {"model_type": "qwen3", "quantization": {"bits": 4}},
                   "{% if enable_thinking %}<think>{% endif %}")
    make_model_dir(tmp_path, "org/llama-awq", {"model_type": "llama", "quantization_config": {"quant_method": "awq"}})
    make_model_dir(tmp_path, "org/base", {"model_type": "gpt2"}, template="")
    adapter = tmp_path / "org/my-lora"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/llama"}))

    models, adapters = scan([str(tmp_path)])
    assert models["org/qwen-mlx"].engines == ["mlx"]
    assert models["org/qwen-mlx"].thinking_toggle
    assert models["org/llama-awq"].engines == ["vllm"]
    assert not models["org/base"].chat
    assert adapters["org/my-lora"].format == "peft"
    assert adapters["org/my-lora"].fits(models["org/llama-awq"])
    assert not adapters["org/my-lora"].fits(models["org/qwen-mlx"])


def vllm_engine(cc=8.9, gpus=2):
    hw = Hardware("vllm", "test", 48, [Gpu("RTX", 24, cc)] * gpus)
    return VllmEngine(Settings(), hw)


def test_vllm_command(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty"))
    make_model_dir(tmp_path, "org/qwen3", {"model_type": "qwen3"}, "enable_thinking <think>")
    lora = tmp_path / "org/lora"
    lora.mkdir(parents=True)
    (lora / "adapter_config.json").write_text("{}")
    models, adapters = scan([str(tmp_path)])
    monkeypatch.setattr("llocalm.engines.vllm.find_executable", lambda _: "vllm")

    eng = vllm_engine()
    model = models["org/qwen3"]
    cmd = eng.command(model, [adapters["org/lora"]], eng.options(model))
    assert cmd[:3] == ["vllm", "serve", model.path]
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "2"
    assert cmd[cmd.index("--reasoning-parser") + 1] == "qwen3"
    assert cmd[cmd.index("--kv-cache-dtype") + 1] == "fp8"
    assert "--enable-lora" in cmd and f"org/lora={lora}" in cmd


def test_vllm_old_gpu_constraints(tmp_path):
    opts = vllm_engine(cc=7.0, gpus=1).options(None)  # type: ignore[arg-type]
    assert opts["dtype"] == "float16" and opts["kv_cache_dtype"] == "auto" and not opts["lora"]


def test_vllm_fix_context_from_kv_estimate():
    eng = vllm_engine()
    opts = eng.options(None)  # type: ignore[arg-type]
    logs = ("INFO non-default args: {'kv_cache_dtype': 'fp8'}\n"
            "ValueError: ... Based on the available memory, the estimated maximum model length is 53200. Try ...")
    assert eng.fix(logs, opts)
    assert opts["max_model_len"] == 52224
    assert opts["kv_cache_dtype"] == "fp8"  # the echoed argument must not trigger the fp8 rule


def test_vllm_fix_oom_then_halve():
    eng = vllm_engine()
    opts = eng.options(None)  # type: ignore[arg-type]
    logs = "torch.OutOfMemoryError: CUDA out of memory."
    assert eng.fix(logs, opts) and opts["enforce_eager"]
    assert eng.fix(logs, opts) and opts["max_model_len"] == 32768
    assert eng.fix("RuntimeError: something unknown", opts) is None


def test_last_error_shows_the_root_cause():
    logs = ("(EngineCore pid=9) ERROR 12-31 10:00:00 [core.py:1100] Traceback (most recent call last):\n"
            "(EngineCore pid=9) ERROR 12-31 10:00:00 [core.py:1100] ValueError: the real cause\n"
            "(APIServer pid=7)     raise RuntimeError(\n"
            "(APIServer pid=7) RuntimeError: Engine core initialization failed. See root cause above. "
            "Failed core proc(s): {}")
    assert VllmEngine._last_error(logs).endswith("ValueError: the real cause")
    assert "initialization failed" in VllmEngine._last_error(logs.splitlines()[-1])  # nothing better to show


def test_mlx_command_uses_one_mlx_adapter(tmp_path):
    from llocalm.catalog import Adapter, Model

    eng = MlxEngine(Settings(), Hardware("mlx", "test", 18))
    model = Model("m", "/m", 1, "mlx-4bit", ["mlx"], 4096, False, False, False, "qwen3", True)
    cmd = eng.command(model, [Adapter("a", "/a", None, "mlx"), Adapter("b", "/b", None, "mlx")], {})
    assert cmd[cmd.index("--adapter-path") + 1] == "/a"
    assert eng.request_fields("a", 0) == {"model": "default_model"}


def test_sampling_prefers_model_config(tmp_path):
    (tmp_path / "generation_config.json").write_text(json.dumps({"temperature": 0.3, "top_p": 0.9}))
    assert sampling_for(str(tmp_path), True, {"temperature": 1.0, "max_tokens": None}) == {
        "temperature": 1.0, "top_p": 0.9}
    assert sampling_for(str(tmp_path / "missing"), True)["temperature"] == 0.6


def test_store_roundtrip(tmp_path):
    s = Store(tmp_path / "db.sqlite")
    p = s.save_personality({"name": "Ada", "prompt": "You are Ada", "roleplay": True})
    chat = s.create_chat(p["id"])
    first = s.add_message(chat["id"], "user", "hello")
    s.add_message(chat["id"], "assistant", "hello!", reasoning="greeting")
    assert [m["role"] for m in s.chat(chat["id"])["messages"]] == ["user", "assistant"]
    s.truncate(chat["id"], first["id"])
    assert s.chat(chat["id"])["messages"] == []
    s.delete_personality(p["id"])
    assert s.chat(chat["id"])["personality_id"] is None


def test_speakable_strips_markdown():
    md = "## Title\nA **test** with a [link](http://x) and `code`.\n```py\nprint(1)\n```\n- item\n| a | b |"
    assert speakable(md) == "Title\nA test with a link and code.\nitem"


def write_gguf(path, meta: dict, extra: bytes = b""):
    """A minimal GGUF v3 header: string/uint32 values plus a token array that must be skipped."""
    import struct

    def string(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    kvs = [string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + string("a") + string("b"),
           string("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, 2) + struct.pack("<ff", 0, 1)]
    for k, v in meta.items():
        kvs.append(string(k) + (struct.pack("<II", 4, v) if isinstance(v, int) else struct.pack("<I", 8) + string(v)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs) + extra)


def test_catalog_finds_gguf_quants_splits_and_mmproj(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty"))
    meta = {"general.architecture": "qwen35", "qwen35.context_length": 262144,
            "tokenizer.chat_template": "{% if enable_thinking %}<think>{% endif %}"}
    repo = tmp_path / "org/Qwen-GGUF"
    write_gguf(repo / "Qwen-Q4_K_M.gguf", meta)
    write_gguf(repo / "Qwen-Q8_0-00001-of-00002.gguf", meta, b"0" * 100)
    (repo / "Qwen-Q8_0-00002-of-00002.gguf").write_bytes(b"0" * 100)
    write_gguf(repo / "mmproj-F16.gguf", {"general.architecture": "clip"})
    write_gguf(tmp_path / "org/base-GGUF/base.gguf", {"general.architecture": "llama", "general.file_type": 7})

    models, _ = scan([str(tmp_path)])
    q4 = models["org/Qwen-GGUF:Q4_K_M"]
    assert q4.engines == ["llamacpp"] and q4.context == 262144 and q4.thinking_toggle
    assert q4.vision and q4.mmproj and q4.mmproj.endswith("mmproj-F16.gguf")
    assert "org/Qwen-GGUF:Q8_0" in models and not any("00002" in m for m in models)
    assert not any("mmproj" in m for m in models)
    base = models["org/base-GGUF:Q8_0"]  # quantization from the header when the name has none
    assert not base.chat
    assert q4.public(18, ["mlx", "llamacpp"])["loadable"] and not q4.public(18, ["mlx"])["loadable"]


def test_llamacpp_command_and_fix(monkeypatch):
    from llocalm.catalog import Model

    monkeypatch.setattr("llocalm.engines.llamacpp.find_executable", lambda *_: "llama-server")
    eng = LlamaCppEngine(Settings(), Hardware("mlx", "test", 18))
    model = Model("org/q:Q4_K_M", "/m/q.gguf", 3, "Q4_K_M", ["llamacpp"], 262144, True, True, True, "qwen35",
                  True, "/m/mmproj.gguf")
    opts = eng.options(model)
    cmd = eng.command(model, [], opts)
    assert cmd[:3] == ["llama-server", "--model", "/m/q.gguf"]
    assert cmd[cmd.index("--ctx-size") + 1] == "32768"
    assert cmd[cmd.index("--mmproj") + 1] == "/m/mmproj.gguf" and "--jinja" in cmd
    assert eng.fix("ggml_metal: failed to allocate buffer", opts) and opts["ctx_size"] == 16384
    assert eng.fix("error: unknown argument", opts) is None


def test_catalog_survives_broken_files(tmp_path, monkeypatch):
    import struct

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty"))
    make_model_dir(tmp_path, "org/good", {"model_type": "llama"})
    make_model_dir(tmp_path, "org/null-text", {"model_type": "x", "text_config": None})
    make_model_dir(tmp_path, "org/bad-quant", {"model_type": "x", "quantization": "4bit"})
    make_model_dir(tmp_path, "org/list", ["not", "a", "dict"])
    (tmp_path / "org/gguf").mkdir()
    (tmp_path / "org/gguf/x.gguf").write_bytes(b"GGUF" + struct.pack("<IQQQ", 3, 0, 1, 2**64 - 1))
    models, _ = scan([str(tmp_path)])
    assert set(models) == {"org/good", "org/null-text"}


def test_only_local_hosts_and_origins():
    from llocalm.security import allowed

    assert allowed("127.0.0.1:4000", None)
    assert allowed("localhost:4000", "http://localhost:4000")
    assert allowed("[::1]:4000", "http://[::1]:4000")
    assert allowed("127.0.0.1:4000", "http://localhost:5173")  # vite dev server
    assert allowed("192.168.1.5:4000", "http://192.168.1.5:4000")
    assert allowed("mac.local:4000", "http://mac.local:4000", ["mac.local"])
    assert not allowed("evil.example:4000", None)  # DNS rebinding
    assert not allowed("evil.example:4000", "http://evil.example:4000")
    assert not allowed("127.0.0.1:4000", "https://evil.example")
    assert not allowed("127.0.0.1:4000", "http://localhost.evil.example")
    assert not allowed("127.0.0.1:4000", "null")
    assert not allowed("", None)


def test_remote_code_is_opt_in_and_adapters_are_filtered(monkeypatch):
    from llocalm.catalog import Adapter, Model

    monkeypatch.setattr("llocalm.engines.vllm.find_executable", lambda _: "vllm")
    model = Model("m", "/m", 1, "bf16", ["mlx", "vllm"], 4096, False, False, False, "qwen3", True)
    peft, mlx = Adapter("p", "/p", None, "peft"), Adapter("x", "/x", None, "mlx")
    for cls, active in ((VllmEngine, [peft]), (MlxEngine, [mlx])):
        eng = cls(Settings(), Hardware("x", "test", 18))
        opts = eng.options(model)
        assert "--trust-remote-code" not in eng.command(model, [], opts)
        assert eng.active_adapters([peft, mlx], opts) == active
        trusting = cls(Settings(trust_remote_code=True), Hardware("x", "test", 18))
        assert "--trust-remote-code" in trusting.command(model, [], opts)
    assert VllmEngine(Settings(), Hardware("x", "t", 1)).active_adapters([peft], {"lora": False}) == []


def test_hub_variants_group_quants_splits_and_mmproj():
    from llocalm.hub import variants

    found = {v.label: v for v in variants([
        ("README.md", 1), ("m-Q4_K_M.gguf", 40), ("mmproj-F32.gguf", 9), ("mmproj-F16.gguf", 5), ("imatrix.gguf", 3),
        ("Q8_0/m-Q8_0-00001-of-00002.gguf", 50), ("Q8_0/m-Q8_0-00002-of-00002.gguf", 30)])}
    assert set(found) == {"Q4_K_M", "Q8_0"}
    assert found["Q4_K_M"].size == 45 and "mmproj-F16.gguf" in found["Q4_K_M"].files
    assert found["Q8_0"].size == 80 and len(found["Q8_0"].files) == 2

    (full,) = variants([("config.json", 1), ("model.safetensors", 10)])
    assert full.id == "full" and full.size == 11 and not full.gguf
    mixed = variants([("model.safetensors", 100), ("a-Q4_0.gguf", 10), ("b-Q4_0.gguf", 20)])
    assert [v.label for v in mixed] == ["a-Q4_0", "b-Q4_0", "Original weights"]


def test_catalog_finds_quants_in_subfolders_and_older_snapshots(tmp_path, monkeypatch):
    import os

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    meta = {"general.architecture": "llama", "tokenizer.chat_template": "x"}
    snapshots = tmp_path / "models--org--m" / "snapshots"
    write_gguf(snapshots / "old/m-Q4_K_M.gguf", meta)
    write_gguf(snapshots / "new/m-Q8_0.gguf", meta)
    write_gguf(snapshots / "new/BF16/m-BF16-00001-of-00001.gguf", meta)
    os.utime(snapshots / "old", (1, 1))
    models, _ = scan([])
    assert set(models) == {"org/m:Q4_K_M", "org/m:Q8_0", "org/m/BF16:BF16"}
