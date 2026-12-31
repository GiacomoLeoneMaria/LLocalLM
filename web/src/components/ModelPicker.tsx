import { useCallback, useEffect, useState } from "react";
import { api, type Adapter, type Model, type RepoInfo, type Status, type Variant } from "../api";
import Modal from "./Modal";

type Props = { status: Status | null; onClose: () => void; onChange: () => void };

export default function ModelPicker({ status, onClose, onChange }: Props) {
  const [models, setModels] = useState<Model[]>([]);
  const [adapters, setAdapters] = useState<Adapter[]>([]);
  const [chosenAdapters, setChosenAdapters] = useState<string[]>([]);
  const [logs, setLogs] = useState<string[]>([]);
  const [repo, setRepo] = useState("");
  const [found, setFound] = useState<RepoInfo | null>(null);
  const [searching, setSearching] = useState(false);
  const [hubError, setHubError] = useState<string | null>(null);
  const [downloads, setDownloads] = useState<Record<string, { state: string; error?: string }>>({});
  const [error, setError] = useState<string | null>(null);

  const engine = status?.engine ?? null;
  const engineName = status?.hardware.engine ?? null;
  const loading = engine?.state === "loading";
  const downloading = Object.values(downloads).some((d) => d.state === "downloading");

  const refresh = useCallback(() => {
    api.models().then(({ models, adapters }) => {
      setModels(models);
      setAdapters(adapters.filter((a) => (engineName === "mlx" ? a.format === "mlx" : a.format === "peft")));
    });
  }, [engineName]);

  useEffect(refresh, [refresh]);

  useEffect(() => {
    if (!loading && engine?.state !== "error") return;
    const tick = () => api.logs().then((r) => setLogs(r.lines.slice(-8)));
    tick();
    const id = setInterval(tick, 1500);
    return () => clearInterval(id);
  }, [loading, engine?.state]);

  useEffect(() => {
    if (!downloading) return;
    const id = setInterval(async () => {
      const d = await api.downloads();
      setDownloads(d);
      if (!Object.values(d).some((x) => x.state === "downloading")) refresh();
    }, 2000);
    return () => clearInterval(id);
  }, [downloading, refresh]);

  const load = async (id: string) => {
    setError(null);
    try {
      await api.load(id, chosenAdapters);
      onChange();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const search = async () => {
    const name = repo.trim();
    if (!name || searching) return;
    setHubError(null);
    setFound(null);
    setSearching(true);
    try {
      setFound(await api.repo(name));
    } catch (e) {
      setHubError((e as Error).message);
    } finally {
      setSearching(false);
    }
  };

  const download = async (variant: Variant) => {
    if (!found) return;
    setHubError(null);
    try {
      const { name } = await api.download(found.repo, variant.id);
      setDownloads((d) => ({ ...d, [name]: { state: "downloading" } }));
    } catch (e) {
      setHubError((e as Error).message);
    }
  };

  const toggleAdapter = (id: string) =>
    setChosenAdapters((cur) =>
      cur.includes(id) ? cur.filter((a) => a !== id) : engineName === "mlx" ? [id] : [...cur, id],
    );

  const usable = models.filter((m) => m.loadable);
  const others = models.filter((m) => !m.loadable);

  return (
    <Modal title="Models" onClose={onClose} wide>
      <p className="muted small">
        {status?.hardware.description} · engine <b>{status?.hardware.engines.join(" + ") || "none"}</b>
      </p>

      {engine && engine.state !== "idle" && (
        <div className={`engine-box state-${engine.state}`}>
          <div className="row between">
            <span>
              <span className="dot" /> {engine.model}{" "}
              <span className="muted">
                {engine.state === "loading" ? "loading…" : engine.state === "ready" ? `· context ${engine.context ?? "?"} tokens` : ""}
              </span>
            </span>
            {engine.state !== "loading" && (
              <button onClick={() => api.unload().then(onChange)}>Unload</button>
            )}
          </div>
          {engine.notes.map((n) => (
            <div key={n} className="note">↳ {n}</div>
          ))}
          {engine.error && <div className="error-box">{engine.error}</div>}
          {(loading || engine.state === "error") && logs.length > 0 && <pre className="logs">{logs.join("\n")}</pre>}
        </div>
      )}
      {error && <div className="error-box">{error}</div>}

      <div className="model-list">
        {usable.map((m) => (
          <ModelRow key={m.id} m={m} active={engine?.model === m.id && engine.state !== "error"} disabled={loading} onLoad={load} />
        ))}
        {usable.length === 0 && (
          <p className="muted">
            No usable model found. Download one below
            {engineName === "mlx" ? " (on a Mac look for mlx-community repos, e.g. mlx-community/Qwen3-8B-4bit)" : ""}, or
            add your folders in <code>~/.llocalm/config.toml</code>.
          </p>
        )}
      </div>

      {adapters.length > 0 && (
        <>
          <h3>LoRA {engineName === "mlx" && <span className="muted small">(MLX: only one, applied on load)</span>}</h3>
          <div className="adapter-list">
            {adapters.map((a) => (
              <label key={a.id} className="adapter">
                <input type="checkbox" checked={chosenAdapters.includes(a.id)} onChange={() => toggleAdapter(a.id)} />
                <span>{a.id}</span>
                <span className="muted small">{a.base_model ? `base: ${a.base_model}` : ""}</span>
              </label>
            ))}
          </div>
        </>
      )}

      <h3>Download from Hugging Face</h3>
      <div className="row">
        <input
          className="grow"
          placeholder={engineName === "mlx" ? "mlx-community/Qwen3-8B-4bit" : "Qwen/Qwen3-8B-AWQ"}
          value={repo}
          onChange={(e) => setRepo(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && search()}
        />
        <button className="primary" onClick={search} disabled={!repo.trim() || searching}>
          {searching ? "Searching…" : "Search"}
        </button>
      </div>
      {hubError && <div className="error-box">{hubError}</div>}
      {found && (
        <>
          <p className="muted small">
            {found.repo} · {found.free_gb} GB free on disk
          </p>
          <div className="model-list">
            {found.variants.map((v) => (
              <div key={v.id} className="model-row">
                <div className="grow">
                  <div className="model-id">{v.label}</div>
                  <div className="badges">
                    <span className="badge">{formatSize(v.size_gb)}</span>
                    {v.gguf && <span className="badge">GGUF</span>}
                    {!v.fits && <span className="badge warn">may not fit in memory</span>}
                    {v.gguf && !status?.hardware.engines.includes("llamacpp") && (
                      <span className="badge warn">requires llama.cpp</span>
                    )}
                    {v.size_gb >= found.free_gb && <span className="badge warn">not enough disk space</span>}
                  </div>
                </div>
                <button
                  className="primary"
                  disabled={v.size_gb >= found.free_gb || downloads[`${found.repo} (${v.label})`]?.state === "downloading"}
                  onClick={() => download(v)}
                >
                  Download
                </button>
              </div>
            ))}
          </div>
        </>
      )}
      {Object.entries(downloads).map(([name, d]) => (
        <div key={name} className="small">
          {name}: {d.state === "downloading" ? "downloading…" : d.state === "done" ? "done ✓" : `error: ${d.error}`}
        </div>
      ))}

      {others.length > 0 && (
        <details className="others">
          <summary className="muted small">Not usable on this machine ({others.length})</summary>
          {others.map((m) => (
            <div key={m.id} className="small muted">
              {m.id} — {!m.chat ? "not a chat model (no chat template)" : m.engines.includes("llamacpp") ? "requires llama.cpp: install llama-server (see the README) and restart LLocaLM" : `requires ${m.engines.join("/")} (${m.quant})`}
            </div>
          ))}
        </details>
      )}
    </Modal>
  );
}

const formatSize = (gb: number) => (gb < 1 ? `${Math.max(1, Math.round(gb * 1024))} MB` : `${gb.toFixed(1)} GB`);

function ModelRow({ m, active, disabled, onLoad }: { m: Model; active: boolean; disabled: boolean; onLoad: (id: string) => void }) {
  return (
    <div className={`model-row ${active ? "active" : ""}`}>
      <div className="grow">
        <div className="model-id">{m.id}</div>
        <div className="badges">
          <span className="badge">{m.size_gb} GB</span>
          <span className="badge">{m.quant}</span>
          {m.context && <span className="badge">{Math.round(m.context / 1024)}k ctx</span>}
          {m.thinking && <span className="badge accent">thinking{m.thinking_toggle ? " on/off" : ""}</span>}
          {m.vision && <span className="badge">vision</span>}
          {!m.fits && <span className="badge warn">may not fit in memory</span>}
        </div>
      </div>
      {active ? <span className="muted">active</span> : <button className="primary" disabled={disabled} onClick={() => onLoad(m.id)}>Load</button>}
    </div>
  );
}
