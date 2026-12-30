import { useState } from "react";
import { api, type Personality } from "../api";
import Icon from "./Icon";
import Modal from "./Modal";

type Props = {
  personalities: Personality[];
  current: string | null;
  onUse: (id: string | null) => void;
  onClose: () => void;
  onChange: () => void;
};
type Draft = { id?: string; name: string; prompt: string; roleplay: boolean };

const EMPTY: Draft = { name: "", prompt: "", roleplay: false };

export default function Personalities({ personalities, current, onUse, onClose, onChange }: Props) {
  const [draft, setDraft] = useState<Draft | null>(null);
  const [error, setError] = useState<string | null>(null);

  const save = async () => {
    if (!draft || !draft.name.trim() || !draft.prompt.trim()) return;
    const { id, ...data } = draft;
    try {
      await api.savePersonality(data, id);
    } catch (e) {
      setError((e as Error).message);
      return;
    }
    setError(null);
    setDraft(null);
    onChange();
  };

  const remove = async (p: Personality) => {
    if (!confirm(`Delete "${p.name}"?`)) return;
    await api.deletePersonality(p.id);
    onChange();
  };

  if (draft) {
    return (
      <Modal title={draft.id ? "Edit personality" : "New personality"} onClose={() => setDraft(null)}>
        <div className="form">
          <label>
            Name
            <input value={draft.name} onChange={(e) => setDraft({ ...draft, name: e.target.value })} autoFocus />
          </label>
          <label>
            {draft.roleplay ? "Character sheet (backstory, personality, appearance, way of speaking…)" : "System instructions"}
            <textarea
              rows={10}
              value={draft.prompt}
              placeholder={draft.roleplay ? "Ada is a witty, straight-talking engineer…" : "You are a Python code reviewer. Answer concisely…"}
              onChange={(e) => setDraft({ ...draft, prompt: e.target.value })}
            />
          </label>
          <label className="check">
            <input type="checkbox" checked={draft.roleplay} onChange={(e) => setDraft({ ...draft, roleplay: e.target.checked })} />
            Roleplay character (the model always stays in character)
          </label>
          {error && <div className="error-box">{error}</div>}
          <div className="row end">
            <button onClick={() => setDraft(null)}>Cancel</button>
            <button className="primary" onClick={save} disabled={!draft.name.trim() || !draft.prompt.trim()}>
              Save
            </button>
          </div>
        </div>
      </Modal>
    );
  }

  return (
    <Modal title="Personalities" onClose={onClose}>
      <p className="muted small">
        Instructions the model receives before the conversation. Press <b>Use</b> to apply one to the open chat
        (or the next one), or pick it from the menu at the top. Very small models tend to ignore them.
      </p>
      <div className="persona-list">
        {personalities.map((p) => (
          <div key={p.id} className={`persona ${p.id === current ? "active" : ""}`}>
            <div className="grow">
              <div>
                {p.name} {p.roleplay ? <span className="badge">roleplay</span> : null}
              </div>
              <div className="muted small clamp">{p.prompt}</div>
            </div>
            {p.id === current ? (
              <button onClick={() => onUse(null)}>In use</button>
            ) : (
              <button className="primary" onClick={() => onUse(p.id)}>
                Use
              </button>
            )}
            <button onClick={() => setDraft({ ...p, roleplay: !!p.roleplay })}>Edit</button>
            <button className="icon-btn delete" title="Delete" onClick={() => remove(p)}>
              <Icon name="close" size={14} />
            </button>
          </div>
        ))}
        {personalities.length === 0 && <p className="muted">No personalities.</p>}
      </div>
      <button className="primary" onClick={() => setDraft(EMPTY)}>
        + New personality
      </button>
    </Modal>
  );
}
