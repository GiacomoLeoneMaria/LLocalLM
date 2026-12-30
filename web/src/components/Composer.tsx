import { useState, type KeyboardEvent } from "react";
import Icon from "./Icon";

type Props = {
  ready: boolean;
  busy: boolean;
  modelName: string | null;
  canToggleThinking: boolean;
  thinking: boolean;
  onThinking: (v: boolean) => void;
  adapters: string[];
  adapter: string | null;
  onAdapter: (id: string) => void;
  onSend: (text: string) => void;
  onStop: () => void;
  onModels: () => void;
};

export default function Composer(p: Props) {
  const [text, setText] = useState("");

  const submit = () => {
    const value = text.trim();
    if (!value || !p.ready || p.busy) return;
    setText("");
    p.onSend(value);
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <div className="composer-wrap">
      <div className="composer">
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKey}
          placeholder={p.ready ? "Write a message…" : "Load a model to get started"}
          rows={Math.min(10, Math.max(1, text.split("\n").length))}
          autoFocus
        />
        <div className="composer-bar">
          <div className="toggles">
            {p.canToggleThinking && (
              <button
                className={`chip ${p.thinking ? "on" : ""}`}
                onClick={() => p.onThinking(!p.thinking)}
                title="The model reasons before answering"
              >
                Thinking
              </button>
            )}
            {p.adapters.length > 0 && (
              <select className="select" value={p.adapter ?? ""} onChange={(e) => p.onAdapter(e.target.value)} title="LoRA adapter">
                <option value="">Base model</option>
                {p.adapters.map((a) => (
                  <option key={a} value={a}>
                    {a}
                  </option>
                ))}
              </select>
            )}
          </div>
          {!p.ready && (
            <button className="link-btn" onClick={p.onModels}>
              Choose model
            </button>
          )}
          {p.busy ? (
            <button className="send stop" onClick={p.onStop} title="Stop">
              <Icon name="stop" size={14} />
            </button>
          ) : (
            <button className="send" onClick={submit} disabled={!p.ready || !text.trim()} title="Send (Enter)">
              <Icon name="up" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
