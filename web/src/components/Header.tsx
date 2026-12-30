import { useState } from "react";
import type { Chat, ChatSettings, EngineStatus, Personality } from "../api";
import Icon from "./Icon";

type Props = {
  chat: Chat | null;
  engine: EngineStatus | null;
  personalities: Personality[];
  personality: Personality | null;
  onPersonality: (id: string | null) => void;
  onSettings: (s: ChatSettings) => void;
  onModels: () => void;
  onMenu: () => void;
};

const STATE_LABEL = { idle: "No model", loading: "Loading…", ready: "", error: "Error" };

export default function Header({ chat, engine, personalities, personality, onPersonality, onSettings, onModels, onMenu }: Props) {
  const [showSettings, setShowSettings] = useState(false);
  const state = engine?.state ?? "idle";

  return (
    <header className="header">
      <button className="icon-btn menu-btn" title="Menu" onClick={onMenu}>
        <Icon name="menu" size={20} />
      </button>
      <div className="header-title">{chat?.title || "New chat"}</div>

      <select
        className="select"
        value={personality?.id ?? ""}
        onChange={(e) => onPersonality(e.target.value || null)}
        title="Chat personality"
      >
        <option value="">Assistant</option>
        {personalities.map((p) => (
          <option key={p.id} value={p.id}>
            {p.name}
          </option>
        ))}
      </select>

      {chat && (
        <div className="popover-anchor">
          <button className="icon-btn" title="Chat settings" onClick={() => setShowSettings((v) => !v)}>
            <Icon name="settings" />
          </button>
          {showSettings && (
            <ChatSettingsForm
              settings={chat.settings}
              onSave={(s) => {
                onSettings(s);
                setShowSettings(false);
              }}
            />
          )}
        </div>
      )}

      <button className={`model-btn state-${state}`} onClick={onModels}>
        <span className="dot" />
        <span className="model-name">{engine?.model?.split("/").pop() || STATE_LABEL[state]}</span>
        {state !== "ready" && engine?.model && <span className="muted">{STATE_LABEL[state]}</span>}
      </button>
    </header>
  );
}

function ChatSettingsForm({ settings, onSave }: { settings: ChatSettings; onSave: (s: ChatSettings) => void }) {
  const [temperature, setTemperature] = useState(settings.temperature?.toString() ?? "");
  const [maxTokens, setMaxTokens] = useState(settings.max_tokens?.toString() ?? "");
  const num = (v: string) => (v.trim() === "" ? null : Number(v));

  return (
    <form
      className="popover"
      onSubmit={(e) => {
        e.preventDefault();
        onSave({ temperature: num(temperature), max_tokens: num(maxTokens) });
      }}
    >
      <label>
        Temperature
        <input type="number" step="0.05" min="0" max="2" placeholder="model default" value={temperature}
          onChange={(e) => setTemperature(e.target.value)} />
      </label>
      <label>
        Max tokens
        <input type="number" min="1" placeholder="automatic" value={maxTokens}
          onChange={(e) => setMaxTokens(e.target.value)} />
      </label>
      <p className="muted small">Empty = the model's recommended values.</p>
      <button className="primary" type="submit">Save</button>
    </form>
  );
}
