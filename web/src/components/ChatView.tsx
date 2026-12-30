import { useEffect, useRef, useState } from "react";
import type { Message, Personality, VoiceOptions } from "../api";
import { useSpeaker } from "../speech";
import Icon from "./Icon";
import Markdown from "./Markdown";

export type Pending = { reasoning: string; content: string };

type Props = {
  messages: Message[];
  pending: Pending | null;
  error: string | null;
  personality: Personality | null;
  voice: VoiceOptions;
  onRegenerate?: () => void;
  onEdit?: (m: Message, text: string) => void;
};

export default function ChatView({ messages, pending, error, personality, voice, onRegenerate, onEdit }: Props) {
  const bottom = useRef<HTMLDivElement>(null);
  const scroller = useRef<HTMLDivElement>(null);

  // Follow the stream only while the user is already at the bottom.
  useEffect(() => {
    const el = scroller.current;
    if (el && el.scrollHeight - el.scrollTop - el.clientHeight < 200) bottom.current?.scrollIntoView();
  }, [messages, pending?.content, pending?.reasoning]);

  if (messages.length === 0 && !pending) {
    return (
      <div className="chat-scroll empty">
        <div className="welcome">
          <h1>{personality ? personality.name : "How can I help you?"}</h1>
        </div>
      </div>
    );
  }

  const lastAssistant = [...messages].reverse().find((m) => m.role === "assistant");

  return (
    <div className="chat-scroll" ref={scroller}>
      <div className="messages">
        {messages.map((m) =>
          m.role === "user" ? (
            <UserMessage key={m.id} message={m} onEdit={m.id > 0 ? onEdit : undefined} />
          ) : (
            <AssistantMessage
              key={m.id}
              reasoning={m.reasoning}
              content={m.content}
              model={m.model}
              voice={voice}
              onRegenerate={m === lastAssistant ? onRegenerate : undefined}
            />
          ),
        )}
        {pending && (
          <AssistantMessage reasoning={pending.reasoning} content={pending.content} streaming />
        )}
        {error && <div className="error-box">{error}</div>}
        <div ref={bottom} />
      </div>
    </div>
  );
}

function UserMessage({ message, onEdit }: { message: Message; onEdit?: (m: Message, text: string) => void }) {
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(message.content);

  if (editing) {
    return (
      <div className="msg user">
        <div className="bubble editing">
          <textarea value={text} onChange={(e) => setText(e.target.value)} rows={Math.min(12, text.split("\n").length + 1)} autoFocus />
          <div className="row end">
            <button onClick={() => setEditing(false)}>Cancel</button>
            <button
              className="primary"
              onClick={() => {
                setEditing(false);
                onEdit?.(message, text);
              }}
            >
              Send
            </button>
          </div>
        </div>
      </div>
    );
  }
  return (
    <div className="msg user">
      <div className="bubble">{message.content}</div>
      {onEdit && (
        <div className="msg-actions">
          <button className="icon-btn" title="Edit and resend" onClick={() => setEditing(true)}>
            <Icon name="edit" size={14} />
          </button>
        </div>
      )}
    </div>
  );
}

type AssistantProps = {
  reasoning: string;
  content: string;
  model?: string;
  streaming?: boolean;
  voice?: VoiceOptions;
  onRegenerate?: () => void;
};

function AssistantMessage({ reasoning, content, model, streaming, voice, onRegenerate }: AssistantProps) {
  const speaker = useSpeaker();
  const thinkingNow = streaming && !content;
  const [copied, setCopied] = useState(false);

  return (
    <div className="msg assistant">
      {reasoning && (
        <details className="reasoning" open={thinkingNow || undefined}>
          <summary>
            {thinkingNow ? <span className="shimmer">Thinking…</span> : "Reasoning"}
          </summary>
          <div className="reasoning-text">{reasoning}</div>
        </details>
      )}
      {content ? (
        <Markdown text={content} />
      ) : (
        streaming && !reasoning && <div className="typing"><span /><span /><span /></div>
      )}
      {!streaming && (
        <div className="msg-actions">
          <button
            className="icon-btn"
            title="Copy"
            onClick={() => {
              navigator.clipboard.writeText(content);
              setCopied(true);
              setTimeout(() => setCopied(false), 1200);
            }}
          >
            <Icon name={copied ? "check" : "copy"} size={14} />
          </button>
          {voice && content && (
            <button
              className={`icon-btn ${speaker.state !== "idle" ? "active" : ""}`}
              title={{ idle: "Read aloud", loading: "Preparing audio… (click to cancel)", playing: "Stop reading" }[speaker.state]}
              onClick={() => speaker.toggle(content, voice)}
            >
              <Icon name={speaker.state === "playing" ? "stop" : "speaker"} size={14} />
            </button>
          )}
          {onRegenerate && (
            <button className="icon-btn" title="Regenerate" onClick={onRegenerate}>
              <Icon name="retry" size={14} />
            </button>
          )}
          {speaker.state === "loading" && <span className="muted small shimmer">Preparing audio…</span>}
          {speaker.error && <span className="small danger">{speaker.error}</span>}
          {model && <span className="muted small">{model.split("/").pop()}</span>}
        </div>
      )}
    </div>
  );
}
