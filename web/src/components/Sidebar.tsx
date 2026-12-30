import type { ChatSummary, Status } from "../api";
import Icon from "./Icon";

type Props = {
  chats: ChatSummary[];
  current: string | null;
  status: Status | null;
  onSelect: (id: string | null) => void;
  onDelete: (id: string) => void;
  onPersonalities: () => void;
  onSpeech: () => void;
  open: boolean;
  onClose: () => void;
};

export default function Sidebar({ chats, current, status, onSelect, onDelete, onPersonalities, onSpeech, open, onClose }: Props) {
  return (
    <>
    {open && <div className="sidebar-backdrop" onClick={onClose} />}
    <aside className={`sidebar ${open ? "open" : ""}`}>
      <button className="new-chat" onClick={() => onSelect(null)}>
        <Icon name="plus" size={14} /> New chat
      </button>
      <nav className="chat-list">
        {chats.map((c) => (
          <div key={c.id} className={`chat-item ${c.id === current ? "active" : ""}`} onClick={() => onSelect(c.id)}>
            <span className="chat-title">{c.title || "New chat"}</span>
            <button
              className="icon-btn delete"
              title="Delete chat"
              onClick={(e) => {
                e.stopPropagation();
                if (confirm("Delete this chat?")) onDelete(c.id);
              }}
            >
              <Icon name="close" size={14} />
            </button>
          </div>
        ))}
        {chats.length === 0 && <p className="muted small pad">No chats yet.</p>}
      </nav>
      <div className="sidebar-footer">
        <div className="tools">
          <button className="tool" onClick={onPersonalities}>
            <Icon name="person" size={18} />
            Personalities
          </button>
          <button className="tool" onClick={onSpeech}>
            <Icon name="wave" size={18} />
            Voice
          </button>
        </div>
        <div className="muted small" title={status?.hardware.description}>
          {status ? `${status.hardware.description} · ${status.hardware.engines.join(" + ") || "no engine"}` : "Server offline"}
        </div>
      </div>
    </aside>
    </>
  );
}
