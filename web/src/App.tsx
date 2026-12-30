import { useCallback, useEffect, useRef, useState } from "react";
import {
  api,
  streamReply,
  type Chat,
  type ChatSummary,
  type Message,
  type Personality,
  type ReplyOptions,
  type Status,
  type VoiceOptions,
} from "./api";
import ChatView, { type Pending } from "./components/ChatView";
import Composer from "./components/Composer";
import Header from "./components/Header";
import ModelPicker from "./components/ModelPicker";
import Personalities from "./components/Personalities";
import Sidebar from "./components/Sidebar";
import SpeechPanel from "./components/SpeechPanel";
import { DEFAULT_VOICE } from "./speech";

function usePersistentState<T>(key: string, initial: T) {
  const [value, setValue] = useState<T>(() => {
    const saved = localStorage.getItem(key);
    return saved === null ? initial : (JSON.parse(saved) as T);
  });
  useEffect(() => localStorage.setItem(key, JSON.stringify(value)), [key, value]);
  return [value, setValue] as const;
}

export default function App() {
  const [status, setStatus] = useState<Status | null>(null);
  const [chats, setChats] = useState<ChatSummary[]>([]);
  const [chat, setChat] = useState<Chat | null>(null);
  const [personalities, setPersonalities] = useState<Personality[]>([]);
  const [draftPersonality, setDraftPersonality] = useState<string | null>(null);
  const [pending, setPending] = useState<Pending | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [panel, setPanel] = useState<"models" | "personalities" | "speech" | null>(null);
  const [thinking, setThinking] = usePersistentState("llocalm.thinking", true);
  const [voice, setVoice] = usePersistentState<VoiceOptions>("llocalm.voice", DEFAULT_VOICE);
  const [chosenAdapter, setAdapter] = useState<string | null>(null); // null: the first one; "": base model
  const abort = useRef<AbortController | null>(null);

  const engine = status?.engine ?? null;
  const ready = engine?.state === "ready";
  // vLLM picks the LoRA per request; MLX applies its only one when the model is loaded.
  const adapters = ready && engine?.engine === "vllm" ? engine.adapters : [];
  const adapter = chosenAdapter === "" || adapters.includes(chosenAdapter ?? "") ? chosenAdapter : (adapters[0] ?? null);
  const replyOptions = { thinking, adapter: (adapters.length && adapter) || null };

  const refreshStatus = useCallback(() => api.status().then(setStatus).catch(() => setStatus(null)), []);
  const refreshChats = useCallback(() => api.chats().then(setChats), []);
  const refreshPersonalities = useCallback(() => api.personalities().then(setPersonalities), []);

  useEffect(() => {
    refreshStatus();
    refreshChats();
    refreshPersonalities();
    const id = location.hash.slice(1);
    if (id) api.chat(id).then(setChat, () => history.replaceState(null, "", "/"));
  }, [refreshStatus, refreshChats, refreshPersonalities]);

  // Keep the open chat in the URL, so a reload stays on it.
  useEffect(() => {
    history.replaceState(null, "", chat ? `#${chat.id}` : "/");
  }, [chat?.id]);

  // Poll faster while a model is loading.
  useEffect(() => {
    const id = setInterval(refreshStatus, engine?.state === "loading" ? 1500 : 8000);
    return () => clearInterval(id);
  }, [engine?.state, refreshStatus]);

  // Open the model picker on first start when nothing is loaded.
  const pickerShown = useRef(false);
  useEffect(() => {
    if (status && !pickerShown.current && status.engine?.state === "idle") {
      pickerShown.current = true;
      setPanel("models");
    }
  }, [status]);

  const openChat = async (id: string | null) => {
    if (pending) return;
    setError(null);
    setChat(id ? await api.chat(id) : null);
  };

  const run = async (chatId: string, options: ReplyOptions) => {
    setError(null);
    setPending({ reasoning: "", content: "" });
    abort.current = new AbortController();
    try {
      await streamReply(
        chatId,
        options,
        (e) => {
          if (e.type === "reasoning" || e.type === "content") {
            const key = e.type;
            setPending((p) => p && { ...p, [key]: p[key] + e.text });
          } else if (e.type === "error") setError(e.text);
          else if (e.type === "title") refreshChats();
        },
        abort.current.signal,
      );
    } catch (e) {
      if ((e as Error).name !== "AbortError") setError((e as Error).message);
    } finally {
      abort.current = null;
      setPending(null);
      setChat(await api.chat(chatId));
      refreshChats();
    }
  };

  const send = async (text: string) => {
    let current = chat;
    if (!current) {
      current = await api.createChat(draftPersonality);
    }
    const optimistic: Message = { id: -1, role: "user", content: text, reasoning: "", model: "" };
    setChat({ ...current, messages: [...current.messages, optimistic] });
    await run(current.id, { content: text, ...replyOptions });
  };

  const regenerate = async () => {
    if (!chat) return;
    const last = chat.messages.at(-1);
    const trimmed = last?.role === "assistant" ? await api.truncate(chat.id, last.id) : chat;
    setChat(trimmed);
    await run(chat.id, replyOptions);
  };

  const edit = async (message: Message, text: string) => {
    if (!chat) return;
    const trimmed = await api.truncate(chat.id, message.id);
    setChat({ ...trimmed, messages: [...trimmed.messages, { ...message, content: text }] });
    await run(chat.id, { content: text, ...replyOptions });
  };

  const deleteChat = async (id: string) => {
    await api.deleteChat(id);
    if (chat?.id === id) setChat(null);
    refreshChats();
  };

  const setPersonality = async (id: string | null) => {
    if (chat) setChat(await api.patchChat(chat.id, { personality_id: id }));
    else setDraftPersonality(id);
  };

  const [sidebarOpen, setSidebarOpen] = useState(false);
  const closeSidebar = () => setSidebarOpen(false);

  const personality = personalities.find((p) => p.id === (chat ? chat.personality_id : draftPersonality));
  const model = engine?.model ?? null;

  return (
    <div className="app">
      <Sidebar
        chats={chats}
        current={chat?.id ?? null}
        status={status}
        onSelect={(id) => {
          closeSidebar();
          openChat(id);
        }}
        onDelete={deleteChat}
        onPersonalities={() => {
          closeSidebar();
          setPanel("personalities");
        }}
        onSpeech={() => {
          closeSidebar();
          setPanel("speech");
        }}
        open={sidebarOpen}
        onClose={closeSidebar}
      />
      <main className="main">
        <Header
          chat={chat}
          engine={engine}
          personalities={personalities}
          personality={personality ?? null}
          onPersonality={setPersonality}
          onSettings={async (settings) => chat && setChat(await api.patchChat(chat.id, { settings }))}
          onModels={() => setPanel("models")}
          onMenu={() => setSidebarOpen(true)}
        />
        <ChatView
          messages={chat?.messages ?? []}
          pending={pending}
          error={error}
          personality={personality ?? null}
          voice={voice}
          onRegenerate={ready && !pending ? regenerate : undefined}
          onEdit={ready && !pending ? edit : undefined}
        />
        <Composer
          ready={ready}
          busy={!!pending}
          modelName={model}
          canToggleThinking={ready && !!engine?.thinking_toggle}
          thinking={thinking}
          onThinking={setThinking}
          adapters={adapters}
          adapter={adapter}
          onAdapter={setAdapter}
          onSend={send}
          onStop={() => abort.current?.abort()}
          onModels={() => setPanel("models")}
        />
      </main>
      {panel === "models" && (
        <ModelPicker status={status} onClose={() => setPanel(null)} onChange={refreshStatus} />
      )}
      {panel === "speech" && <SpeechPanel voice={voice} onVoice={setVoice} onClose={() => setPanel(null)} />}
      {panel === "personalities" && (
        <Personalities
          personalities={personalities}
          current={personality?.id ?? null}
          onUse={setPersonality}
          onClose={() => setPanel(null)}
          onChange={refreshPersonalities}
        />
      )}
    </div>
  );
}

