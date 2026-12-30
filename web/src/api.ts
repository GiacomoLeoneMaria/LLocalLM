export type Model = {
  id: string;
  path: string;
  size_gb: number;
  quant: string;
  engines: string[];
  context: number | null;
  thinking: boolean;
  thinking_toggle: boolean;
  vision: boolean;
  chat: boolean;
  fits: boolean;
  loadable: boolean;
};

export type Adapter = { id: string; path: string; base_model: string | null; format: string };

export type Variant = { id: string; label: string; gguf: boolean; size_gb: number; fits: boolean };
export type RepoInfo = { repo: string; free_gb: number; variants: Variant[] };

export type EngineStatus = {
  engine: string;
  state: "idle" | "loading" | "ready" | "error";
  model: string | null;
  thinking: boolean;
  thinking_toggle: boolean;
  adapters: string[];
  context: number | null;
  error: string | null;
  notes: string[];
};

export type Status = {
  hardware: { description: string; memory_gb: number; engine: string | null; engines: string[] };
  engine: EngineStatus | null;
};

export type Message = {
  id: number;
  role: "user" | "assistant";
  content: string;
  reasoning: string;
  model: string;
};

export type ChatSettings = { temperature?: number | null; max_tokens?: number | null };

export type ChatSummary = { id: string; title: string; personality_id: string | null; updated: number };
export type Chat = ChatSummary & { settings: ChatSettings; messages: Message[] };

export type Personality = { id: string; name: string; prompt: string; roleplay: number };

export type SpeechStatus = {
  state: "idle" | "loading" | "ready" | "error";
  error: string | null;
  backend: string | null;
  voices: string[];
  styles: string[];
  languages: string[];
  paces: string[];
};

/** Empty strings mean "default". */
export type VoiceOptions = { voice: string; lang: string; style: string; pace: string };

export type ReplyOptions = { content?: string; thinking: boolean; adapter?: string | null };

export type StreamEvent =
  | { type: "reasoning" | "content" | "error" | "title"; text: string }
  | { type: "done"; message: Message | null };

async function request<T>(path: string, init?: RequestInit & { json?: unknown }): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: init?.json !== undefined ? { "content-type": "application/json" } : undefined,
    body: init?.json !== undefined ? JSON.stringify(init.json) : init?.body,
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(typeof data.detail === "string" ? data.detail : `Error ${res.status}`);
  }
  return res.json();
}

export const api = {
  status: () => request<Status>("/api/status"),
  logs: () => request<{ lines: string[] }>("/api/engine/logs"),
  models: () => request<{ models: Model[]; adapters: Adapter[] }>("/api/models"),
  load: (model: string, adapters: string[]) =>
    request<EngineStatus>("/api/models/load", { method: "POST", json: { model, adapters } }),
  unload: () => request<EngineStatus>("/api/models/unload", { method: "POST" }),
  repo: (repo: string) => request<RepoInfo>(`/api/models/repo?repo=${encodeURIComponent(repo)}`),
  download: (repo: string, variant: string) =>
    request<{ name: string }>("/api/models/download", { method: "POST", json: { repo, variant } }),
  downloads: () => request<Record<string, { state: string; error?: string }>>("/api/downloads"),

  chats: () => request<ChatSummary[]>("/api/chats"),
  chat: (id: string) => request<Chat>(`/api/chats/${id}`),
  createChat: (personality_id: string | null) =>
    request<Chat>("/api/chats", { method: "POST", json: { personality_id } }),
  patchChat: (id: string, patch: Partial<Pick<Chat, "title" | "personality_id" | "settings">>) =>
    request<Chat>(`/api/chats/${id}`, { method: "PATCH", json: patch }),
  deleteChat: (id: string) => request(`/api/chats/${id}`, { method: "DELETE" }),
  truncate: (id: string, messageId: number) =>
    request<Chat>(`/api/chats/${id}/messages/${messageId}`, { method: "DELETE" }),

  personalities: () => request<Personality[]>("/api/personalities"),
  savePersonality: (p: Omit<Personality, "id" | "roleplay"> & { roleplay: boolean }, id?: string) =>
    request<Personality>(id ? `/api/personalities/${id}` : "/api/personalities", {
      method: id ? "PUT" : "POST",
      json: p,
    }),
  deletePersonality: (id: string) => request(`/api/personalities/${id}`, { method: "DELETE" }),

  speechStatus: () => request<SpeechStatus>("/api/tts"),
};

/** Read `text` aloud with Libra-TTS: a WAV blob. `markdown`: strip markup first (chat answers). */
export async function speak(text: string, voice: VoiceOptions, markdown: boolean, signal?: AbortSignal): Promise<Blob> {
  const res = await fetch("/api/tts", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      text,
      markdown,
      voice: voice.voice || null,
      lang: voice.lang || "auto",
      style: voice.style || null,
      pace: (voice.style && voice.pace) || null,
    }),
    signal,
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(typeof data.detail === "string" ? data.detail : `Error ${res.status}`);
  }
  return res.blob();
}

/** POST a reply request and call `onEvent` for every server-sent event until the stream ends. */
export async function streamReply(
  chatId: string,
  options: ReplyOptions,
  onEvent: (e: StreamEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const res = await fetch(`/api/chats/${chatId}/reply`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(options),
    signal,
  });
  if (!res.ok || !res.body) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.detail ?? `Error ${res.status}`);
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    const events = buffer.split("\n\n");
    buffer = events.pop() ?? "";
    for (const raw of events) {
      if (raw.startsWith("data:")) onEvent(JSON.parse(raw.slice(5)));
    }
  }
}
