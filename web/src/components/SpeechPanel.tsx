import { useEffect, useState } from "react";
import { api, speak, type SpeechStatus, type VoiceOptions } from "../api";
import Icon from "./Icon";
import Modal from "./Modal";

type Props = { voice: VoiceOptions; onVoice: (v: VoiceOptions) => void; onClose: () => void };

const LANGUAGES: Record<string, string> = {
  en: "English", it: "Italian", es: "Spanish", fr: "French", de: "German", pt: "Portuguese", ru: "Russian",
  zh: "Chinese", ja: "Japanese", ko: "Korean", ar: "Arabic", hi: "Hindi", pa: "Punjabi", bn: "Bengali",
  ur: "Urdu", id: "Indonesian",
};

const STYLES: Record<string, string> = {
  warm: "Warm", cheerful: "Cheerful", excited: "Excited", sad: "Sad", frightened: "Frightened", calm: "Calm",
  serious: "Serious", wry: "Wry", tender: "Tender", whispering: "Whispering", dramatic: "Dramatic",
  documentary: "Documentary",
};

/** Libra-TTS on its own: write a text, pick the voice, listen and download. The voice is also used in chat. */
export default function SpeechPanel({ voice, onVoice, onClose }: Props) {
  const [status, setStatus] = useState<SpeechStatus | null>(null);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [audio, setAudio] = useState<string | null>(null);

  useEffect(() => {
    api.speechStatus().then(setStatus, (e) => setError(e.message));
  }, []);
  useEffect(() => () => void (audio && URL.revokeObjectURL(audio)), [audio]);

  const generate = async () => {
    setBusy(true);
    setError(null);
    try {
      setAudio(URL.createObjectURL(await speak(text, voice, false)));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
      api.speechStatus().then(setStatus, () => {});
    }
  };

  const set = (patch: Partial<VoiceOptions>) => onVoice({ ...voice, ...patch });

  return (
    <Modal title="Voice" onClose={onClose}>
      <p className="muted small">
        Libra-TTS, running locally. The same settings are used to read chat answers aloud.
        {status?.state === "idle" && " The model is downloaded on first use (about 1 GB)."}
        {status?.backend && ` Backend: ${status.backend}.`}
      </p>
      <div className="form">
        <div className="voice-grid">
          <label>
            Voice
            <select value={voice.voice} onChange={(e) => set({ voice: e.target.value })}>
              {(status?.voices ?? [voice.voice]).map((v) => (
                <option key={v} value={v}>
                  {v[0].toUpperCase() + v.slice(1)}
                </option>
              ))}
            </select>
          </label>
          <label>
            Language
            <select value={voice.lang} onChange={(e) => set({ lang: e.target.value })}>
              <option value="auto">Automatic (Latin script = English)</option>
              {(status?.languages ?? []).map((l) => (
                <option key={l} value={l}>
                  {LANGUAGES[l] ?? l}
                </option>
              ))}
            </select>
          </label>
          <label>
            Style
            <select value={voice.style} onChange={(e) => set({ style: e.target.value })}>
              <option value="">Natural</option>
              {(status?.styles ?? []).map((s) => (
                <option key={s} value={s}>
                  {STYLES[s] ?? s}
                </option>
              ))}
            </select>
          </label>
          <label>
            Pace
            <select value={voice.pace} disabled={!voice.style} onChange={(e) => set({ pace: e.target.value })}>
              <option value="">Normal</option>
              <option value="slow">Slow</option>
              <option value="fast">Fast</option>
            </select>
          </label>
        </div>
        <textarea rows={7} value={text} placeholder="Write the text to read…" onChange={(e) => setText(e.target.value)} autoFocus />
        {error && <div className="error-box">{error}</div>}
        <div className="row end">
          {busy && <span className="muted small shimmer">{status?.state === "ready" ? "Generating audio…" : "Loading model…"}</span>}
          <button className="primary" onClick={generate} disabled={busy || !text.trim()}>
            Generate
          </button>
        </div>
        {audio && (
          <div className="row">
            <audio className="grow" src={audio} controls autoPlay />
            <a className="icon-btn" href={audio} download="voice.wav" title="Download WAV">
              <Icon name="download" />
            </a>
          </div>
        )}
      </div>
    </Modal>
  );
}
