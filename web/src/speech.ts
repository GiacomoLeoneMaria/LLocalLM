import { useEffect, useRef, useState } from "react";
import { speak, type VoiceOptions } from "./api";

export const DEFAULT_VOICE: VoiceOptions = { voice: "nina", lang: "en", style: "", pace: "" };

// Only one message is read at a time: starting another stops this one.
let stopCurrent: (() => void) | null = null;

/** Read a text aloud: idle -> loading (synthesis) -> playing -> idle. */
export function useSpeaker() {
  const [state, setState] = useState<"idle" | "loading" | "playing">("idle");
  const [error, setError] = useState<string | null>(null);
  const stopRef = useRef<(() => void) | null>(null);

  useEffect(() => () => stopRef.current?.(), []);

  const play = async (text: string, voice: VoiceOptions, markdown = true) => {
    stopCurrent?.();
    const controller = new AbortController();
    let audio: HTMLAudioElement | null = null;
    let url: string | null = null;
    const stop = () => {
      controller.abort();
      audio?.pause();
      if (url) URL.revokeObjectURL(url);
      if (stopCurrent === stop) stopCurrent = null;
      stopRef.current = null;
      setState("idle");
    };
    stopCurrent = stopRef.current = stop;
    setError(null);
    setState("loading");
    try {
      url = URL.createObjectURL(await speak(text, voice, markdown, controller.signal));
      audio = new Audio(url);
      audio.onended = stop;
      await audio.play();
      setState("playing");
    } catch (e) {
      if (!controller.signal.aborted) setError((e as Error).message);
      stop();
    }
  };

  const toggle = (text: string, voice: VoiceOptions) => (state === "idle" ? play(text, voice) : stopRef.current?.());

  return { state, error, toggle };
}
