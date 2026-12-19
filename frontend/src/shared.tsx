import { useEffect, useState } from "react";
import { Download, Volume2 } from "lucide-react";
export const languages = {
  darija: "Darija",
  french: "Français",
  english: "English",
};
export type Lang = keyof typeof languages;
export type Health = {
  speech: boolean;
  voices: string[];
  live: { recognition: boolean; languages: Lang[]; version: string; recognition_scope?: string | null; source_language?: string | null } | null;
};
export type Prefs = {
  language: Lang;
  voice: string;
  overlay: boolean;
  camera: string;
};
export type Config = {
  health: Health;
  prefs: Prefs;
  set: (p: Partial<Prefs>) => void;
};
export async function api<T>(
  path: string,
  body?: unknown,
  method = body ? "POST" : "GET",
): Promise<T> {
  const form = body instanceof FormData;
  const res = await fetch("/api/" + path, {
    method,
    headers: form ? {} : { "Content-Type": "application/json" },
    body: form ? body : JSON.stringify(body),
  });
  if (!res.ok) {
    const error = await res.json().catch(() => ({}));
    throw Error(
      typeof error.detail === "string"
        ? error.detail
        : "Check the submitted data.",
    );
  }
  return res.status === 204
    ? (undefined as T)
    : res.headers.get("content-type")?.startsWith("audio")
      ? ((await res.blob()) as T)
      : res.json();
}
export function save(name: string, data: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([data]));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
export function useData<T>(path: string, initial: T, delay = 0) {
  const [data, setData] = useState(initial);
  const [error, setError] = useState("");
  const refresh = () =>
    api<T>(path)
      .then((d) => {
        setData(d);
        setError("");
      })
      .catch((e) => setError(e.message));
  useEffect(() => {
    refresh();
    if (delay) {
      let id = setInterval(refresh, delay);
      return () => clearInterval(id);
    }
  }, [path, delay]);
  return { data, refresh, error };
}
export function Speech({
  text,
  language,
  voice,
  enabled,
}: {
  text: string;
  language: string;
  voice: string;
  enabled: boolean;
}) {
  const [url, setUrl] = useState(""),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const browserVoice = language === "english" &&
    typeof window !== "undefined" && "speechSynthesis" in window &&
    "SpeechSynthesisUtterance" in window;
  useEffect(
    () => () => {
      if (url) URL.revokeObjectURL(url);
    },
    [url],
  );
  async function play() {
    if (!enabled && browserVoice) {
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = "en-US";
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(utterance);
      return;
    }
    setBusy(true);
    setError("");
    try {
      setUrl(
        URL.createObjectURL(
          await api<Blob>("speech", { text, language, voice }),
        ),
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="speech">
      {url ? (
        <>
          <audio controls autoPlay src={url} />
          <a
            href={url}
            download="darijasign.mp3"
            aria-label="Télécharger le son"
          >
            <Download />
          </a>
        </>
      ) : (
        <button
          disabled={!text.trim() || (!enabled && !browserVoice) || busy}
          onClick={play}
          title={
            enabled
              ? "Send text to ElevenLabs"
              : browserVoice ? "Use the browser voice" : "ElevenLabs key required"
          }
        >
          <Volume2 />
          {busy ? "Synthèse…" : language === "english" ? "Listen" : "Écouter"}
        </button>
      )}
      {error && <small role="alert">{error}</small>}
    </div>
  );
}
export function Language({ prefs, set, health }: Config) {
  const options = health.live?.source_language === "english"
    ? { english: languages.english }
    : languages;
  return (
    <select
      aria-label="Output language"
      value={prefs.language}
      onChange={(e) => set({ language: e.target.value as Lang })}
    >
      {Object.entries(options).map(([k, v]) => (
        <option key={k} value={k}>
          {v}
        </option>
      ))}
    </select>
  );
}
