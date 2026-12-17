import { useEffect, useState } from "react";
import { Download, Volume2 } from "lucide-react";
export const languages = {
  darija: "Darija",
  french: "Français",
  english: "Anglais",
};
export type Lang = keyof typeof languages;
export type Model = { kind: string; run: string };
export type Health = {
  gpu: {
    name: string;
    used: number | null;
    total: number | null;
    utilization: number | null;
  }[];
  speech: boolean;
  voices: string[];
  models: Model[];
  kinds: string[];
};
export type Prefs = {
  language: Lang;
  voice: string;
  run: string;
  translator: string;
  overlay: boolean;
  resolution: number;
  fps: number;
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
        : "Vérifiez les données saisies.",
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
  useEffect(
    () => () => {
      if (url) URL.revokeObjectURL(url);
    },
    [url],
  );
  async function play() {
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
            download="darijasign.wav"
            aria-label="Télécharger le son"
          >
            <Download />
          </a>
        </>
      ) : (
        <button disabled={!text || !enabled || busy} onClick={play}>
          <Volume2 />
          {busy ? "Synthèse…" : "Écouter"}
        </button>
      )}
      {error && <small role="alert">{error}</small>}
    </div>
  );
}
export function Language({ prefs, set }: Config) {
  return (
    <select
      aria-label="Langue cible"
      value={prefs.language}
      onChange={(e) =>
        set({ language: e.target.value as Lang, translator: "" })
      }
    >
      {Object.entries(languages).map(([k, v]) => (
        <option key={k} value={k}>
          {v}
        </option>
      ))}
    </select>
  );
}
