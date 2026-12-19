import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Moon, Sun, ShieldCheck } from "lucide-react";
import "@fontsource-variable/manrope";
import "./style.css";
import { useData, Prefs, Health, languages } from "./shared";
import Live from "./Live";

function preferences(): Prefs {
  let saved: Partial<Prefs> = {};
  try {
    saved = JSON.parse(localStorage.prefs || "{}") ?? {};
  } catch {
    // Discard malformed preferences left by older versions.
  }
  return {
    language:
      saved.language && Object.hasOwn(languages, saved.language) && !(saved.autoSpeak === undefined && saved.language === "english")
        ? saved.language
        : "darija",
    voice: saved.voice || "",
    overlay: saved.overlay === true,
    camera: saved.camera || "",
    autoSpeak: saved.autoSpeak !== false,
  };
}

function App() {
  const [dark, theme] = useState(localStorage.theme !== "light");
  const [prefs, update] = useState(preferences);
  const { data: health, error } = useData<Health>(
    "health",
    { speech: false, voices: [], live: null },
    8000,
  );
  function set(changes: Partial<Prefs>) {
    const next = { ...prefs, ...changes };
    update(next);
    localStorage.prefs = JSON.stringify(next);
  }
  useEffect(() => {
    if (health.live?.source_language === "english" && prefs.language !== "english" && prefs.language !== "darija") {
      set({ language: "darija" });
    }
  }, [health.live?.source_language]);
  const state = error
    ? "Offline"
    : !health.live
      ? "Connecting…"
      : health.live.languages.includes(prefs.language)
        ? "Ready"
        : health.live.recognition
          ? "Recognition only"
          : "Camera preview";
  return (
    <div className={"app " + (dark ? "" : "light")}>
      <header>
        <div className="logo">
          <svg
            aria-hidden="true"
            viewBox="0 0 42 42"
            fill="none"
            stroke="currentColor"
            strokeWidth="4.6"
            strokeLinecap="round"
          >
            <path d="M5 19v7m8-15v21m8-27v32m8-26v21m8-14v7" />
          </svg>
          Hand2Ear <b>AI</b>
        </div>
        <div className="right">
          <div className="status" role="status">
            <i className={state === "Ready" ? "ok" : ""} />
            {state}
          </div>
          <button
            className="icon"
            aria-label="Change theme"
            onClick={() => {
              theme(!dark);
              localStorage.theme = dark ? "light" : "dark";
            }}
          >
            {dark ? <Sun /> : <Moon />}
          </button>
        </div>
      </header>
      <main className="content">
        <div className="heading">
          <h1>Live sign recognition</h1>
          <span>
            <ShieldCheck /> Video processed locally
          </span>
        </div>
        {error && <p role="alert">Connection to the local server was interrupted.</p>}
        {health.live?.recognition_scope && (
          <p className="recognition-scope" role="status">{health.live.recognition_scope}</p>
        )}
        <Live config={{ health, prefs, set }} />
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
