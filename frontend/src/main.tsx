import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import {
  ScanFace,
  Layers3,
  ChartNoAxesCombined,
  History as Time,
  Settings2,
  Sun,
  Moon,
  PanelLeft,
  ShieldCheck,
  Waypoints,
  SlidersHorizontal,
} from "lucide-react";
import "@fontsource-variable/manrope";
import "./style.css";
import { useData, Prefs, Health } from "./shared";
import Live from "./Live";
import { Data, Training, Analytics, History, Settings } from "./pages";

const pages = [
  [
    "live",
    "Traduction en direct",
    ScanFace,
    "Reconnaissance de signes marocains à partir de votre caméra ou d’un fichier.",
  ],
  [
    "data",
    "Jeux de données",
    Layers3,
    "Importez, annotez et vérifiez vos échantillons.",
  ],
  [
    "training",
    "Entraînement",
    Waypoints,
    "Gérez vos expériences sur le GPU de votre portable.",
  ],
  [
    "analytics",
    "Analyses",
    ChartNoAxesCombined,
    "Mesures obtenues sur les partitions de test.",
  ],
  ["history", "Historique", Time, "Retrouvez vos traductions sauvegardées."],
  [
    "settings",
    "Paramètres",
    Settings2,
    "Personnalisez votre espace de travail.",
  ],
] as const;
const defaults: Prefs = {
  language: "darija",
  voice: "Kore",
  run: "",
  translator: "",
  overlay: false,
  resolution: 640,
  fps: 15,
  camera: "",
};
function App() {
  const [page, change] = useState("live"),
    [menu, open] = useState(false),
    [dark, theme] = useState(localStorage.theme !== "light");
  const [prefs, pref] = useState<Prefs>(() => ({
    ...defaults,
    ...JSON.parse(localStorage.prefs || "{}"),
  }));
  const { data: health, error } = useData<Health>(
    "health",
    { models: [], gpu: [], speech: false, voices: [], kinds: [] },
    10000,
  );
  function go(id: string) {
    change(id);
    open(false);
    window.scrollTo(0, 0);
  }
  function toggle() {
    theme(!dark);
    localStorage.theme = dark ? "light" : "dark";
  }
  function set(p: Partial<Prefs>) {
    const next = { ...prefs, ...p };
    pref(next);
    localStorage.prefs = JSON.stringify(next);
  }
  const current = pages.find((a) => a[0] === page)!,
    c = { health, prefs, set };
  return (
    <div className={"app " + (dark ? "" : "light")}>
      {menu && <div className="backdrop" onClick={() => open(false)} />}
      <aside className={menu ? "open" : ""}>
        <div className="logo">
          <svg
            viewBox="0 0 42 42"
            fill="none"
            stroke="currentColor"
            strokeWidth="4.6"
            strokeLinecap="round"
          >
            <path d="M5 19v7m8-15v21m8-27v32m8-26v21m8-14v7" />
          </svg>
          DarijaSign <b>AI</b>
        </div>
        <nav>
          <h3>Espace de travail</h3>
          {pages.map(([id, label, Icon], i) => (
            <React.Fragment key={id}>
              {i === 5 && <hr />}
              <button
                aria-current={page === id ? "page" : undefined}
                onClick={() => go(id)}
              >
                <Icon />
                {label}
              </button>
            </React.Fragment>
          ))}
        </nav>
        <footer>
          <ShieldCheck />
          <div>
            <strong>Mode privé</strong>
            <small>Vidéo non conservée</small>
          </div>
        </footer>
      </aside>
      <main>
        <header>
          <button
            aria-label="Menu"
            className="icon menu"
            onClick={() => open(true)}
          >
            <PanelLeft />
          </button>
          <div className="crumb">
            Studio <span>/</span> <strong>{current[1]}</strong>
          </div>
          <div className="right">
            <div className="status">
              <i className={!error ? "ok" : ""} />
              {error ? "Hors ligne" : "Serveur local"}
            </div>
            <button className="icon" aria-label="Thème" onClick={toggle}>
              {dark ? <Sun /> : <Moon />}
            </button>
            <button
              className="icon"
              aria-label="Préférences"
              onClick={() => go("settings")}
            >
              <SlidersHorizontal />
            </button>
          </div>
        </header>
        <div className="content">
          <h1>{current[1]}</h1>
          <p className="subtitle">{current[3]}</p>
          {error && <p role="alert">Connexion à l’API impossible.</p>}
          {page === "live" ? (
            <Live config={c} go={go} />
          ) : page === "data" ? (
            <Data />
          ) : page === "training" ? (
            <Training {...c} />
          ) : page === "analytics" ? (
            <Analytics />
          ) : page === "history" ? (
            <History {...c} />
          ) : (
            <Settings {...c} dark={dark} toggle={toggle} />
          )}
        </div>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
