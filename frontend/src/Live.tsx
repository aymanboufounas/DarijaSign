import { useState, useRef, useEffect } from "react";
import {
  Camera,
  Image as Photo,
  Video,
  ScanLine,
  Copy,
  Download,
  Trash2,
  Bookmark,
  Languages,
  AudioLines,
  Square,
  SwitchCamera,
  Upload,
  Activity,
  Clock3,
  Focus,
  ArrowRight,
  Box,
  Hand as HandIcon,
} from "lucide-react";
import { api, Config, Language, Speech, save } from "./shared";
import Hand from "./Hand";
type Prediction = {
  status?: string;
  points?: number[][];
  gloss?: string;
  translation?: string;
  translation_status?: string;
  confidence?: number;
  latency_ms?: number;
};
const messages: Record<string, string> = {
  untrained: "Aucun modèle chargé",
  unknown: "Signe inconnu",
  no_sign: "Aucun signe",
  capturing: "Capture en cours",
  need_frames: "16 images requises",
  recognized: "Signe reconnu",
};
export default function Live({
  config,
  go,
}: {
  config: Config;
  go: (s: string) => void;
}) {
  const { prefs: p, set, health } = config;
  const [mode, modeSet] = useState(0),
    [active, start] = useState(false),
    [url, show] = useState(""),
    [busy, wait] = useState(false);
  const [prediction, predict] = useState<Prediction>({}),
    [signs, sign] = useState<string[]>([]),
    [text, write] = useState(""),
    [fps, rate] = useState(0),
    [notice, tell] = useState("");
  const video = useRef<HTMLVideoElement>(null),
    socket = useRef<WebSocket | null>(null),
    stream = useRef<MediaStream | null>(null),
    timer = useRef<number>(0),
    version = useRef(0);
  const last = useRef({ word: "", time: 0 });
  function stop() {
    version.current++;
    window.clearTimeout(timer.current);
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
    socket.current?.close();
    socket.current = null;
    start(false);
    rate(0);
    wait(false);
  }
  function clear() {
    predict({});
    sign([]);
    write("");
    tell("");
    last.current = { word: "", time: 0 };
  }
  useEffect(() => {
    clear();
    return stop;
  }, [p.language, p.translator, p.run, p.overlay, mode]);
  useEffect(
    () => () => {
      if (url) URL.revokeObjectURL(url);
    },
    [url],
  );
  function receive(r: Prediction) {
    predict(r);
    if (
      r.gloss &&
      (r.gloss !== last.current.word || Date.now() - last.current.time > 2200)
    ) {
      last.current = { word: r.gloss, time: Date.now() };
      sign((a) => [...a.slice(-19), r.gloss!]);
      if (r.translation)
        write((a) => [a, r.translation].filter(Boolean).join(" · "));
      else tell("Traduction indisponible pour ce signe.");
    }
  }
  async function camera() {
    const id = ++version.current;
    wait(true);
    tell("");
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video: {
          deviceId: p.camera ? { exact: p.camera } : undefined,
          width: { ideal: p.resolution },
          frameRate: { ideal: p.fps },
        },
        audio: false,
      });
      if (id !== version.current) {
        media.getTracks().forEach((t) => t.stop());
        return;
      }
      stream.current = media;
      start(true);
      const el = video.current!;
      el.srcObject = media;
      await el.play();
      if (id !== version.current) return;
      const ws = new WebSocket(
        (location.protocol === "https:" ? "wss://" : "ws://") +
          location.host +
          "/ws/live?" +
          new URLSearchParams({
            run: p.run,
            translator: p.translator,
            language: p.language,
            overlay: String(p.overlay),
          }),
      );
      socket.current = ws;
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 384;
      const ctx = canvas.getContext("2d")!;
      function send() {
        if (ws.readyState !== 1) return;
        const size = Math.min(el.videoWidth, el.videoHeight);
        ctx.drawImage(
          el,
          (el.videoWidth - size) / 2,
          (el.videoHeight - size) / 2,
          size,
          size,
          0,
          0,
          384,
          384,
        );
        canvas.toBlob(
          (b) => {
            if (b && ws.readyState === 1) ws.send(b);
          },
          "image/jpeg",
          0.85,
        );
      }
      let prev = performance.now();
      ws.onopen = () => {
        wait(false);
        send();
      };
      ws.onmessage = (e) => {
        if (id !== version.current) return;
        receive(JSON.parse(e.data));
        const now = performance.now();
        rate(Math.round(1000 / (now - prev)));
        prev = now;
        timer.current = window.setTimeout(send, 1000 / p.fps);
      };
      ws.onclose = () => {
        if (id === version.current) {
          stop();
          tell("Flux interrompu. Vérifiez le modèle ou la connexion.");
        }
      };
    } catch {
      if (id === version.current) {
        stop();
        tell(
          "Caméra inaccessible. Vérifiez les permissions et la connexion sécurisée.",
        );
      }
    }
  }
  async function upload(file: File) {
    clear();
    show(URL.createObjectURL(file));
    wait(true);
    const id = version.current,
      f = new FormData();
    f.append("file", file);
    f.append("run", p.run);
    f.append("language", p.language);
    f.append("translator", p.translator);
    try {
      const r = await api<Prediction>("recognize", f);
      if (id === version.current) receive(r);
    } catch (e) {
      tell(String(e));
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <div className="workspace">
        <section className="card capture">
          <div className="bar">
            <div className="tabs">
              {[Camera, Photo, Video].map((Icon, i) => (
                <button
                  key={i}
                  aria-pressed={mode === i}
                  onClick={() => {
                    if (mode !== i) {
                      stop();
                      show("");
                      modeSet(i);
                    }
                  }}
                >
                  <Icon />
                  {["Caméra", "Image", "Vidéo"][i]}
                </button>
              ))}
            </div>
            <button
              className="icon"
              title="Afficher les repères"
              aria-label="Afficher les repères"
              aria-pressed={p.overlay}
              disabled={mode !== 0}
              onClick={() => set({ overlay: !p.overlay })}
            >
              <ScanLine />
            </button>
          </div>
          <div className="screen">
            <div className="badge">
              <i className={active ? "ok" : ""} />
              {active
                ? "En direct"
                : mode === 0
                  ? "Caméra éteinte"
                  : url
                    ? "Aperçu"
                    : "Import local"}
            </div>
            {[0, 1, 2, 3].map((i) => (
              <i key={i} className={"corner c" + i} />
            ))}
            {mode === 0 && (
              <div className={"feed " + (!active ? "invisible" : "")}>
                <video muted playsInline ref={video} />
                {p.overlay &&
                  active &&
                  prediction.points?.map(([x, y], i) => (
                    <b
                      key={i}
                      style={{ left: x * 100 + "%", top: y * 100 + "%" }}
                    />
                  ))}
              </div>
            )}
            {!active && !url && (
              <>
                <Hand />
                <p>
                  {mode === 0
                    ? "Cadrez vos mains et le haut du corps"
                    : mode === 1
                      ? "Image JPEG, PNG ou WebP"
                      : "Vidéo de 12 secondes maximum"}
                </p>
              </>
            )}
            {url &&
              (mode === 1 ? (
                <img src={url} alt="Image à analyser" />
              ) : (
                <video src={url} controls />
              ))}
          </div>
          <div className="controls">
            {mode === 0 ? (
              <>
                <button
                  className={active ? "danger" : "primary"}
                  disabled={busy && !active}
                  onClick={active ? stop : camera}
                >
                  {active ? <Square /> : <Camera />}
                  {active
                    ? "Arrêter"
                    : busy
                      ? "Connexion…"
                      : "Démarrer la caméra"}
                </button>
                <button
                  className="icon"
                  title="Réglages caméra"
                  aria-label="Réglages caméra"
                  onClick={() => go("settings")}
                >
                  <SwitchCamera />
                </button>
              </>
            ) : (
              <label className="primary file">
                <Upload />
                {busy ? "Analyse…" : "Choisir un fichier"}
                <input
                  type="file"
                  disabled={busy}
                  accept={mode === 1 ? "image/*" : "video/*"}
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) upload(f);
                    e.target.value = "";
                  }}
                />
              </label>
            )}
          </div>
          <div className="stats">
            <span>
              <Activity />
              {fps || "—"} FPS
            </span>
            <span>
              <Clock3 />
              {prediction.latency_ms ?? "—"} ms
            </span>
            <span>
              <Focus />
              {prediction.confidence != null
                ? Math.round(prediction.confidence * 100)
                : "—"}{" "}
              % <em>confiance</em>
            </span>
          </div>
        </section>
        <section className="card results">
          <div className="bar">
            <h2>
              <Languages />
              Traduction
            </h2>
            <Language {...config} />
          </div>
          <div className="outputs">
            <h3>
              <HandIcon />
              Signes reconnus
            </h3>
            <div className="tokens">
              {signs.length
                ? signs.map((s, i) => <span key={i}>{s}</span>)
                : messages[prediction.status ?? ""] || "En attente d’un signe…"}
            </div>
            <div className="translation">
              <div className="row">
                <h3>Texte traduit</h3>
                <button
                  className="icon"
                  aria-label="Copier"
                  title="Copier"
                  disabled={!text}
                  onClick={() =>
                    navigator.clipboard
                      .writeText(text)
                      .then(() => tell("Texte copié."))
                      .catch(() => tell("Copie impossible."))
                  }
                >
                  <Copy />
                </button>
              </div>
              <p dir="auto" aria-live="polite" className={text ? "filled" : ""}>
                {text || "Votre traduction apparaîtra ici."}
              </p>
              <div className="row">
                <Speech
                  key={text + p.voice}
                  text={text}
                  voice={p.voice}
                  language={p.language}
                  enabled={health.speech}
                />
                <AudioLines className="waves" />
              </div>
            </div>
            <div className="row actions">
              <button
                disabled={!text}
                onClick={() =>
                  api("history", { text, language: p.language, voice: p.voice })
                    .then(() => tell("Traduction enregistrée."))
                    .catch((e) => tell(String(e)))
                }
              >
                <Bookmark />
                Enregistrer
              </button>
              <button
                className="icon"
                disabled={!text}
                aria-label="Télécharger"
                title="Télécharger"
                onClick={() => save("traduction.txt", text)}
              >
                <Download />
              </button>
              <button
                className="icon"
                aria-label="Effacer"
                title="Effacer"
                onClick={clear}
              >
                <Trash2 />
              </button>
            </div>
            {notice && <small role="status">{notice}</small>}
          </div>
        </section>
      </div>
      <div className="info">
        <div className="symbol">
          <Box />
        </div>
        <div>
          <strong>{p.run || "Aucun modèle de reconnaissance actif"}</strong>
          <p>
            {p.run
              ? "Les signes sont traduits séparément, dans l’ordre de capture."
              : health.models.length
                ? "Choisissez un modèle local pour commencer."
                : "Préparez un jeu de données et entraînez votre premier modèle sur la RTX 4060."}
          </p>
        </div>
        <button
          onClick={() => go(health.models.length ? "settings" : "training")}
        >
          {health.models.length ? "Modèles" : "Entraînement"}
          <ArrowRight />
        </button>
      </div>
    </>
  );
}
