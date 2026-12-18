import { useState, useRef, useEffect } from "react";
import {
  Camera,
  Image as Photo,
  Video,
  ScanLine,
  Copy,
  Download,
  Trash2,
  Languages,
  Square,
  Upload,
  Activity,
  Clock3,
  Focus,
  Hand as HandIcon,
} from "lucide-react";
import { api, Config, Language, Speech, save } from "./shared";
import Hand from "./Hand";

type Prediction = {
  status?: string;
  points?: number[][];
  gloss?: string;
  translation?: string;
  confidence?: number;
  latency_ms?: number;
};

const messages: Record<string, string> = {
  untrained: "Reconnaissance indisponible",
  unknown: "Signe inconnu",
  no_sign: "Aucun signe détecté",
  capturing: "En attente d’un signe…",
  need_frames: "Ce signe nécessite une vidéo.",
  recognized: "Signe reconnu",
};

export default function Live({ config }: { config: Config }) {
  const { prefs, health, set } = config;
  const [mode, setMode] = useState(0);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [connecting, setConnecting] = useState(false);
  const [file, setFile] = useState<File>();
  const [preview, setPreview] = useState("");
  const [busy, setBusy] = useState(false);
  const [prediction, predict] = useState<Prediction>({});
  const [signs, setSigns] = useState<string[]>([]);
  const [text, write] = useState("");
  const [fps, setFps] = useState(0);
  const [notice, tell] = useState("");
  const [reset, restart] = useState(0);
  const video = useRef<HTMLVideoElement>(null);
  const request = useRef(0);
  const last = useRef({ word: "", time: 0 });
  const voice = health.voices.includes(prefs.voice)
    ? prefs.voice
    : health.voices[0] || "";
  const ready = health.live?.languages.includes(prefs.language);

  function clear() {
    predict({});
    setSigns([]);
    write("");
    tell("");
    last.current = { word: "", time: 0 };
  }

  function stop() {
    request.current++;
    setStream(null);
    setFps(0);
    setConnecting(false);
  }

  function receive(result: Prediction) {
    predict((previous) =>
      result.status === "capturing" && previous.confidence != null
        ? { ...result, confidence: previous.confidence }
        : result,
    );
    const { gloss, translation } = result;
    if (!gloss || result.status !== "recognized") return;
    const now = Date.now();
    const repeated =
      last.current.word === gloss && now - last.current.time < 2200;
    last.current = { word: gloss, time: now };
    if (repeated) return;
    setSigns((previous) => [...previous.slice(-19), gloss]);
    if (translation) {
      write((previous) =>
        [previous, translation].filter(Boolean).join(" · ").slice(-500),
      );
      tell("");
    } else {
      tell("Traduction indisponible pour ce signe.");
    }
  }

  useEffect(() => {
    return () => {
      request.current++;
    };
  }, []);

  useEffect(() => {
    if (!stream) return;
    const element = video.current!;
    element.srcObject = stream;
    const track = stream.getVideoTracks()[0];
    track.onended = stop;
    return () => {
      track.onended = null;
      stream.getTracks().forEach((item) => item.stop());
      element.srcObject = null;
    };
  }, [stream]);

  async function camera(device = prefs.camera) {
    const id = ++request.current;
    setConnecting(true);
    tell("");
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video: {
          deviceId: device ? { ideal: device } : undefined,
          width: { ideal: 960 },
          frameRate: { ideal: 15 },
        },
        audio: false,
      });
      if (id !== request.current) {
        media.getTracks().forEach((track) => track.stop());
        return;
      }
      setStream(media);
      setConnecting(false);
      const selected = media.getVideoTracks()[0].getSettings().deviceId;
      if (selected) set({ camera: selected });
      navigator.mediaDevices
        .enumerateDevices()
        .then((list) =>
          setDevices(
            list.filter((item) => item.kind === "videoinput" && item.deviceId),
          ),
        )
        .catch(() => setDevices([]));
    } catch {
      if (id === request.current) {
        stop();
        tell("Caméra inaccessible. Vérifiez les permissions du navigateur.");
      }
    }
  }

  useEffect(() => {
    if (!stream) return;
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 384;
    const ctx = canvas.getContext("2d")!;
    const element = video.current!;
    const params = new URLSearchParams({
      language: prefs.language,
      overlay: String(prefs.overlay),
    });
    const scheme = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(
      scheme + "//" + location.host + "/ws/live?" + params,
    );
    let closed = false;
    let timer = 0;
    let prev = performance.now();

    function send() {
      if (closed || ws.readyState !== WebSocket.OPEN) return;
      const size = Math.min(element.videoWidth, element.videoHeight);
      if (!size || element.readyState < 2) {
        timer = window.setTimeout(send, 65);
        return;
      }
      ctx.drawImage(
        element,
        (element.videoWidth - size) / 2,
        (element.videoHeight - size) / 2,
        size,
        size,
        0,
        0,
        384,
        384,
      );
      canvas.toBlob(
        (blob) => {
          if (closed || ws.readyState !== WebSocket.OPEN) return;
          if (blob) ws.send(blob);
          else ws.close();
        },
        "image/jpeg",
        0.85,
      );
    }
    ws.onopen = send;
    ws.onmessage = (event) => {
      if (closed) return;
      receive(JSON.parse(event.data));
      const now = performance.now();
      setFps(Math.round(1000 / (now - prev)));
      prev = now;
      timer = window.setTimeout(send, 1000 / 15);
    };
    ws.onclose = () => {
      if (!closed) {
        stop();
        tell("Flux interrompu. Relancez la caméra.");
      }
    };
    return () => {
      closed = true;
      window.clearTimeout(timer);
      ws.close();
    };
  }, [stream, prefs.language, prefs.overlay, health.live?.version, reset]);

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    if (!file) return;
    let current = true;
    const data = new FormData();
    data.append("file", file);
    data.append("language", prefs.language);
    setBusy(true);
    api<Prediction>("recognize", data)
      .then((result) => {
        if (current) receive(result);
      })
      .catch((error) => {
        if (current) tell(error.message);
      })
      .finally(() => {
        if (current) setBusy(false);
      });
    return () => {
      current = false;
    };
  }, [file, prefs.language, health.live?.version]);

  function resetSession() {
    clear();
    setFile(undefined);
    setPreview("");
    setBusy(false);
    restart((v) => v + 1);
  }

  return (
    <div className="workspace">
      <section className="card capture">
        <div className="bar">
          <div className="tabs">
            {[Camera, Photo, Video].map((Icon, i) => (
              <button
                key={i}
                aria-pressed={mode === i}
                onClick={() => {
                  if (mode === i) return;
                  stop();
                  resetSession();
                  setMode(i);
                }}
              >
                <Icon />
                {["Caméra", "Image", "Vidéo"][i]}
              </button>
            ))}
          </div>
          {mode === 0 && (
            <button
              className="icon"
              title="Afficher les repères"
              aria-label="Afficher les repères"
              aria-pressed={prefs.overlay}
              onClick={() => set({ overlay: !prefs.overlay })}
            >
              <ScanLine />
            </button>
          )}
        </div>
        <div className="screen">
          <div className="badge">
            <i className={stream ? "ok" : ""} />
            {stream
              ? "En direct"
              : mode === 0
                ? "Caméra éteinte"
                : preview
                  ? "Aperçu"
                  : "Import local"}
          </div>
          {[0, 1, 2, 3].map((i) => (
            <i key={i} className={"corner c" + i} />
          ))}
          {mode === 0 && (
            <div className={"feed " + (!stream ? "invisible" : "")}>
              <video muted autoPlay playsInline ref={video} />
              {stream &&
                prefs.overlay &&
                prediction.points?.map(([x, y], i) => (
                  <b
                    key={i}
                    style={{ left: x * 100 + "%", top: y * 100 + "%" }}
                  />
                ))}
            </div>
          )}
          {!stream && !preview && (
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
          {preview &&
            (mode === 1 ? (
              <img src={preview} alt="Image à analyser" />
            ) : (
              <video src={preview} controls />
            ))}
        </div>
        <div className="controls">
          {mode === 0 ? (
            <>
              <button
                className={stream ? "danger" : "primary"}
                onClick={stream || connecting ? stop : () => camera()}
              >
                {stream || connecting ? <Square /> : <Camera />}
                {stream
                  ? "Arrêter"
                  : connecting
                    ? "Annuler"
                    : "Démarrer la caméra"}
              </button>
              {devices.length > 1 && (
                <select
                  aria-label="Choisir la caméra"
                  disabled={connecting}
                  value={prefs.camera}
                  onChange={(e) => {
                    set({ camera: e.target.value });
                    if (stream) camera(e.target.value);
                  }}
                >
                  {devices.map((d, i) => (
                    <option value={d.deviceId} key={d.deviceId}>
                      {d.label || "Caméra " + (i + 1)}
                    </option>
                  ))}
                </select>
              )}
            </>
          ) : (
            <label className="primary file">
              <Upload />
              {busy ? "Analyse…" : "Choisir un fichier"}
              <input
                type="file"
                disabled={busy}
                accept={
                  mode === 1 ? "image/jpeg,image/png,image/webp" : "video/*"
                }
                onChange={(e) => {
                  const next = e.target.files?.[0];
                  if (next) {
                    clear();
                    setFile(next);
                  }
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
          <Language
            {...config}
            set={(changes) => {
              clear();
              set(changes);
            }}
          />
        </div>
        <div className="outputs">
          <h3>
            <HandIcon />
            Signes reconnus
          </h3>
          <div className="tokens" aria-live="polite">
            {signs.length
              ? signs.map((s, i) => <span key={i}>{s}</span>)
              : messages[prediction.status ?? ""] || "En attente d’un signe…"}
          </div>
          {health.live && !ready && (
            <p className="availability">
              {health.live.recognition
                ? "Le modèle de cette langue est indisponible."
                : "Le modèle de signes est indisponible. Seul l’aperçu caméra est actif."}
            </p>
          )}
          <div className="translation">
            <div className="row">
              <h3>
                <label htmlFor="result">Texte traduit</label>
              </h3>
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
            <textarea
              id="result"
              rows={4}
              dir="auto"
              value={text}
              maxLength={500}
              onChange={(e) => write(e.target.value)}
              placeholder={
                ready
                  ? "Votre traduction apparaîtra ici."
                  : "Vous pouvez aussi saisir un texte à écouter."
              }
            />
            <div className="row actions">
              <button
                disabled={!text}
                onClick={() => save("traduction.txt", text)}
              >
                <Download />
                Télécharger
              </button>
              <button
                className="icon"
                aria-label="Effacer"
                title="Effacer"
                onClick={resetSession}
              >
                <Trash2 />
              </button>
            </div>
          </div>
          <div className="voice">
            <div className="row">
              <h3>Voix ElevenLabs</h3>
              <select
                value={voice}
                aria-label="Voix ElevenLabs"
                onChange={(e) => set({ voice: e.target.value })}
              >
                {health.voices.map((v) => (
                  <option key={v}>{v}</option>
                ))}
              </select>
            </div>
            <Speech
              key={JSON.stringify([text, voice, prefs.language])}
              text={text}
              voice={voice}
              language={prefs.language}
              enabled={health.speech}
            />
            <small>
              {health.speech
                ? "Écouter envoie uniquement le texte à ElevenLabs."
                : "Synthèse vocale indisponible · clé ElevenLabs requise."}
            </small>
          </div>
          {notice && <small role="status">{notice}</small>}
        </div>
      </section>
    </div>
  );
}
