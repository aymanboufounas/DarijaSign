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
import { speakAutomatically, stopAutomaticSpeech } from "./autoSpeech";

type Prediction = {
  status?: string;
  points?: number[][];
  lines?: number[][][];
  gloss?: string;
  translation?: string;
  translation_status?: string;
  translation_engine?: string;
  confidence?: number;
  latency_ms?: number;
};

const messages: Record<string, string> = {
  untrained: "No trained model available",
  unknown: "Sign not recognized",
  no_sign: "No sign detected",
  capturing: "Waiting for a sign…",
  need_frames: "This model needs a video.",
  recognized: "Sign recognized",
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
  const [translationEngine, setTranslationEngine] = useState("");
  const [reset, restart] = useState(0);
  const video = useRef<HTMLVideoElement>(null);
  const request = useRef(0);
  const last = useRef({ word: "", time: 0 });
  const autoSpeak = useRef(prefs.autoSpeak);
  autoSpeak.current = prefs.autoSpeak;
  const voice = health.voices.includes(prefs.voice)
    ? prefs.voice
    : health.voices[0] || "";
  const ready = health.live?.languages.includes(prefs.language);

  function clear() {
    predict({});
    setSigns([]);
    write("");
    tell("");
    setTranslationEngine("");
    stopAutomaticSpeech();
    last.current = { word: "", time: 0 };
  }

  function stop() {
    request.current++;
    setStream(null);
    setFps(0);
    setConnecting(false);
    stopAutomaticSpeech();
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
      setTranslationEngine(result.translation_engine || "");
      if (autoSpeak.current) speakAutomatically(translation, prefs.language, tell);
    } else {
      tell(result.translation_status === "untrained"
        ? "Train the English-to-Darija model to translate this sign."
        : "Text is unavailable for this sign.");
    }
  }

  useEffect(() => {
    return () => {
      request.current++;
      stopAutomaticSpeech();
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
        tell("Camera unavailable. Check browser permissions.");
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
      const width = element.videoWidth;
      const height = element.videoHeight;
      if (!width || !height || element.readyState < 2) {
        timer = window.setTimeout(send, 65);
        return;
      }
      const scale = 384 / Math.max(width, height);
      const drawWidth = width * scale;
      const drawHeight = height * scale;
      ctx.fillStyle = "black";
      ctx.fillRect(0, 0, 384, 384);
      ctx.drawImage(element, (384 - drawWidth) / 2, (384 - drawHeight) / 2, drawWidth, drawHeight);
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
        tell("Video stream interrupted. Restart the camera.");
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
                {["Camera", "Image", "Video"][i]}
              </button>
            ))}
          </div>
          {mode === 0 && (
            <button
              className="icon"
              title="Show landmarks"
              aria-label="Show landmarks"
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
              ? "Live"
              : mode === 0
                ? "Camera off"
                : preview
                  ? "Preview"
                  : "Local upload"}
          </div>
          {[0, 1, 2, 3].map((i) => (
            <i key={i} className={"corner c" + i} />
          ))}
          {mode === 0 && (
            <div className={"feed " + (!stream ? "invisible" : "")}>
              <video muted autoPlay playsInline ref={video} />
              {stream && prefs.overlay && prediction.lines?.length ? (
                <svg className="landmark-overlay" viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
                  {prediction.lines.map(([start, end], i) => (
                    <line key={i} x1={start[0]} y1={start[1]} x2={end[0]} y2={end[1]} />
                  ))}
                </svg>
              ) : null}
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
                  ? "Keep your hands and upper body in frame"
                  : mode === 1
                    ? "JPEG, PNG or WebP image"
                    : "Video up to 12 seconds"}
              </p>
            </>
          )}
          {preview &&
            (mode === 1 ? (
              <img src={preview} alt="Image to analyze" />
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
                  ? "Stop"
                  : connecting
                    ? "Cancel"
                    : "Start camera"}
              </button>
              {devices.length > 1 && (
                <select
                  aria-label="Choose camera"
                  disabled={connecting}
                  value={prefs.camera}
                  onChange={(e) => {
                    set({ camera: e.target.value });
                    if (stream) camera(e.target.value);
                  }}
                >
                  {devices.map((d, i) => (
                    <option value={d.deviceId} key={d.deviceId}>
                      {d.label || "Camera " + (i + 1)}
                    </option>
                  ))}
                </select>
              )}
            </>
          ) : (
            <label className="primary file">
              <Upload />
              {busy ? "Analyzing…" : "Choose a file"}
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
            % <em>{health.live?.source_language === "english" ? "model score" : "confidence"}</em>
          </span>
        </div>
      </section>
      <section className="card results">
        <div className="bar">
          <h2>
            <Languages />
            {health.live?.source_language === "english" ? "English → Darija" : "Traduction"}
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
            Recognized signs
          </h3>
          <div className="tokens" aria-live="polite">
            {signs.length
              ? signs.map((s, i) => <span key={i}>{s}</span>)
              : messages[prediction.status ?? ""] || "Waiting for a sign…"}
          </div>
          {health.live && !ready && (
            <p className="availability">
              {health.live.recognition
                ? "The model for this language is unavailable."
                : "No sign model is loaded yet. The camera preview is available."}
            </p>
          )}
          <div className="translation">
            <div className="row">
              <h3>
                <label htmlFor="result">{health.live?.source_language === "english"
                  ? (prefs.language === "darija" ? "Darija translation" : "Recognized English")
                  : "Texte traduit"}</label>
              </h3>
              <button
                className="icon"
                aria-label="Copy"
                title="Copy"
                disabled={!text}
                onClick={() =>
                  navigator.clipboard
                    .writeText(text)
                    .then(() => tell("Text copied."))
                    .catch(() => tell("Unable to copy."))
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
                  ? "Recognized text will appear here."
                  : "You can also type text to listen to."
              }
            />
            <div className="row actions">
              <button
                disabled={!text}
                onClick={() => save("traduction.txt", text)}
              >
                <Download />
                Download
              </button>
              <button
                className="icon"
                aria-label="Clear"
                title="Clear"
                onClick={resetSession}
              >
                <Trash2 />
              </button>
            </div>
          </div>
          {health.live?.source_language === "english" && prefs.language === "darija" && (
            <p className="availability" role="status">
              {translationEngine === "five_sign_demo" || (!translationEngine && health.live.darija_engine === "five_sign_demo")
                ? "Five-sign word demo. Train the Keras model for neural translation."
                : "Keras translation is experimental; check the result."}
            </p>
          )}
          <div className="voice">
            <div className="row">
              <h3>Voice</h3>
              {health.speech && (
                <select
                  value={voice}
                  aria-label="ElevenLabs voice"
                  onChange={(e) => set({ voice: e.target.value })}
                >
                  {health.voices.map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              )}
            </div>
            <label className="auto-speech">
              <input type="checkbox" checked={prefs.autoSpeak} onChange={(event) => {
                if (!event.target.checked) stopAutomaticSpeech();
                set({ autoSpeak: event.target.checked });
              }} />
              Speak each recognized translation automatically
            </label>
            <Speech
              key={JSON.stringify([text, voice, prefs.language])}
              text={text}
              voice={voice}
              language={prefs.language}
              enabled={health.speech}
            />
            <small>
              Automatic speech uses an available browser voice; Arabic pronunciation varies by voice.
              {health.speech && " The manual Listen button sends the text to ElevenLabs."}
            </small>
          </div>
          {notice && <small role="status">{notice}</small>}
        </div>
      </section>
    </div>
  );
}
