import { useEffect, useRef, useState } from "react";
import { api } from "./shared";

type Sign = { sign_id: string; gloss: string; count: number };
type Catalog = { signs: Sign[] };

export default function PersonalExamples({ stream, autoOpen }: { stream: MediaStream | null; autoOpen: boolean }) {
  const [signs, setSigns] = useState<Sign[]>([]);
  const [loading, setLoading] = useState(true);
  const [signId, setSignId] = useState("");
  const [clip, setClip] = useState<Blob | null>(null);
  const [preview, setPreview] = useState("");
  const [recording, setRecording] = useState(false);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState("");
  const recorder = useRef<MediaRecorder | null>(null);
  const timer = useRef<number | null>(null);
  const details = useRef<HTMLDetailsElement>(null);

  useEffect(() => {
    if (autoOpen && details.current) details.current.open = true;
  }, [autoOpen]);

  useEffect(() => {
    api<Catalog>("examples").then(({ signs }) => {
      setSigns(signs);
      setSignId((current) => current || signs[0]?.sign_id || "");
    }).catch((error) => {
      setMessage(error instanceof Error ? error.message : "Unable to load the ASL signs.");
    }).finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (!clip) {
      setPreview("");
      return;
    }
    const url = URL.createObjectURL(clip);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [clip]);

  useEffect(() => () => {
    if (timer.current != null) window.clearTimeout(timer.current);
    if (recorder.current?.state === "recording") recorder.current.stop();
  }, []);

  function record() {
    if (!stream || !signId || recording || saving) return;
    if (typeof MediaRecorder === "undefined") {
      setMessage("This browser cannot record a compatible video.");
      return;
    }
    const mime = ["video/webm;codecs=vp8", "video/webm", "video/mp4"]
      .find((type) => MediaRecorder.isTypeSupported(type));
    if (!mime) {
      setMessage("This browser cannot record a compatible video.");
      return;
    }
    try {
      const capture = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 750000 });
      const parts: Blob[] = [];
      capture.ondataavailable = (event) => {
        if (event.data.size) parts.push(event.data);
      };
      capture.onstop = () => {
        recorder.current = null;
        setRecording(false);
        const next = new Blob(parts, { type: capture.mimeType });
        if (next.size) {
          setClip(next);
          setMessage("Review the clip, then save or discard it.");
        } else {
          setMessage("No video was recorded. Try again.");
        }
      };
      capture.onerror = () => setMessage("Recording failed. Try again.");
      setClip(null);
      setMessage("Recording for 3.5 seconds. Perform the selected sign once.");
      recorder.current = capture;
      capture.start();
      setRecording(true);
      timer.current = window.setTimeout(() => {
        if (capture.state === "recording") capture.stop();
      }, 3500);
    } catch {
      setMessage("Unable to start recording. Check the camera permissions.");
    }
  }

  async function save() {
    if (!clip || !signId) return;
    setSaving(true);
    setMessage("");
    const data = new FormData();
    data.append("sign_id", signId);
    data.append("file", clip, clip.type.startsWith("video/mp4") ? "sign.mp4" : "sign.webm");
    try {
      const result = await api<{ saved: boolean; count: number }>("examples", data);
      setSigns((previous) => previous.map((sign) => sign.sign_id === signId
        ? { ...sign, count: result.count } : sign));
      setClip(null);
      setMessage(result.saved ? "Saved locally for the next training run." : "This clip was already saved.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Unable to save the clip.");
    } finally {
      setSaving(false);
    }
  }

  const selected = signs.find((sign) => sign.sign_id === signId);
  const total = signs.reduce((count, sign) => count + sign.count, 0);
  return (
    <details className="personal-examples" ref={details}>
      <summary>Record training examples · {total} saved</summary>
      {loading && <p>Loading the available signs…</p>}
      {!loading && !signs.length && <p>The ASL sign list is unavailable. Run <code>pipeline.cmd prepare-asl --accept-research-license</code>, then restart the app with <code>DarijaSign.cmd</code>.</p>}
      {!!signs.length && <>
      <p>Record the same sign several times, with your hands and upper body visible. Try different lighting and positions. Clips stay on this computer and are used only after you run the personal training command.</p>
      <div className="personal-example-controls">
        <select aria-label="Sign to record" value={signId} disabled={recording || saving || !!clip}
          onChange={(event) => setSignId(event.target.value)}>
          {signs.map((sign) => <option key={sign.sign_id} value={sign.sign_id}>{sign.gloss}</option>)}
        </select>
        <span>{selected?.count || 0} saved for this sign</span>
        <button onClick={record} disabled={!stream || recording || saving || !!clip}>
          {recording ? "Recording…" : "Record 3.5 seconds"}
        </button>
      </div>
      {preview && <video className="personal-example-preview" src={preview} controls />}
      {clip && <div className="personal-example-controls">
        <button onClick={save} disabled={saving}>{saving ? "Saving…" : "Save labeled clip"}</button>
        <button onClick={() => { setClip(null); setMessage("Clip discarded."); }} disabled={saving}>Discard</button>
      </div>}
      {!stream && <small>Start the camera above to record examples.</small>}
      </>}
      {message && <small role="status">{message}</small>}
    </details>
  );
}
