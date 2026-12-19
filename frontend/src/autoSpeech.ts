import type { Lang } from "./shared";

type Request = { text: string; language: Lang; voice: string; onError: (message: string) => void };
const pending: Request[] = [];
let active = false;
let generation = 0;
let currentAudio: HTMLAudioElement | null = null;
let currentUrl = "";

export function stopAutomaticSpeech() {
  generation++;
  pending.length = 0;
  currentAudio?.pause();
  currentAudio = null;
  if (currentUrl) URL.revokeObjectURL(currentUrl);
  currentUrl = "";
  active = false;
}

async function next() {
  if (active || !pending.length) return;
  active = true;
  const request = pending.shift()!;
  const current = generation;
  try {
    const response = await fetch("/api/speech", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: request.text, language: request.language, voice: request.voice }),
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw Error(typeof detail.detail === "string" ? detail.detail : "Voice playback failed.");
    }
    const blob = await response.blob();
    if (current !== generation) return;
    currentUrl = URL.createObjectURL(blob);
    const audio = new Audio(currentUrl);
    currentAudio = audio;
    await new Promise<void>((resolve, reject) => {
      audio.onended = () => resolve();
      audio.onerror = () => reject(Error("Voice playback failed."));
      audio.play().catch(reject);
    });
  } catch (error) {
    if (current === generation) request.onError(error instanceof Error ? error.message : "Voice playback failed.");
  } finally {
    if (current === generation) {
      if (currentUrl) URL.revokeObjectURL(currentUrl);
      currentUrl = "";
      currentAudio = null;
      active = false;
      void next();
    }
  }
}

export function speakAutomatically(text: string, language: Lang, voice: string, onError: (message: string) => void) {
  if (pending.length >= 3) pending.shift();
  pending.push({ text, language, voice, onError });
  void next();
}
