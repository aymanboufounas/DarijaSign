import type { Lang } from "./shared";

type Request = { text: string; language: Lang; onError: (message: string) => void };
const pending: Request[] = [];
let active = false;
let generation = 0;

export function canSpeakInBrowser() {
  return typeof window !== "undefined" && "speechSynthesis" in window && "SpeechSynthesisUtterance" in window;
}

export function stopAutomaticSpeech() {
  generation++;
  pending.length = 0;
  active = false;
  if (canSpeakInBrowser()) window.speechSynthesis.cancel();
}

function next() {
  if (active || !pending.length) return;
  const request = pending.shift()!;
  const lang = request.language === "darija" ? "ar-MA" : request.language === "french" ? "fr-FR" : "en-US";
  const prefix = lang.slice(0, 2).toLowerCase();
  const voices = window.speechSynthesis.getVoices();
  const voice = voices.find((v) => v.lang.toLowerCase() === lang.toLowerCase()) ||
    voices.find((v) => v.lang.toLowerCase() === prefix || v.lang.toLowerCase().startsWith(prefix + "-"));
  if (voices.length && !voice) {
    request.onError(`No ${prefix === "ar" ? "Arabic" : prefix === "fr" ? "French" : "English"} browser voice is installed.`);
    next();
    return;
  }
  const utterance = new SpeechSynthesisUtterance(request.text);
  utterance.lang = lang;
  if (voice) utterance.voice = voice;
  const current = generation;
  active = true;
  utterance.onend = () => {
    if (current !== generation) return;
    active = false;
    next();
  };
  utterance.onerror = () => {
    if (current !== generation) return;
    active = false;
    request.onError("Automatic speech could not play. Check the browser voice and sound settings.");
    next();
  };
  try {
    window.speechSynthesis.speak(utterance);
  } catch {
    active = false;
    request.onError("Automatic speech could not play. Check the browser voice and sound settings.");
    next();
  }
}

export function speakAutomatically(text: string, language: Lang, onError: (message: string) => void) {
  if (!canSpeakInBrowser()) {
    onError("Your browser does not support automatic speech.");
    return;
  }
  // Avoid an unbounded backlog if signs arrive faster than a voice can speak.
  if (pending.length >= 3) pending.shift();
  pending.push({ text, language, onError });
  next();
}
