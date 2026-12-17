import { useEffect, useState, useRef, FormEvent } from "react";
import {
  Download,
  Trash2,
  Cpu,
  Video,
  Square,
  Play,
  Database,
  FileChartColumn,
  BookOpen,
  Pen,
  Check,
} from "lucide-react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  Tooltip,
  XAxis,
  YAxis,
  BarChart,
  Bar,
  CartesianGrid,
  Legend,
} from "recharts";
import {
  api,
  Config,
  Language,
  languages,
  Lang,
  Speech,
  useData,
  save,
} from "./shared";
type Sample = {
  id: number;
  gloss: string;
  signer_id: string;
  sign_id: string;
  reviewed: boolean;
  kind: string;
  arabic: string;
  darija: string;
  english: string;
  french: string;
};
type Dataset = {
  sets: {
    name: string;
    category: string;
    rows: number;
    splits: Record<string, number>;
    classes: Record<string, number>;
  }[];
  samples: Sample[];
};
const empty: Dataset = { sets: [], samples: [] };
function Bars({ values }: { values: Record<string, number> }) {
  if (!Object.keys(values).length) return null;
  return (
    <ResponsiveContainer width="100%" height={184}>
      <BarChart data={Object.entries(values).map(([name, n]) => ({ name, n }))}>
        <XAxis dataKey="name" />
        <YAxis />
        <Tooltip />
        <Bar name="Exemples" dataKey="n" fill="#1cc5b1" radius={5} />
      </BarChart>
    </ResponsiveContainer>
  );
}
function submit(
  f: (data: FormData) => Promise<void>,
  tell: (s: string) => void,
) {
  return async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = e.currentTarget;
    tell("Traitement…");
    try {
      await f(new FormData(form));
      form.reset();
      tell("Enregistré.");
    } catch (err) {
      tell(String(err));
    }
  };
}
export function Data() {
  const { data, refresh, error } = useData("datasets", empty);
  const [message, tell] = useState(""),
    [edit, choose] = useState<Sample>(),
    [file, recorded] = useState<File>(),
    [consent, agree] = useState(false),
    [recording, mark] = useState(false);
  const player = useRef<HTMLVideoElement>(null),
    rec = useRef<MediaRecorder | null>(null),
    media = useRef<MediaStream | null>(null);
  function stop() {
    if (rec.current?.state === "recording") rec.current.stop();
    media.current?.getTracks().forEach((t) => t.stop());
    mark(false);
  }
  useEffect(
    () => () => {
      stop();
    },
    [],
  );
  async function record() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      });
      media.current = stream;
      if (!player.current) {
        stop();
        return;
      }
      player.current.srcObject = stream;
      mark(true);
      const r = new MediaRecorder(stream);
      rec.current = r;
      r.ondataavailable = (e) => {
        if (e.data.size && rec.current === r)
          recorded(
            new File(
              [e.data],
              r.mimeType.includes("mp4") ? "clip.mp4" : "clip.webm",
              { type: r.mimeType },
            ),
          );
      };
      r.start();
      setTimeout(() => {
        if (rec.current === r) stop();
      }, 11000);
    } catch {
      stop();
      tell("Caméra ou enregistrement indisponible.");
    }
  }
  return (
    <>
      <div className="panels">
        <section className="card panel">
          <h2>
            <Database />
            Importer un manifeste
          </h2>
          <p>
            CSV, JSON ou Parquet. Placez les vidéos dans data/raw et confirmez
            les droits pour chaque ligne.
          </p>
          <form
            onSubmit={submit(async (f) => {
              await api("datasets", f);
              refresh();
            }, tell)}
          >
            <label>
              Contenu
              <select name="category">
                <option value="visual">Signes isolés</option>
                <option value="text">Textes multilingues</option>
              </select>
            </label>
            <label>
              Nom du jeu
              <input
                name="name"
                pattern="[a-zA-Z0-9_\-]+"
                required
                placeholder="mosl_v1"
              />
            </label>
            <input
              aria-label="Manifeste"
              type="file"
              name="file"
              accept=".csv,.json,.parquet"
              required
            />
            <button>Valider et importer</button>
          </form>
          {data.sets.map((s) => (
            <details key={s.name}>
              <summary>
                {s.name} · {s.rows} lignes
              </summary>
              <Bars values={s.splits} />
              <Bars values={s.classes} />
            </details>
          ))}
        </section>
        <section className="card panel">
          <h2>
            <Video />
            {edit ? "Modifier l’annotation" : "Ajouter un échantillon"}
          </h2>
          <form
            key={edit?.id ?? 0}
            onSubmit={submit(async (f) => {
              const info = {
                ...Object.fromEntries(f),
                reviewed: f.has("reviewed"),
                consent,
              };
              delete (info as Record<string, unknown>).file;
              if (edit) await api("samples/" + edit.id, info, "PUT");
              else {
                if (file) f.set("file", file);
                f.set("annotation", JSON.stringify(info));
                await api("samples", f);
              }
              agree(false);
              recorded(undefined);
              choose(undefined);
              refresh();
            }, tell)}
          >
            {!edit && (
              <>
                <label className="check">
                  <input
                    type="checkbox"
                    required
                    checked={consent}
                    onChange={(e) => {
                      agree(e.target.checked);
                      if (!e.target.checked) {
                        stop();
                        rec.current = null;
                        recorded(undefined);
                      }
                    }}
                  />
                  Consentement éclairé obtenu pour enregistrer et conserver
                  cette vidéo.
                </label>
                <div className="row">
                  <button
                    type="button"
                    disabled={!consent}
                    onClick={recording ? stop : record}
                  >
                    {recording ? <Square /> : <Video />}
                    {recording ? "Arrêter" : "Filmer"}
                  </button>
                  <input
                    aria-label="Vidéo"
                    disabled={!consent || recording}
                    type="file"
                    name="file"
                    accept="video/*"
                    required={!file}
                    onChange={() => recorded(undefined)}
                  />
                </div>
                <video
                  hidden={!recording}
                  className="w-full"
                  ref={player}
                  muted
                  playsInline
                  autoPlay
                />
                {file && <small>Capture prête · {file.size} octets</small>}
                <div className="fields">
                  <label>
                    Pseudonyme
                    <input name="signer" required />
                  </label>
                  <label>
                    Main
                    <select name="hand">
                      <option value="unknown">Non précisée</option>
                      <option value="left">Gauche</option>
                      <option value="right">Droite</option>
                    </select>
                  </label>
                  <label>
                    Éclairage
                    <input name="lighting" />
                  </label>
                  <label>
                    Décor
                    <input name="background" />
                  </label>
                  <label>
                    Expression faciale
                    <input name="expression" />
                  </label>
                </div>
              </>
            )}
            <div className="fields">
              <label>
                Type
                <select name="kind" defaultValue={edit?.kind}>
                  <option value="isolated">Signe isolé</option>
                  <option value="continuous">Séquence</option>
                </select>
              </label>
              {(
                [
                  "sign_id",
                  "gloss",
                  "arabic",
                  "darija",
                  "french",
                  "english",
                ] as const
              ).map((k, i) => (
                <label key={k}>
                  {
                    ["Code", "Glose", "Arabe", "Darija", "Français", "Anglais"][
                      i
                    ]
                  }
                  <input
                    dir="auto"
                    name={k}
                    required={i < 2}
                    defaultValue={edit?.[k]}
                  />
                </label>
              ))}
            </div>
            <label className="check">
              <input
                name="reviewed"
                type="checkbox"
                defaultChecked={edit?.reviewed}
              />
              Annotation vérifiée par un locuteur de LSM
            </label>
            <button className="primary" disabled={recording}>
              <Check />
              Enregistrer
            </button>
            {edit && (
              <button type="button" onClick={() => choose(undefined)}>
                Annuler
              </button>
            )}
          </form>
        </section>
      </div>
      <p role="status">{message || error}</p>
      <section className="card panel">
        <div className="row">
          <h2>Collection locale · {data.samples.length}</h2>
          <button
            disabled={!data.samples.length}
            onClick={() =>
              save("annotations.json", JSON.stringify(data.samples, null, 2))
            }
          >
            <Download />
            Exporter
          </button>
        </div>
        {[...new Set(data.samples.map((s) => s.signer_id))].map((id) => (
          <details key={id}>
            <summary>{id}</summary>
            {data.samples
              .filter((s) => s.signer_id === id)
              .map((s) => (
                <div className="row wrap" key={s.id}>
                  <video
                    className="w-32"
                    controls
                    preload="none"
                    src={"/api/samples/" + s.id}
                  />
                  <span>
                    {s.gloss} · {s.reviewed ? "Vérifié" : "À vérifier"}
                  </span>
                  <button
                    disabled={recording}
                    onClick={() => {
                      choose(s);
                      window.scrollTo(0, 0);
                    }}
                  >
                    <Pen />
                    Modifier
                  </button>
                  <button
                    aria-label="Supprimer"
                    onClick={() => {
                      if (confirm("Supprimer définitivement cette vidéo ?"))
                        api("samples/" + s.id, undefined, "DELETE")
                          .then(refresh)
                          .catch((e) => tell(String(e)));
                    }}
                  >
                    <Trash2 />
                  </button>
                </div>
              ))}
          </details>
        ))}
      </section>
    </>
  );
}
type Job = {
  run: string;
  status: string;
  resumable: boolean;
  config: Record<string, string | number>;
  progress: Record<string, number>[];
};
export function Training({ health }: Config) {
  const { data } = useData("datasets", empty),
    jobs = useData<Job[]>("jobs", [], 4000);
  const [msg, tell] = useState("");
  const [kind, selectKind] = useState("cnn");
  const compatible = data.sets.filter(
    (s) => s.category === (kind in languages ? "text" : "visual"),
  );
  const gpu = health.gpu.find((g) => g.name.includes("RTX 4060"));
  return (
    <>
      <div className="panels">
        <section className="card panel">
          <h2>Nouvel entraînement</h2>
          <form
            onSubmit={submit(async (f) => {
              await api("jobs", Object.fromEntries(f));
              jobs.refresh();
            }, tell)}
          >
            <label>
              Expérience
              <input name="run" required placeholder="hybrid_v1" />
            </label>
            <div className="fields">
              <label>
                Architecture ou cible
                <select
                  name="kind"
                  value={kind}
                  onChange={(e) => selectKind(e.target.value)}
                >
                  {health.kinds.map((x) => (
                    <option key={x}>{x}</option>
                  ))}
                </select>
              </label>
              <label>
                Jeu de données
                <select required name="dataset">
                  <option value="">Sélectionner</option>
                  {compatible.map((x) => (
                    <option key={x.name}>{x.name}</option>
                  ))}
                </select>
              </label>
              <label>
                Époques
                <input
                  type="number"
                  name="epochs"
                  min="1"
                  max="250"
                  defaultValue="30"
                  required
                />
              </label>
              <label>
                Taille du lot
                <input
                  type="number"
                  name="batch"
                  min="1"
                  max="32"
                  defaultValue="4"
                  required
                />
              </label>
              <label>
                Taux d’apprentissage
                <input
                  type="number"
                  name="rate"
                  step="any"
                  defaultValue="0.001"
                  min="0.000001"
                  max="0.1"
                  required
                />
              </label>
              <label>
                Optimiseur
                <select name="optimizer">
                  <option>adam</option>
                  <option>adamw</option>
                </select>
              </label>
              <label>
                Encodeur NLP
                <select name="encoder">
                  <option value="bi">Bi-LSTM</option>
                  <option value="uni">LSTM</option>
                </select>
              </label>
            </div>
            <button className="primary" disabled={!gpu || !compatible.length}>
              <Play />
              Lancer sur la RTX 4060
            </button>
          </form>
          <p role="status">{msg || jobs.error}</p>
        </section>
        <section className="card panel">
          <h2>
            <Cpu />
            Calcul local
          </h2>
          <strong>{gpu ? gpu.name : "RTX 4060 non détectée"}</strong>
          <p>
            {gpu
              ? (gpu.used ?? "—") +
                " / " +
                (gpu.total ?? "—") +
                " Mio · " +
                (gpu.utilization ?? "—") +
                " % utilisés"
              : "Le lancement est réservé à votre portable. Vérifiez les pilotes avec python -m ai.training.device dans votre environnement local."}
          </p>
          <div className="row">
            <span>Dépenses GPU cloud</span>
            <strong>0 $</strong>
          </div>
          <h3>Modèles terminés</h3>
          {health.models.length ? (
            health.models.map((m) => (
              <a className="row" key={m.run} href={"/api/models/" + m.run}>
                {m.run}
                <Download />
              </a>
            ))
          ) : (
            <p>Aucun fichier à exporter.</p>
          )}
        </section>
      </div>
      {jobs.data.map((j) => (
        <section key={j.run} className="card panel">
          <div className="row">
            <h2>
              {j.run} · {j.status}
            </h2>
            {j.status === "running" ? (
              <button
                onClick={() =>
                  api("jobs/" + j.run, undefined, "DELETE")
                    .then(jobs.refresh)
                    .catch((e) => tell(String(e)))
                }
              >
                Annuler
              </button>
            ) : (
              j.resumable && (
                <button
                  disabled={!gpu}
                  onClick={() =>
                    api("jobs", j.config)
                      .then(jobs.refresh)
                      .catch((e) => tell(String(e)))
                  }
                >
                  Reprendre
                </button>
              )
            )}
          </div>
          <progress max={+j.config.epochs} value={j.progress.length} />
          <ResponsiveContainer height={220} width="100%">
            <LineChart data={j.progress}>
              <CartesianGrid strokeOpacity={0.1} />
              <XAxis dataKey="epoch" />
              <YAxis />
              <Tooltip />
              <Legend />
              {["loss", "val_loss", "accuracy", "val_accuracy"].map((k, i) => (
                <Line
                  key={k}
                  dataKey={k}
                  stroke={["#17cbbb", "#8297ff", "#ffa96b", "#c681ef"][i]}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </section>
      ))}
    </>
  );
}
type Report = {
  run: string;
  kind: string;
  matrix?: number[][];
  labels?: string[];
  report?: Record<string, unknown>;
  [key: string]: unknown;
};
export function Analytics() {
  const { data, error } = useData<Report[]>("metrics", []);
  return (
    <section className="card panel">
      <h2>
        <FileChartColumn />
        Comparaison des modèles
      </h2>
      {!data.length && (
        <p>
          {error ||
            "Aucune évaluation disponible. Exécutez python -m ai.evaluation.report suivi du nom de l’expérience terminée."}
        </p>
      )}
      {data.map((m) => (
        <article key={m.run}>
          <h3>
            {m.run} · {m.kind}
          </h3>
          {Object.entries(m)
            .filter(([, v]) => typeof v === "number")
            .map(([k, v]) => (
              <div className="row" key={k}>
                {k}
                <strong>{Number(v).toFixed(3)}</strong>
              </div>
            ))}
          {m.matrix && (
            <details>
              <summary>Matrice de confusion et résultats par classe</summary>
              <div className="overflow-auto">
                <table>
                  <thead>
                    <tr>
                      <th />{" "}
                      {m.labels?.map((k) => (
                        <th key={k}>{k}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {m.matrix.map((row, i) => (
                      <tr key={i}>
                        <th>{m.labels?.[i]}</th>
                        {row.map((n, j) => (
                          <td key={j}>{n}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
                <pre>{JSON.stringify(m.report, null, 2)}</pre>
              </div>
            </details>
          )}
          <button
            onClick={() => save(m.run + ".json", JSON.stringify(m, null, 2))}
          >
            <Download />
            Rapport
          </button>
        </article>
      ))}
    </section>
  );
}
type Entry = {
  id: number;
  language: Lang;
  content: string;
  voice: string;
  created: string;
};
export function History({ health }: Config) {
  const { data, refresh, error } = useData<Entry[]>("history", []);
  const [q, search] = useState(""),
    [lang, filter] = useState("");
  const rows = data.filter(
    (r) =>
      (!lang || r.language === lang) &&
      r.content.toLowerCase().includes(q.toLowerCase()),
  );
  return (
    <section className="card panel">
      <div className="row wrap">
        <input
          aria-label="Rechercher"
          type="search"
          placeholder="Rechercher…"
          onChange={(e) => search(e.target.value)}
        />
        <select aria-label="Filtrer" onChange={(e) => filter(e.target.value)}>
          <option value="">Toutes les langues</option>
          {Object.entries(languages).map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
        <button
          disabled={!rows.length}
          onClick={() => save("historique.json", JSON.stringify(rows, null, 2))}
        >
          <Download />
          Exporter
        </button>
      </div>
      {!rows.length && (
        <p>{error || "Aucune traduction enregistrée pour cette sélection."}</p>
      )}
      {rows.map((r) => (
        <article key={r.id}>
          <small>
            {new Date(r.created).toLocaleString("fr")} · {languages[r.language]}
          </small>
          <p dir="auto">{r.content}</p>
          <div className="row">
            <Speech
              text={r.content}
              language={r.language}
              voice={r.voice}
              enabled={health.speech}
            />
            <button
              aria-label="Supprimer"
              onClick={() =>
                api("history/" + r.id, undefined, "DELETE")
                  .then(refresh)
                  .catch((e) => alert(e))
              }
            >
              <Trash2 />
            </button>
          </div>
        </article>
      ))}
    </section>
  );
}
export function Settings(c: Config & { dark: boolean; toggle: () => void }) {
  const { health: h, prefs: p, set } = c,
    [devices, list] = useState<MediaDeviceInfo[]>([]);
  useEffect(() => {
    navigator.mediaDevices
      ?.enumerateDevices()
      .then((d) => list(d.filter((x) => x.kind === "videoinput")))
      .catch(() => list([]));
  }, []);
  return (
    <div className="panels">
      <section className="card panel">
        <h2>Reconnaissance et langue</h2>
        <label>
          Caméra
          <select
            value={p.camera}
            onChange={(e) => set({ camera: e.target.value })}
          >
            <option value="">Par défaut</option>
            {devices
              .filter((x) => x.deviceId)
              .map((d, i) => (
                <option key={i} value={d.deviceId}>
                  {d.label || "Caméra " + i}
                </option>
              ))}
          </select>
        </label>
        <div className="fields">
          <label>
            Largeur souhaitée
            <select
              value={p.resolution}
              onChange={(e) => set({ resolution: +e.target.value })}
            >
              {[640, 1280, 1920].map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </label>
          <label>
            FPS maximum
            <select
              value={p.fps}
              onChange={(e) => set({ fps: +e.target.value })}
            >
              {[10, 15, 24, 30].map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </label>
        </div>
        <label>
          Langue cible
          <Language {...c} />
        </label>
        <label>
          Modèle visuel
          <select value={p.run} onChange={(e) => set({ run: e.target.value })}>
            <option value="">Aucun</option>
            {h.models
              .filter((m) => !(m.kind in languages))
              .map((m) => (
                <option key={m.run}>{m.run}</option>
              ))}
          </select>
        </label>
        <label>
          Traducteur
          <select
            value={p.translator}
            onChange={(e) => set({ translator: e.target.value })}
          >
            <option value="">Automatique si unique</option>
            {h.models
              .filter((m) => m.kind === p.language)
              .map((m) => (
                <option key={m.run}>{m.run}</option>
              ))}
          </select>
        </label>
        <label>
          Voix Gemini
          <select
            value={p.voice}
            onChange={(e) => set({ voice: e.target.value })}
          >
            {h.voices.map((v) => (
              <option key={v}>{v}</option>
            ))}
          </select>
        </label>
      </section>
      <section className="card panel">
        <h2>Préférences et confidentialité</h2>
        <label className="check">
          <input type="checkbox" checked={c.dark} onChange={c.toggle} />
          Thème sombre
        </label>
        <label className="check">
          <input
            type="checkbox"
            checked={p.overlay}
            onChange={(e) => set({ overlay: e.target.checked })}
          />
          Afficher les repères sur le flux
        </label>
        <p>
          Les images en direct ne sont pas enregistrées. Seules les traductions
          enregistrées manuellement restent dans l’historique. Les préférences
          restent dans ce navigateur.
        </p>
        <strong>
          {h.speech ? "Synthèse configurée" : "Synthèse non configurée"}
        </strong>
        <p>
          Le bouton Écouter envoie le texte à Gemini TTS. La clé GEMINI_API_KEY
          se configure uniquement sur le serveur.
        </p>
        <a className="flex items-center gap-2" href="/docs">
          <BookOpen />
          Documentation API
        </a>
      </section>
    </div>
  );
}
