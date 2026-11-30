"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { CheckCircle2, Circle, FileVideo, Square, Upload as UploadIcon, Video } from "lucide-react";
import { useAuth } from "@/components/AuthProvider";
import { SignInGate } from "@/components/SignInGate";
import { MAX_BYTES, MAX_SECONDS, api, type Word } from "@/lib/api";
import { openCamera, useVideoShape } from "@/lib/camera";
import { RECOGNITION_URL } from "@/lib/config";
import { useI18n } from "@/lib/i18n";

const NEW_WORD = "__new__";


type Stage = { kind: "idle" } | { kind: "uploading"; percent: number } | { kind: "saving" } | { kind: "done" } | { kind: "error"; message: string };

/** "How are you" -> "how_are_you": the Latin name a new word is filed under for training. */
const toLabel = (english: string) =>
  english.toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").replace(/^(\d)/, "w_$1").slice(0, 40);

export default function ContributePage() {
  const { t } = useI18n();
  return (
    <section className="mx-auto flex max-w-3xl flex-col gap-6 px-4 py-8 sm:px-6">
      <div>
        <p className="eyebrow">{t.contribute.eyebrow}</p>
        <h1 className="mt-1 font-display text-3xl font-semibold">{t.contribute.title}</h1>
        <p className="mt-2 text-ink-soft">
          {t.contribute.lead}
        </p>
      </div>
      <SignInGate reason={t.contribute.gate}>
        <ContributeForm />
      </SignInGate>
    </section>
  );
}

function ContributeForm() {
  const { token } = useAuth();
  const { t } = useI18n();
  const c = t.contribute;
  const [words, setWords] = useState<Word[] | null>(null);
  const [choice, setChoice] = useState("");
  const [amharic, setAmharic] = useState("");
  const [english, setEnglish] = useState("");
  const [video, setVideo] = useState<File | null>(null);
  const [consent, setConsent] = useState(false);
  const [stage, setStage] = useState<Stage>({ kind: "idle" });

  useEffect(() => {
    fetch(`${RECOGNITION_URL}/vocabulary`).then((r) => r.json()).then((d) => setWords(d.words)).catch(() => setWords([]));
  }, []);

  const groups = useMemo(() => Object.entries((words || []).reduce<Record<string, Word[]>>(
    (g, w) => ((g[w.category] ||= []).push(w), g), {})), [words]);

  const picked = words?.find((w) => w.label === choice);
  const isNew = choice === NEW_WORD;
  const label = isNew ? toLabel(english) : picked?.label || "";
  const wordOk = isNew ? Boolean(amharic.trim() && label) : Boolean(picked);
  const busy = stage.kind === "uploading" || stage.kind === "saving";
  const ready = wordOk && video && consent && !busy;

  async function submit() {
    if (!video || !ready) return;
    try {
      const signed = await api<{ url: string; fields: Record<string, string | number> }>("/api/uploads/sign", token, { method: "POST" });
      setStage({ kind: "uploading", percent: 0 });
      await uploadWithProgress(signed.url, signed.fields, video, (p) => setStage({ kind: "uploading", percent: p }),
        [c.uploadFailed, c.uploadOffline]);
      setStage({ kind: "saving" });
      await api("/api/uploads", token, {
        method: "POST",
        body: JSON.stringify({
          public_id: signed.fields.public_id, label, new_word: isNew, consent: true,
          amharic: isNew ? amharic.trim() : picked!.amharic,
          english: isNew ? english.trim() : picked!.english,
        }),
      });
      setStage({ kind: "done" });
    } catch (e) {
      setStage({ kind: "error", message: e instanceof Error ? e.message : c.uploadFailed });
    }
  }

  function reset() {
    setVideo(null); setConsent(false); setStage({ kind: "idle" });
  }

  if (stage.kind === "done")
    return (
      <div className="card flex flex-col items-start gap-4 p-8">
        <CheckCircle2 className="text-brand" size={36} />
        <h2 className="font-display text-2xl font-semibold">{c.thanks}</h2>
        <p className="text-ink-soft">
          {c.yourVideoOf} <span className="font-ethiopic font-semibold text-ink">{isNew ? amharic : picked?.amharic}</span>{" "}
          {c.waiting}
        </p>
        <div className="flex flex-wrap gap-3">
          <button onClick={reset} className="btn-primary">{c.another}</button>
          <Link href="/uploads" className="btn-quiet">{t.nav.uploads}</Link>
        </div>
      </div>
    );

  return (
    <div className="flex flex-col gap-5">
      <div className="card p-6">
        <h2 className="font-display text-xl font-semibold">{c.step1}</h2>
        <select value={choice} onChange={(e) => setChoice(e.target.value)} disabled={busy}
          className="mt-3 w-full rounded-xl border border-paper-line bg-paper px-4 py-3 text-base">
          <option value="">{words ? c.choose : c.loadingWords}</option>
          {groups.map(([category, ws]) => (
            <optgroup key={category} label={t.words.categories[category] ?? category}>
              {ws.map((w) => <option key={w.label} value={w.label}>{w.amharic} · {w.english}</option>)}
            </optgroup>
          ))}
          <option value={NEW_WORD}>{c.newWord}</option>
        </select>
        {isNew && (
          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            <label className="flex flex-col gap-1 text-sm font-medium">
              {c.amharicLabel}
              <input value={amharic} onChange={(e) => setAmharic(e.target.value)} maxLength={60} disabled={busy}
                className="rounded-xl border border-paper-line bg-paper px-4 py-3 font-ethiopic text-base" placeholder={c.amharicPlaceholder} />
            </label>
            <label className="flex flex-col gap-1 text-sm font-medium">
              {c.englishLabel}
              <input value={english} onChange={(e) => setEnglish(e.target.value)} maxLength={80} disabled={busy}
                className="rounded-xl border border-paper-line bg-paper px-4 py-3 text-base" placeholder={c.englishPlaceholder} />
            </label>
          </div>
        )}
      </div>

      <div className="card p-6">
        <h2 className="font-display text-xl font-semibold">{c.step2}</h2>
        <ul className="mt-3 flex flex-col gap-2 text-ink-soft">
          {c.tips.map((tip) => <li key={tip} className="flex gap-2"><Circle size={8} className="mt-2 shrink-0 fill-brand text-brand" />{tip}</li>)}
        </ul>
        <VideoPicker video={video} onVideo={setVideo} disabled={busy} />
      </div>

      <div className="card p-6">
        <h2 className="font-display text-xl font-semibold">{c.step3}</h2>
        <label className="mt-3 flex items-start gap-3 text-ink-soft">
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} disabled={busy}
            className="mt-1 h-5 w-5 shrink-0 accent-brand" />
          <span>
            {c.consent} <Link href="/privacy" className="underline">{t.nav.privacy}</Link>
          </span>
        </label>
        {stage.kind === "error" && (
          <p role="alert" className="mt-4 rounded-lg border border-danger-line bg-danger-tint px-4 py-3 text-sm text-danger">{stage.message}</p>
        )}
        {stage.kind === "uploading" && (
          <div className="mt-4">
            <div className="h-3 overflow-hidden rounded-full bg-paper-deep">
              <div className="h-3 rounded-full bg-brand transition-all" style={{ width: `${stage.percent}%` }} />
            </div>
            <p className="mt-1 text-sm text-ink-quiet">{c.uploading(stage.percent)}</p>
          </div>
        )}
        {stage.kind === "saving" && <p className="mt-4 text-sm text-ink-quiet">{c.saving}</p>}
        <button onClick={submit} disabled={!ready} className="btn-primary mt-5 w-full sm:w-auto">
          <UploadIcon size={18} /> {c.send}
        </button>
        {!ready && !busy && (
          <p className="mt-2 text-sm text-ink-quiet">
            {!wordOk ? (isNew ? c.needNewWord : c.needWord) : !video ? c.needVideo : c.needConsent}
          </p>
        )}
      </div>
    </div>
  );
}

/** Record with the camera here, or pick a file (on phones, that can also open the camera app). */
function VideoPicker({ video, onVideo, disabled }: { video: File | null; onVideo: (f: File | null) => void; disabled: boolean }) {
  const c = useI18n().t.contribute;
  const [recording, setRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const live = useRef<HTMLVideoElement>(null);
  const liveShape = useVideoShape();
  const playShape = useVideoShape();
  const recorder = useRef<MediaRecorder | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    if (!video) { setPreviewUrl(null); return; }
    const url = URL.createObjectURL(video);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [video]);

  useEffect(() => () => stopEverything(), []);

  // The preview element appears only while recording, so attach the camera once it exists.
  useEffect(() => {
    if (recording && live.current && stream.current) {
      live.current.srcObject = stream.current;
      live.current.play().catch(() => {});
    }
  }, [recording]);

  function stopEverything() {
    if (timer.current) clearInterval(timer.current);
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
  }

  function pickFile(f: File | undefined) {
    setError(null);
    if (!f) return;
    if (!f.type.startsWith("video/")) return setError(c.notVideo);
    if (f.size > MAX_BYTES) return setError(c.tooBig);
    onVideo(f);
  }

  async function startRecording() {
    setError(null);
    try {
      const s = await openCamera();
      stream.current = s;
      const type = ["video/mp4", "video/webm;codecs=vp9", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t)) || "";
      const rec = new MediaRecorder(s, type ? { mimeType: type, videoBitsPerSecond: 2_500_000 } : undefined);
      const chunks: Blob[] = [];
      rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
      rec.onstop = () => {
        stopEverything();
        setRecording(false);
        const mime = rec.mimeType || "video/webm";
        const blob = new Blob(chunks, { type: mime });
        onVideo(new File([blob], `sign.${mime.includes("mp4") ? "mp4" : "webm"}`, { type: mime }));
      };
      recorder.current = rec;
      rec.start(1000);
      setSeconds(0);
      setRecording(true);
      timer.current = setInterval(() => setSeconds((n) => {
        if (n + 1 >= MAX_SECONDS && rec.state === "recording") rec.stop();
        return n + 1;
      }), 1000);
    } catch {
      stopEverything();
      setError(c.noCamera);
    }
  }

  return (
    <div className="mt-4 flex flex-col gap-3">
      {recording && (
        <div className="relative mx-auto overflow-hidden rounded-xl bg-night" style={liveShape.style}>
          <video ref={live} muted playsInline {...liveShape.events} className="h-full w-full -scale-x-100 object-cover" />
          <span className="absolute left-3 top-3 flex items-center gap-2 rounded-full bg-red-600 px-3 py-1 text-sm font-semibold text-white">
            <span className="h-2 w-2 animate-pulse rounded-full bg-white" /> REC {Math.floor(seconds / 60)}:{String(seconds % 60).padStart(2, "0")}
          </span>
        </div>
      )}
      {!recording && previewUrl && (
        <video src={previewUrl} controls playsInline {...playShape.events} style={playShape.style} className="mx-auto rounded-xl bg-night" />
      )}
      {error && <p role="alert" className="text-sm text-danger">{error}</p>}
      <div className="flex flex-wrap gap-3">
        {recording ? (
          <button onClick={() => recorder.current?.stop()} className="btn-primary"><Square size={16} /> {c.stop}</button>
        ) : (
          <>
            <button onClick={startRecording} disabled={disabled} className="btn-quiet"><Video size={18} /> {video ? c.recordAgain : c.record}</button>
            <label className={`btn-quiet cursor-pointer ${disabled ? "pointer-events-none opacity-50" : ""}`}>
              <FileVideo size={18} /> {video ? c.chooseAnother : c.chooseFile}
              <input type="file" accept="video/*" className="sr-only" disabled={disabled}
                onChange={(e) => { pickFile(e.target.files?.[0]); e.target.value = ""; }} />
            </label>
          </>
        )}
      </div>
      {video && !recording && (
        <p className="text-sm text-ink-quiet">{video.name} · {(video.size / 1024 / 1024).toFixed(1)} MB</p>
      )}
    </div>
  );
}

/** Upload straight to Cloudinary with a progress bar (fetch can't report upload progress). */
function uploadWithProgress(url: string, fields: Record<string, string | number>, file: File, onProgress: (p: number) => void,
                            [failed, offline]: [string, string]) {
  return new Promise<void>((resolve, reject) => {
    const form = new FormData();
    Object.entries(fields).forEach(([k, v]) => form.append(k, String(v)));
    form.append("file", file);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(Math.round((e.loaded / e.total) * 100));
    xhr.onload = () => (xhr.status >= 200 && xhr.status < 300 ? resolve() :
      reject(new Error(JSON.parse(xhr.responseText || "{}")?.error?.message || failed)));
    xhr.onerror = () => reject(new Error(offline));
    xhr.send(form);
  });
}
