"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { RotateCcw, Trash2, Volume2, VolumeX, Loader2, CameraOff, WifiOff } from "lucide-react";
import { createHolistic, packFrame, toFeatures, type HolisticResults } from "@/lib/holistic";
import { openCamera } from "@/lib/camera";
import { translateSocketUrl } from "@/lib/config";
import { useI18n, type Messages } from "@/lib/i18n";

type ServerState = {
  status: "no_body" | "ready" | "signing" | "recognising";
  message: string;
  guesses: string[];
  label: string;
  amharic: string;
  english: string;
  confidence: number;
  phrase: { amharic: string; english: string; signs: string[] } | null;
  history: string[];
};

type Phase = "starting" | "tracking" | "camera-error" | "tracker-error" | "connecting" | "live" | "offline" | "signed-out";

const STATUS: Record<ServerState["status"], { key: "noBody" | "ready" | "signing" | "recognising"; tone: string }> = {
  no_body: { key: "noBody", tone: "bg-[#6B7584]" },
  ready: { key: "ready", tone: "bg-[#23706E]" },
  signing: { key: "signing", tone: "bg-[#2563EB]" },
  recognising: { key: "recognising", tone: "bg-gold text-night" },
};

/**
 * Gives up when a download makes no progress for `ms` (a dropped connection). A slow phone keeps going
 * for as long as bytes keep arriving: the first visit downloads about 16 MB. Once the download is done,
 * starting the tracker can take a minute on a phone, so the watch stops there.
 */
function unlessStalled<T>(start: (progress: (done: boolean) => void) => Promise<T>, ms: number): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    let timer: ReturnType<typeof setTimeout> | undefined = setTimeout(() => reject(new Error("stalled")), ms);
    const progress = (done: boolean) => {
      clearTimeout(timer);
      timer = done ? undefined : setTimeout(() => reject(new Error("stalled")), ms);
    };
    start(progress).then(resolve, reject).finally(() => clearTimeout(timer));
  });
}

const EMPTY: ServerState = { status: "no_body", message: "", guesses: [], label: "", amharic: "", english: "",
  confidence: 0, phrase: null, history: [] };

export function Translator({ token }: { token: string | null }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const speechRef = useRef(true);
  const [phase, setPhase] = useState<Phase>("starting");
  const [view, setView] = useState<ServerState>(EMPTY);
  const [speech, setSpeech] = useState(true);
  const [waking, setWaking] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [download, setDownload] = useState<number | null>(null);
  const { t } = useI18n();

  const send = useCallback((msg: object) => {
    const ws = wsRef.current;
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
  }, []);

  useEffect(() => {
    let running = true;
    let stream: MediaStream | null = null;
    let holistic: Awaited<ReturnType<typeof createHolistic>> | null = null;
    let retry = 0;
    let wakeTimer: ReturnType<typeof setTimeout> | undefined;

    const connect = () => {
      if (!running) return;
      setPhase((p) => (p === "live" ? "connecting" : p));
      wakeTimer = setTimeout(() => setWaking(true), 4000);
      const ws = new WebSocket(translateSocketUrl(token));
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;
      ws.onopen = () => { clearTimeout(wakeTimer); setWaking(false); retry = 0; setPhase("live"); };
      ws.onmessage = (e) => {
        const msg = JSON.parse(e.data);
        if (msg.type === "state") setView(msg);
        else if (msg.type === "say" && msg.audio && speechRef.current)
          new Audio(`data:audio/mpeg;base64,${msg.audio}`).play().catch(() => {});
      };
      ws.onclose = (e) => {
        clearTimeout(wakeTimer);
        if (!running) return;
        if (e.code === 4401) { setPhase("signed-out"); return; }
        if (e.code === 4403) { setPhase("offline"); return; } // this website isn't allowed: retrying won't help
        setPhase("offline");
        retry = Math.min(retry + 1, 6);
        setTimeout(connect, 1000 * 2 ** retry);
      };
    };

    // The video element shows the camera itself; the tracker only reads its frames.
    const onResults = (r: HolisticResults) => {
      const ws = wsRef.current;
      if (ws?.readyState === WebSocket.OPEN && ws.bufferedAmount < 64 * 1024)
        ws.send(packFrame(performance.now() / 1000, toFeatures(r)));
    };

    (async () => {
      try {
        stream = await openCamera();
      } catch (e) {
        if (running) { setCameraError(e instanceof DOMException ? e.name : "Error"); setPhase("camera-error"); }
        return;
      }
      if (!running) { stream.getTracks().forEach((t) => t.stop()); return; }
      const v = videoRef.current!;
      v.srcObject = stream;
      // autoPlay starts it too; some browsers reject this promise even though the video plays.
      v.play().catch(() => {});
      setPhase("tracking");
      try {
        holistic = await unlessStalled((progress) => createHolistic(onResults, {
          onProgress: (loaded, total) => {
            progress(loaded >= total);
            if (running) setDownload(loaded >= total ? 100 : Math.min(99, Math.floor((100 * loaded) / total)));
          },
        }), 90_000);
      } catch {
        if (running) setPhase("tracker-error");
        return;
      }
      if (!running) return;
      setPhase("connecting");
      connect();
      while (running) {
        if (v.readyState >= 2) await holistic.send({ image: v });
        await new Promise((r) => requestAnimationFrame(() => r(null)));
      }
    })();

    return () => {
      running = false;
      clearTimeout(wakeTimer);
      wsRef.current?.close();
      stream?.getTracks().forEach((t) => t.stop());
      holistic?.close().catch(() => {});
    };
  }, [token]);

  const toggleSpeech = () => { speechRef.current = !speech; setSpeech(!speech); };
  // The server's only message is "not sure" (with the best guesses): worded here, in the page's language.
  const s = STATUS[view.status] ?? STATUS.no_body;
  const status = view.message
    ? { text: t.translate.notSure(view.guesses), tone: "bg-gold text-night" }
    : { text: t.translate[s.key], tone: s.tone };
  const big = view.phrase?.amharic || view.amharic;
  const small = view.phrase
    ? `${view.phrase.signs.join(" + ")}${view.phrase.english ? ` · ${view.phrase.english}` : ""}`
    : view.english;
  const pct = Math.round(view.confidence * 100);

  return (
    <div className="grid gap-6 lg:grid-cols-[1.35fr_1fr]">
      <div className="card relative aspect-video self-start overflow-hidden bg-night portrait:aspect-auto portrait:h-[50svh]">
        {/* Mirrored, as the tracker sees it (selfieMode). 16:9, or half the screen on an upright phone; the
            picture is cropped to fill the box, aimed above centre to keep the face in view. Only the view is
            cropped: the tracker still reads the whole picture. */}
        <video ref={videoRef} autoPlay playsInline muted aria-label={t.translate.canvas}
          className="h-full w-full -scale-x-100 object-cover object-[50%_30%]" />
        {phase !== "live" && (
          <div className={`absolute inset-0 grid place-items-center p-6 text-center text-snow ${phase === "starting" || phase.endsWith("error") ? "bg-night/85" : "bg-night/60"}`}>
            <Overlay phase={phase} waking={waking} cameraError={cameraError} download={download} t={t} />
          </div>
        )}
      </div>

      <div className="flex flex-col gap-4">
        <div className={`rounded-xl px-5 py-4 text-lg font-semibold text-snow ${status.tone}`} role="status" aria-live="polite">
          {status.text}
        </div>

        <div className="card flex min-h-[220px] flex-col justify-center gap-2 p-6">
          {big ? (
            <>
              <p className={`font-ethiopic leading-tight ${big.length > 12 ? "text-4xl" : "text-6xl"}`} lang="am">{big}</p>
              <p className="text-ink-soft"><span className="font-ethiopic">{small}</span></p>
              <div className="mt-3 h-3 overflow-hidden rounded-full bg-paper-deep" aria-hidden="true">
                <div className={`h-3 rounded-full ${pct >= 80 ? "bg-brand" : "bg-gold"}`} style={{ width: `${pct}%` }} />
              </div>
              <p className="text-sm text-ink-quiet">{t.translate.sure(pct)}</p>
            </>
          ) : (
            <p className="text-ink-soft">{t.translate.empty}</p>
          )}
          {view.guesses.length > 0 && view.message && (
            <div className="mt-3 flex flex-wrap items-center gap-2">
              <span className="text-sm text-ink-quiet">{t.translate.maybe}</span>
              {view.guesses.map((g) => (
                <span key={g} className="rounded-lg bg-gold-tint px-3 py-1 font-ethiopic text-lg">{g}</span>
              ))}
            </div>
          )}
        </div>

        <div className="card p-5">
          <p className="eyebrow mb-2">{t.translate.history}</p>
          {view.history.length ? (
            <div className="flex flex-wrap gap-2">
              {view.history.slice(-10).map((h, i) => (
                <span key={i} className="rounded-lg border border-paper-line bg-paper px-3 py-1 font-ethiopic">{h}</span>
              ))}
            </div>
          ) : <p className="text-sm text-ink-quiet">{t.translate.nothingYet}</p>}
        </div>

        <div className="flex flex-wrap gap-2">
          <button onClick={() => send({ type: "reset" })} className="btn-quiet flex-1 whitespace-nowrap px-3"><RotateCcw size={18} />{t.translate.reset}</button>
          <button onClick={() => send({ type: "clear" })} className="btn-quiet flex-1 whitespace-nowrap px-3"><Trash2 size={18} />{t.translate.clear}</button>
          <button onClick={toggleSpeech} className="btn-quiet flex-1 whitespace-nowrap px-3" aria-pressed={speech}>
            {speech ? <Volume2 size={18} /> : <VolumeX size={18} />}{speech ? t.translate.speechOn : t.translate.speechOff}
          </button>
        </div>
      </div>
    </div>
  );
}

function Overlay({ phase, waking, cameraError, download, t }:
  { phase: Phase; waking: boolean; cameraError: string; download: number | null; t: Messages }) {
  const x = t.translate;
  if (phase === "camera-error") {
    const text = cameraError === "NotAllowedError" || cameraError === "SecurityError" ? x.cameraDenied
      : cameraError === "NotReadableError" || cameraError === "AbortError" ? x.cameraBusy : x.cameraText;
    // The error name helps the team tell what went wrong from a screenshot.
    return <Msg icon={<CameraOff />} title={x.cameraTitle} text={`${text} (${cameraError})`} />;
  }
  if (phase === "tracker-error") return <Msg icon={<WifiOff />} title={x.trackerTitle} text={x.trackerText} />;
  if (phase === "signed-out") return <Msg icon={<WifiOff />} title={x.signedOutTitle} text={x.signedOutText} />;
  if (phase === "offline") return <Msg icon={<WifiOff />} title={x.offlineTitle} text={x.offlineText} />;
  if (phase === "tracking")
    return <Msg icon={<Loader2 className="animate-spin" />} title={x.tracking}
      text={download === null ? x.fewSeconds : download === 100 ? x.preparing : x.downloading(download)} />;
  return (
    <Msg icon={<Loader2 className="animate-spin" />} title={phase === "starting" ? x.starting : x.connecting}
      text={waking ? x.waking : x.fewSeconds} />
  );
}

function Msg({ icon, title, text }: { icon: React.ReactNode; title: string; text: string }) {
  return (
    <div className="flex max-w-sm flex-col items-center gap-3">
      <span className="text-gold">{icon}</span>
      <p className="font-display text-xl font-semibold">{title}</p>
      <p className="text-snow/80">{text}</p>
    </div>
  );
}
