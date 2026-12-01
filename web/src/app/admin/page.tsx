"use client";

import { useCallback, useEffect, useState } from "react";
import { Check, Cpu, RotateCcw, X } from "lucide-react";
import { useAuth } from "@/components/AuthProvider";
import { SignInGate, StatusBadge } from "@/components/SignInGate";
import { api, formatDate, formatDuration, type Upload, type UploadStatus } from "@/lib/api";
import { RECOGNITION_URL } from "@/lib/config";
import type { TrainingRun } from "@/app/api/admin/training/route";

type Tab = "uploads" | "users" | "training" | "model";
type Person = {
  id: string; name: string | null; email: string | null; avatar_url: string | null; created_at: string;
  uploads: Record<UploadStatus, number>; isAdmin: boolean; isYou: boolean;
};

export default function AdminPage() {
  const [tab, setTab] = useState<Tab>("uploads");
  return (
    <section className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-8 sm:px-6">
      <div>
        <p className="eyebrow">Admin</p>
        <h1 className="mt-1 font-display text-3xl font-semibold">Team dashboard</h1>
      </div>
      <SignInGate admin reason="Sign in with a team account.">
        <div className="flex gap-1 rounded-xl bg-paper-deep p-1 self-start" role="tablist">
          {(["uploads", "users", "training", "model"] as Tab[]).map((t) => (
            <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)}
              className={`rounded-lg px-4 py-2 text-sm font-semibold capitalize ${tab === t ? "bg-paper-card text-ink shadow-sm" : "text-ink-soft"}`}>
              {t}
            </button>
          ))}
        </div>
        {tab === "uploads" && <Review />}
        {tab === "users" && <Users />}
        {tab === "training" && <Training />}
        {tab === "model" && <Model />}
      </SignInGate>
    </section>
  );
}

function usePeople() {
  const { token } = useAuth();
  const [people, setPeople] = useState<Person[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const reload = useCallback(() => {
    api<{ users: Person[] }>("/api/admin/users", token).then((d) => setPeople(d.users)).catch((e) => setError(e.message));
  }, [token]);
  useEffect(reload, [reload]);
  return { people, error, reload };
}

function Review() {
  const { token } = useAuth();
  const { people } = usePeople();
  const [filter, setFilter] = useState<UploadStatus | "all">("pending");
  const [uploads, setUploads] = useState<Upload[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  const load = useCallback(() => {
    setUploads(null);
    const q = filter === "all" ? "" : `&status=${filter}`;
    api<{ uploads: Upload[] }>(`/api/uploads?all=1${q}`, token).then((d) => setUploads(d.uploads)).catch((e) => setError(e.message));
  }, [token, filter]);
  useEffect(load, [load]);

  const who = (id: string) => people?.find((p) => p.id === id);

  async function review(u: Upload, status: UploadStatus) {
    let note: string | null = null;
    if (status === "rejected") {
      note = window.prompt("Why is it rejected? (optional; the contributor sees this)", "");
      if (note === null) return;
      if (!window.confirm("Rejecting deletes the video from Cloudinary. Continue?")) return;
    }
    setBusy(u.id);
    setError(null);
    try {
      await api(`/api/uploads/${u.id}`, token, { method: "PATCH", body: JSON.stringify({ status, note }) });
      load();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save the review.");
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap gap-2">
        {([["pending", "Waiting for review"], ["approved", "Approved"], ["rejected", "Rejected"], ["all", "All"]] as const).map(([f, name]) => (
          <button key={f} onClick={() => setFilter(f)}
            className={`rounded-full border px-3 py-1.5 text-sm font-medium ${filter === f ? "border-brand bg-brand-tint text-brand-dark" : "border-paper-line text-ink-soft"}`}>
            {name}
          </button>
        ))}
      </div>
      <p className="text-sm text-ink-quiet">
        Approved videos are used the next time someone clicks <strong>Train a new model</strong> on the Training tab.
      </p>
      {error && <p role="alert" className="rounded-lg border border-danger-line bg-danger-tint px-4 py-3 text-sm text-danger">{error}</p>}
      {!uploads && !error && <p className="text-ink-soft">Loading…</p>}
      {uploads?.length === 0 && <div className="card p-8 text-ink-soft">Nothing here.</div>}
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        {uploads?.map((u) => {
          const p = who(u.user_id);
          return (
            <article key={u.id} className="card overflow-hidden">
              {u.links ? (
                <video src={u.links.video} poster={u.links.poster} controls preload="none" playsInline className="aspect-video w-full bg-night" />
              ) : (
                <div className="grid aspect-video w-full place-items-center bg-paper-deep text-sm text-ink-quiet">Video deleted</div>
              )}
              <div className="flex flex-col gap-2 p-4">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <p className="font-ethiopic text-xl font-semibold">{u.amharic}</p>
                    <p className="text-sm text-ink-soft">
                      {u.english} · <code className="text-xs">{u.label}</code>{u.new_word && <span className="ml-1 rounded bg-gold-tint px-1.5 text-xs font-semibold">new word</span>}
                    </p>
                  </div>
                  <StatusBadge status={u.status} />
                </div>
                <p className="text-sm text-ink-quiet">
                  {p ? (p.name || p.email) : "…"} · {formatDate(u.created_at)} · {formatDuration(u.duration_s)}
                  {u.synced_at && " · copied for training"}
                </p>
                {u.review_note && <p className="text-sm text-ink-soft">Note: {u.review_note}</p>}
                <div className="mt-1 flex flex-wrap gap-2">
                  {u.status !== "approved" && u.status !== "rejected" && (
                    <button disabled={busy === u.id} onClick={() => review(u, "approved")} className="btn-primary px-3 py-2 text-sm"><Check size={16} /> Approve</button>
                  )}
                  {u.status !== "rejected" && (
                    <button disabled={busy === u.id} onClick={() => review(u, "rejected")} className="btn-quiet px-3 py-2 text-sm"><X size={16} /> Reject</button>
                  )}
                  {u.status === "approved" && !u.synced_at && (
                    <button disabled={busy === u.id} onClick={() => review(u, "pending")} className="btn-quiet px-3 py-2 text-sm"><RotateCcw size={16} /> Undo</button>
                  )}
                </div>
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}

function Users() {
  const { token } = useAuth();
  const { people, error, reload } = usePeople();
  const [busy, setBusy] = useState<string | null>(null);
  const [roleError, setRoleError] = useState<string | null>(null);

  async function setAdmin(p: Person, admin: boolean) {
    const who = p.name || p.email || "this person";
    const question = admin
      ? `Make ${who} an admin? They will be able to review every video, see all users and change who is an admin.`
      : `Remove ${who}'s admin role? They keep their account and videos.`;
    if (!window.confirm(question)) return;
    setBusy(p.id);
    setRoleError(null);
    try {
      await api(`/api/admin/users/${p.id}`, token, { method: "PATCH", body: JSON.stringify({ admin }) });
      reload();
    } catch (e) {
      setRoleError(e instanceof Error ? e.message : "Could not change the role.");
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="flex flex-col gap-4">
      {error && <p role="alert" className="rounded-lg border border-danger-line bg-danger-tint px-4 py-3 text-sm text-danger">{error}</p>}
      {roleError && <p role="alert" className="rounded-lg border border-danger-line bg-danger-tint px-4 py-3 text-sm text-danger">{roleError}</p>}
      {!people && !error && <p className="text-ink-soft">Loading…</p>}
      {people && (
        <>
          <p className="text-ink-soft">{people.length} {people.length === 1 ? "person has" : "people have"} signed in.</p>
          <div className="card overflow-x-auto">
            <table className="w-full min-w-[760px] text-left text-sm">
              <thead className="border-b border-paper-line text-ink-quiet">
                <tr><th className="p-3">Person</th><th className="p-3">Joined</th><th className="p-3">Waiting</th><th className="p-3">Approved</th><th className="p-3">Rejected</th><th className="p-3">Role</th></tr>
              </thead>
              <tbody>
                {people.map((p) => (
                  <tr key={p.id} className="border-b border-paper-line last:border-0">
                    <td className="p-3">
                      <div className="flex items-center gap-3">
                        {p.avatar_url ? (
                          // eslint-disable-next-line @next/next/no-img-element
                          <img src={p.avatar_url} alt="" className="h-8 w-8 rounded-full" referrerPolicy="no-referrer" />
                        ) : <span className="grid h-8 w-8 place-items-center rounded-full bg-brand-tint font-semibold text-brand">{(p.name || p.email || "?")[0]}</span>}
                        <div>
                          <p className="font-semibold">{p.name || "—"} {p.isYou && <span className="font-normal text-ink-quiet">(you)</span>}
                            {p.isAdmin && <span className="ml-2 rounded-full bg-gold/20 px-2 py-0.5 text-xs font-semibold uppercase">Admin</span>}</p>
                          <p className="text-ink-quiet">{p.email}</p>
                        </div>
                      </div>
                    </td>
                    <td className="p-3">{formatDate(p.created_at)}</td>
                    <td className="p-3">{p.uploads.pending}</td>
                    <td className="p-3">{p.uploads.approved}</td>
                    <td className="p-3">{p.uploads.rejected}</td>
                    <td className="p-3">
                      {p.isYou ? (
                        <span className="text-ink-quiet">{p.isAdmin ? "Admin (you)" : "—"}</span>
                      ) : p.isAdmin ? (
                        <button disabled={busy === p.id} onClick={() => setAdmin(p, false)}
                          className="whitespace-nowrap rounded-lg border border-paper-line px-3 py-1.5 text-xs font-semibold text-danger hover:bg-danger-tint disabled:opacity-50">
                          Remove admin
                        </button>
                      ) : (
                        <button disabled={busy === p.id} onClick={() => setAdmin(p, true)}
                          className="whitespace-nowrap rounded-lg border border-brand px-3 py-1.5 text-xs font-semibold text-brand-dark hover:bg-brand-tint disabled:opacity-50">
                          Make admin
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-sm text-ink-quiet">
            Someone appears here after they sign in once. Admins can review every video, see all users and change who
            is an admin. You can&apos;t remove your own admin role; another admin has to.
          </p>
        </>
      )}
    </div>
  );
}

type ModelInfo = {
  sha256?: string; published?: string; trained?: string; words?: number; clips?: number; models?: number;
  test_signer?: string; test_accuracy?: number; note?: string;
  loso_top1?: number; loso_top3?: number; loso_per_signer?: Record<string, number>;
};

type Health = {
  ok: boolean; model_loaded: boolean; members: number; mirror: boolean; threshold: number;
  model?: ModelInfo;
  /** The model that was live before this one (from the model repo's history); absent until one is replaced. */
  previous?: ModelInfo | null;
  started?: string; sessions?: number; signs?: number;
};

/** Previous and current model side by side, with the change; shown after every model switch. */
function Comparison({ previous, current }: { previous: ModelInfo; current: ModelInfo }) {
  const pct = (x?: number) => (x == null ? "—" : `${(x * 100).toFixed(1)}%`);
  const points = (a?: number, b?: number) => {
    if (a == null || b == null) return "—";
    const d = Math.round((b - a) * 1000) / 10;
    return `${d > 0 ? "+" : ""}${d.toFixed(1)} points`;
  };
  const count = (a?: number, b?: number) => (a == null || b == null ? "—" : `${b - a > 0 ? "+" : ""}${b - a}`);
  const rows: [string, string, string, string][] = [
    ["A new person: right first time", pct(previous.loso_top1), pct(current.loso_top1), points(previous.loso_top1, current.loso_top1)],
    ["A new person: in the top three", pct(previous.loso_top3), pct(current.loso_top3), points(previous.loso_top3, current.loso_top3)],
    ["Words", String(previous.words ?? "—"), String(current.words ?? "—"), count(previous.words, current.words)],
    ["Training clips", String(previous.clips ?? "—"), String(current.clips ?? "—"), count(previous.clips, current.clips)],
    ["Trained", previous.trained ?? "—", current.trained ?? "—", ""],
    ["Published", previous.published ? formatDate(previous.published) : "—", current.published ? formatDate(current.published) : "—", ""],
  ];
  return (
    <div className="card overflow-x-auto">
      <h3 className="px-3 pt-3 font-display text-lg font-semibold">Compared with the previous model</h3>
      <table className="mt-2 w-full min-w-[32rem] text-left text-sm">
        <thead>
          <tr className="border-b border-paper-line text-ink-soft">
            <th className="p-3 font-medium" />
            <th className="p-3 font-medium">Previous</th>
            <th className="p-3 font-medium">Now</th>
            <th className="p-3 font-medium">Change</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([k, a, b, d]) => (
            <tr key={k} className="border-b border-paper-line last:border-0">
              <th className="p-3 font-medium text-ink-soft">{k}</th><td className="p-3">{a}</td><td className="p-3">{b}</td>
              <td className="p-3 font-semibold">{d}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {(previous.note || current.note) && (
        <dl className="border-t border-paper-line p-3 text-sm">
          {current.note && <div><dt className="inline font-medium text-ink-soft">What changed: </dt><dd className="inline">{current.note}</dd></div>}
          {previous.note && <div className="mt-1"><dt className="inline font-medium text-ink-soft">Previous model: </dt><dd className="inline">{previous.note}</dd></div>}
        </dl>
      )}
    </div>
  );
}

function Model() {
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    fetch(`${RECOGNITION_URL}/health`).then((r) => r.json()).then(setHealth).catch(() => setError(true));
  }, []);
  const pct = (x?: number) => (x == null ? "—" : `${(x * 100).toFixed(1)}%`);
  const rows: [string, string][] = health ? [
    ["Server", health.model_loaded ? "Running, model loaded" : "Starting…"],
    ["Models averaged", `${health.members}${health.mirror ? " + mirrored copy" : ""}`],
    ["“Not sure” below", `${Math.round(health.threshold * 1000) / 10}% confidence`],
    ["Trained", health.model?.trained ? `${health.model.trained} · ${health.model.words ?? "?"} words, ${health.model.clips ?? "?"} clips` : "—"],
    ["Published", health.model?.published ? formatDate(health.model.published) : "—"],
    // The team average (each member held out in turn), never one held-out member alone.
    ["A new person: right first time / in the top three", `${pct(health.model?.loso_top1)} / ${pct(health.model?.loso_top3)}`],
    ["Model file", health.model?.sha256 ? health.model.sha256.slice(0, 12) : "—"],
    ["Since the server started", health.started ? `${health.sessions ?? 0} sessions, ${health.signs ?? 0} signs recognised (since ${formatDate(health.started)})` : "—"],
  ] : [];
  return (
    <div className="flex flex-col gap-4">
      {error && <p className="text-ink-soft">The recognition server didn&apos;t answer. It may be starting; try again in a minute.</p>}
      {!health && !error && <p className="text-ink-soft">Asking the recognition server…</p>}
      {health && (
        <div className="card overflow-hidden">
          <table className="w-full text-left text-sm">
            <tbody>
              {rows.map(([k, v]) => (
                <tr key={k} className="border-b border-paper-line last:border-0"><th className="w-1/2 p-3 font-medium text-ink-soft">{k}</th><td className="p-3">{v}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {health?.previous && health.model ? <Comparison previous={health.previous} current={health.model} />
        : health?.model?.note && <p className="text-sm text-ink-soft">{health.model.note}</p>}
      <p className="text-sm text-ink-quiet">
        After retraining on a team laptop, publish the new model with <code>python scripts/publish_model.py</code>. The
        server restarts and loads it within a few minutes.
      </p>
    </div>
  );
}

const RUN_TEXT: Record<TrainingRun["status"], [string, string]> = {
  queued: ["Waiting for the trainer", "bg-gold-tint text-ink"],
  running: ["Training", "bg-brand-tint text-brand-dark"],
  published: ["New model is live", "bg-brand text-onbrand"],
  kept_old: ["Kept the old model", "bg-paper-deep text-ink"],
  nothing_new: ["Nothing new to train on", "bg-paper-deep text-ink"],
  failed: ["Failed", "bg-danger-tint text-danger"],
  cancelled: ["Cancelled", "bg-paper-deep text-ink-quiet"],
};

function Training() {
  const { token } = useAuth();
  const [data, setData] = useState<{ runs: TrainingRun[]; workerLastSeen: string | null; waiting: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => {
    api<{ runs: TrainingRun[]; workerLastSeen: string | null; waiting: number }>("/api/admin/training", token)
      .then((d) => { setData(d); setError(null); }).catch((e) => setError(e.message));
  }, [token]);
  useEffect(load, [load]);
  const active = data?.runs.some((r) => r.status === "queued" || r.status === "running");
  useEffect(() => {
    if (!active) return;
    const t = setInterval(load, 10_000);
    return () => clearInterval(t);
  }, [active, load]);

  async function queue() {
    setBusy(true);
    try { await api("/api/admin/training", token, { method: "POST" }); load(); }
    catch (e) { setError(e instanceof Error ? e.message : "Could not start it."); }
    finally { setBusy(false); }
  }
  async function cancel(id: string) {
    try { await api(`/api/admin/training/${id}`, token, { method: "DELETE" }); load(); }
    catch (e) { setError(e instanceof Error ? e.message : "Could not cancel it."); }
  }

  const seen = data?.workerLastSeen ? Date.now() - new Date(data.workerLastSeen).getTime() : null;
  const online = seen !== null && seen < 3 * 60_000;
  const pct = (x: number | null) => (x == null ? "—" : `${(x * 100).toFixed(1)}%`);
  const time = (iso: string | null) => (iso ? new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "");

  return (
    <div className="flex flex-col gap-4">
      {error && <p role="alert" className="rounded-lg border border-danger-line bg-danger-tint px-4 py-3 text-sm text-danger">{error}</p>}
      <div className="card flex flex-col gap-4 p-6 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-col gap-1">
          <p className="font-display text-xl font-semibold">Train a new model</p>
          <p className="text-ink-soft">
            {data ? `${data.waiting} approved ${data.waiting === 1 ? "video is" : "videos are"} waiting to be trained on.` : "Loading…"}
          </p>
          <p className="flex items-center gap-2 text-sm text-ink-quiet">
            <span className={`h-2.5 w-2.5 rounded-full ${online ? "bg-brand" : "bg-ink-quiet/40"}`} />
            Trainer: {online ? "on and ready" : data?.workerLastSeen ? `last seen ${time(data.workerLastSeen)} (it wakes up when you click Train)` : "never connected"}
          </p>
        </div>
        <button onClick={queue} disabled={busy || !data || active} className="btn-primary">
          <Cpu size={18} /> {active ? "A run is in progress" : "Train a new model"}
        </button>
      </div>
      <p className="text-sm text-ink-quiet">
        Training runs on the team&apos;s trainer on Hugging Face (or on the team laptop with{" "}
        <code>python scripts/train_worker.py</code>). It brings in the approved videos, keeps their clean repetitions,
        trains five models, then tests the way the report does (each of the four team members left out in turn: 20 more
        training runs), and puts the new model live only if that average is at least as good as the current
        model&apos;s. About 13 hours on Hugging Face, about 2 hours on the laptop.
      </p>
      {data?.runs.length === 0 && <div className="card p-6 text-ink-soft">No training runs yet.</div>}
      <div className="flex flex-col gap-3">
        {data?.runs.map((r) => {
          const [label, style] = RUN_TEXT[r.status];
          return (
            <article key={r.id} className="card flex flex-col gap-2 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${style}`}>{label}</span>
                <span className="text-sm text-ink-quiet">Asked {time(r.requested_at)}{r.finished_at && ` · finished ${time(r.finished_at)}`}</span>
              </div>
              {r.step && (r.status === "running" || r.status === "queued") && <p className="text-ink-soft">{r.step}</p>}
              {(r.videos_added != null || r.new_accuracy != null) && (
                <p className="text-sm text-ink-soft">
                  {r.videos_added != null && `${r.videos_added} new ${r.videos_added === 1 ? "video" : "videos"}, ${r.clips_added ?? 0} repetitions kept. `}
                  {r.new_accuracy != null && `${r.test_signer === "s01-s04" ? "A new person (team members left out in turn)" : `Held-out team member ${r.test_signer ?? ""}`}: new ${pct(r.new_accuracy)} vs current ${pct(r.old_accuracy)}.`}
                </p>
              )}
              {r.message && <p className="text-sm text-ink-soft">{r.message}</p>}
              {r.status === "queued" && (
                <button onClick={() => cancel(r.id)} className="self-start text-sm font-semibold text-danger hover:underline">Cancel</button>
              )}
            </article>
          );
        })}
      </div>
    </div>
  );
}
