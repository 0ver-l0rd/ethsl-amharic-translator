"use client";

import { useCallback, useEffect, useState } from "react";
import { Check, RotateCcw, X } from "lucide-react";
import { useAuth } from "@/components/AuthProvider";
import { SignInGate, StatusBadge } from "@/components/SignInGate";
import { api, formatDate, formatDuration, type Upload, type UploadStatus } from "@/lib/api";
import { RECOGNITION_URL } from "@/lib/config";

type Tab = "uploads" | "users" | "model";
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
          {(["uploads", "users", "model"] as Tab[]).map((t) => (
            <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)}
              className={`rounded-lg px-4 py-2 text-sm font-semibold capitalize ${tab === t ? "bg-paper-card text-ink shadow-sm" : "text-ink-soft"}`}>
              {t}
            </button>
          ))}
        </div>
        {tab === "uploads" && <Review />}
        {tab === "users" && <Users />}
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
        Approved videos reach training when a team member runs <code>python scripts/sync_contributions.py</code>, then
        picks the good repetitions in the local app&apos;s Review tab.
      </p>
      {error && <p role="alert" className="rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-800">{error}</p>}
      {!uploads && !error && <p className="text-ink-soft">Loading…</p>}
      {uploads?.length === 0 && <div className="card p-8 text-ink-soft">Nothing here.</div>}
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        {uploads?.map((u) => {
          const p = who(u.user_id);
          return (
            <article key={u.id} className="card overflow-hidden">
              {u.links ? (
                <video src={u.links.video} poster={u.links.poster} controls preload="none" playsInline className="aspect-video w-full bg-ink" />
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
      {error && <p role="alert" className="rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-800">{error}</p>}
      {roleError && <p role="alert" className="rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-800">{roleError}</p>}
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
                          className="whitespace-nowrap rounded-lg border border-paper-line px-3 py-1.5 text-xs font-semibold text-red-700 hover:bg-red-50 disabled:opacity-50">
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

type Health = {
  ok: boolean; model_loaded: boolean; members: number; mirror: boolean; threshold: number;
  model?: {
    sha256?: string; published?: string; trained?: string; words?: number; clips?: number; models?: number;
    test_signer?: string; test_accuracy?: number; note?: string;
  };
  started?: string; sessions?: number; signs?: number;
};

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
    [`Right on a signer left out of training${health.model?.test_signer ? ` (${health.model.test_signer})` : ""}`, pct(health.model?.test_accuracy)],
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
      {health?.model?.note && <p className="text-sm text-ink-soft">{health.model.note}</p>}
      <p className="text-sm text-ink-quiet">
        After retraining on a team laptop, publish the new model with <code>python scripts/publish_model.py</code>. The
        server restarts and loads it within a few minutes.
      </p>
    </div>
  );
}
