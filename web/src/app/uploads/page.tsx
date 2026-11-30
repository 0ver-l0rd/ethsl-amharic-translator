"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { Plus, Trash2 } from "lucide-react";
import { useAuth } from "@/components/AuthProvider";
import { SignInGate, StatusBadge } from "@/components/SignInGate";
import { api, formatDate, formatDuration, type Upload } from "@/lib/api";
import { supabase } from "@/lib/supabase";

export default function UploadsPage() {
  return (
    <section className="mx-auto flex max-w-5xl flex-col gap-6 px-4 py-8 sm:px-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="eyebrow">My uploads</p>
          <h1 className="mt-1 font-display text-3xl font-semibold">Your videos</h1>
          <p className="mt-2 text-ink-soft">Only you and the team can watch them. Delete any of them at any time.</p>
        </div>
        <Link href="/contribute" className="btn-primary"><Plus size={18} /> Add a video</Link>
      </div>
      <SignInGate reason="Sign in to see the videos you added.">
        <MyUploads />
      </SignInGate>
    </section>
  );
}

function MyUploads() {
  const { token } = useAuth();
  const [uploads, setUploads] = useState<Upload[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    api<{ uploads: Upload[] }>("/api/uploads", token).then((d) => setUploads(d.uploads)).catch((e) => setError(e.message));
  }, [token]);
  useEffect(load, [load]);

  async function remove(u: Upload) {
    if (!window.confirm(`Delete your video of ${u.amharic}? This can't be undone.`)) return;
    try {
      await api(`/api/uploads/${u.id}`, token, { method: "DELETE" });
      setUploads((list) => list?.filter((x) => x.id !== u.id) || null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not delete it.");
    }
  }

  return (
    <div className="flex flex-col gap-6">
      {error && <p role="alert" className="rounded-lg border border-danger-line bg-danger-tint px-4 py-3 text-sm text-danger">{error}</p>}
      {!uploads && !error && <p className="text-ink-soft">Loading…</p>}
      {uploads?.length === 0 && (
        <div className="card p-8 text-ink-soft">
          You haven&apos;t added any videos yet. <Link href="/contribute" className="font-semibold text-brand underline">Add your first one</Link>.
        </div>
      )}
      <div className="grid gap-4 sm:grid-cols-2">
        {uploads?.map((u) => (
          <article key={u.id} className="card overflow-hidden">
            {u.links ? (
              <video src={u.links.video} poster={u.links.poster} controls preload="none" playsInline className="aspect-video w-full bg-night" />
            ) : (
              <div className="grid aspect-video w-full place-items-center bg-paper-deep text-sm text-ink-quiet">Video deleted</div>
            )}
            <div className="flex flex-col gap-2 p-5">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <p className="font-ethiopic text-2xl font-semibold">{u.amharic}</p>
                  <p className="text-sm text-ink-soft">{u.english}{u.new_word ? " · new word" : ""}</p>
                </div>
                <StatusBadge status={u.status} />
              </div>
              <p className="text-sm text-ink-quiet">{formatDate(u.created_at)} · {formatDuration(u.duration_s)}</p>
              {u.review_note && <p className="text-sm text-ink-soft">Team note: {u.review_note}</p>}
              <button onClick={() => remove(u)} className="mt-1 inline-flex items-center gap-1.5 self-start text-sm font-semibold text-danger hover:underline">
                <Trash2 size={16} /> Delete
              </button>
            </div>
          </article>
        ))}
      </div>
      <DeleteAccount />
    </div>
  );
}

function DeleteAccount() {
  const { token } = useAuth();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    if (!window.confirm("Delete your account? Every video you added and your sign-in are deleted for good.")) return;
    setBusy(true);
    try {
      await api("/api/me", token, { method: "DELETE" });
      await supabase()?.auth.signOut();
      window.location.href = "/";
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not delete the account.");
      setBusy(false);
    }
  }

  return (
    <div className="card border-danger-line p-6">
      <h2 className="font-display text-xl font-semibold">Delete my account</h2>
      <p className="mt-2 text-ink-soft">
        Deletes every video you added and your sign-in. Copies the team already took for training are deleted the next
        time the team updates its training data. A model trained before that can&apos;t unlearn them.
      </p>
      {error && <p role="alert" className="mt-3 text-sm text-danger">{error}</p>}
      <button onClick={run} disabled={busy} className="btn mt-4 border border-danger-line bg-danger-tint text-danger hover:bg-danger-tint">
        <Trash2 size={18} /> {busy ? "Deleting…" : "Delete my account"}
      </button>
    </div>
  );
}
