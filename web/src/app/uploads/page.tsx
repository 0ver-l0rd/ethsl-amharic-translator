"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { Plus, Trash2 } from "lucide-react";
import { useAuth } from "@/components/AuthProvider";
import { SignInGate, StatusBadge } from "@/components/SignInGate";
import { api, type Upload } from "@/lib/api";
import { supabase } from "@/lib/supabase";
import { useI18n } from "@/lib/i18n";

export default function UploadsPage() {
  const { t } = useI18n();
  return (
    <section className="mx-auto flex max-w-5xl flex-col gap-6 px-4 py-8 sm:px-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="eyebrow">{t.uploads.eyebrow}</p>
          <h1 className="mt-1 font-display text-3xl font-semibold">{t.uploads.title}</h1>
          <p className="mt-2 text-ink-soft">{t.uploads.lead}</p>
        </div>
        <Link href="/contribute" className="btn-primary"><Plus size={18} /> {t.nav.contribute}</Link>
      </div>
      <SignInGate reason={t.uploads.gate}>
        <MyUploads />
      </SignInGate>
    </section>
  );
}

function MyUploads() {
  const { token } = useAuth();
  const { t, date } = useI18n();
  const u_ = t.uploads;
  const [uploads, setUploads] = useState<Upload[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    api<{ uploads: Upload[] }>("/api/uploads", token).then((d) => setUploads(d.uploads)).catch((e) => setError(e.message));
  }, [token]);
  useEffect(load, [load]);

  async function remove(u: Upload) {
    if (!window.confirm(u_.confirmDelete(u.amharic))) return;
    try {
      await api(`/api/uploads/${u.id}`, token, { method: "DELETE" });
      setUploads((list) => list?.filter((x) => x.id !== u.id) || null);
    } catch (e) {
      setError(e instanceof Error ? e.message : u_.deleteFailed);
    }
  }

  return (
    <div className="flex flex-col gap-6">
      {error && <p role="alert" className="rounded-lg border border-danger-line bg-danger-tint px-4 py-3 text-sm text-danger">{error}</p>}
      {!uploads && !error && <p className="text-ink-soft">{u_.loading}</p>}
      {uploads?.length === 0 && (
        <div className="card p-8 text-ink-soft">
          {u_.none} <Link href="/contribute" className="font-semibold text-brand underline">{u_.first}</Link>
        </div>
      )}
      <div className="grid gap-4 sm:grid-cols-2">
        {uploads?.map((u) => (
          <article key={u.id} className="card overflow-hidden">
            {u.links ? (
              <video src={u.links.video} poster={u.links.poster} controls preload="none" playsInline className="aspect-video w-full bg-night" />
            ) : (
              <div className="grid aspect-video w-full place-items-center bg-paper-deep text-sm text-ink-quiet">{u_.deleted}</div>
            )}
            <div className="flex flex-col gap-2 p-5">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <p className="font-ethiopic text-2xl font-semibold">{u.amharic}</p>
                  <p className="text-sm text-ink-soft">{u.english}{u.new_word ? ` · ${u_.newWord}` : ""}</p>
                </div>
                <StatusBadge status={u.status} />
              </div>
              <p className="text-sm text-ink-quiet">{date(u.created_at)} · {u.duration_s == null ? "" : t.duration(u.duration_s)}</p>
              {u.review_note && <p className="text-sm text-ink-soft">{u_.note} {u.review_note}</p>}
              <button onClick={() => remove(u)} className="mt-1 inline-flex items-center gap-1.5 self-start text-sm font-semibold text-danger hover:underline">
                <Trash2 size={16} /> {u_.delete}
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
  const u_ = useI18n().t.uploads;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    if (!window.confirm(u_.accountConfirm)) return;
    setBusy(true);
    try {
      await api("/api/me", token, { method: "DELETE" });
      await supabase()?.auth.signOut();
      window.location.href = "/";
    } catch (e) {
      setError(e instanceof Error ? e.message : u_.accountFailed);
      setBusy(false);
    }
  }

  return (
    <div className="card border-danger-line p-6">
      <h2 className="font-display text-xl font-semibold">{u_.accountTitle}</h2>
      <p className="mt-2 text-ink-soft">
        {u_.accountText}
      </p>
      {error && <p role="alert" className="mt-3 text-sm text-danger">{error}</p>}
      <button onClick={run} disabled={busy} className="btn mt-4 border border-danger-line bg-danger-tint text-danger hover:bg-danger-tint">
        <Trash2 size={18} /> {busy ? u_.deleting : u_.accountTitle}
      </button>
    </div>
  );
}
