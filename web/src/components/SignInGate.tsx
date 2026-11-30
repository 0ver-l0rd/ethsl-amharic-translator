"use client";

import { useEffect, useState, type ReactNode } from "react";
import { usePathname } from "next/navigation";
import { useAuth } from "./AuthProvider";
import { useI18n } from "@/lib/i18n";

/** Shows its children only to signed-in visitors (and, with `admin`, only to admins). */
export function SignInGate({ children, admin = false, reason }: { children: ReactNode; admin?: boolean; reason: string }) {
  const { user, role, loading, signIn } = useAuth();
  const path = usePathname();
  const { t } = useI18n();
  const [signInError, setSignInError] = useState<string | null>(null);

  useEffect(() => {
    // From our callback (?signin_error=), or from Supabase directly after a # (it keeps that part on redirects).
    const hash = new URLSearchParams(window.location.hash.slice(1));
    setSignInError(
      new URLSearchParams(window.location.search).get("signin_error") ||
        hash.get("error_description") ||
        hash.get("error"),
    );
  }, []);

  if (loading) return <p className="text-ink-soft">{t.gate.checking}</p>;
  if (!user)
    return (
      <div className="card flex flex-col items-start gap-4 p-8">
        <h2 className="font-display text-2xl font-semibold">{t.gate.title}</h2>
        <p className="text-ink-soft">{reason}</p>
        {signInError && (
          <p role="alert" className="rounded-lg border border-danger-line bg-danger-tint px-4 py-3 text-sm text-danger">
            {t.gate.failed(signInError)}
          </p>
        )}
        <button onClick={() => signIn(path)} className="btn-primary">{t.header.signIn}</button>
      </div>
    );
  if (admin && role !== "admin")
    return (
      <div className="card p-8">
        <h2 className="font-display text-2xl font-semibold">{t.gate.teamTitle}</h2>
        <p className="mt-2 text-ink-soft">{t.gate.teamText}</p>
      </div>
    );
  return <>{children}</>;
}

export function StatusBadge({ status }: { status: "pending" | "approved" | "rejected" }) {
  const { t } = useI18n();
  const style = {
    pending: "bg-gold-tint text-ink",
    approved: "bg-brand-tint text-brand-dark",
    rejected: "bg-danger-tint text-danger",
  }[status];
  const text = t.status[status];
  return <span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${style}`}>{text}</span>;
}
