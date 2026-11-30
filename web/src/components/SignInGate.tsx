"use client";

import { useEffect, useState, type ReactNode } from "react";
import { usePathname } from "next/navigation";
import { useAuth } from "./AuthProvider";

/** Shows its children only to signed-in visitors (and, with `admin`, only to admins). */
export function SignInGate({ children, admin = false, reason }: { children: ReactNode; admin?: boolean; reason: string }) {
  const { user, role, loading, signIn } = useAuth();
  const path = usePathname();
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

  if (loading) return <p className="text-ink-soft">Checking your sign-in…</p>;
  if (!user)
    return (
      <div className="card flex flex-col items-start gap-4 p-8">
        <h2 className="font-display text-2xl font-semibold">Sign in to continue</h2>
        <p className="text-ink-soft">{reason}</p>
        {signInError && (
          <p role="alert" className="rounded-lg border border-danger-line bg-danger-tint px-4 py-3 text-sm text-danger">
            Sign-in didn&apos;t work: {signInError}
          </p>
        )}
        <button onClick={() => signIn(path)} className="btn-primary">Sign in with Google</button>
      </div>
    );
  if (admin && role !== "admin")
    return (
      <div className="card p-8">
        <h2 className="font-display text-2xl font-semibold">Team only</h2>
        <p className="mt-2 text-ink-soft">This page is for the EthSL Translator team.</p>
      </div>
    );
  return <>{children}</>;
}

export function StatusBadge({ status }: { status: "pending" | "approved" | "rejected" }) {
  const style = {
    pending: "bg-gold-tint text-ink",
    approved: "bg-brand-tint text-brand-dark",
    rejected: "bg-danger-tint text-danger",
  }[status];
  const text = { pending: "Waiting for review", approved: "Approved", rejected: "Rejected" }[status];
  return <span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${style}`}>{text}</span>;
}
