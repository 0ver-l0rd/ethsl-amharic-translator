"use client";

import { useEffect, useState } from "react";
import { useAuth } from "@/components/AuthProvider";
import { Translator } from "@/components/Translator";
import { WordList } from "@/components/WordList";

export default function TranslatePage() {
  const { user, token, loading, signIn } = useAuth();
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

  return (
    <section className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-8 sm:px-6">
      <div>
        <p className="eyebrow">Translate</p>
        <h1 className="mt-1 font-display text-3xl font-semibold">Sign in front of your camera</h1>
        <p className="mt-2 text-ink-soft">
          Keep your head, shoulders and both hands in view, in good light. Make one sign, then lower your hands or hold
          them still for half a second.
        </p>
      </div>
      {loading ? (
        <p className="text-ink-soft">Checking your sign-in…</p>
      ) : user ? (
        <>
          <Translator token={token} />
          <WordList />
        </>
      ) : (
        <div className="card flex flex-col items-start gap-4 p-8">
          <h2 className="font-display text-2xl font-semibold">Sign in to use the translator</h2>
          <p className="text-ink-soft">We use your Google account only to know who is using it. Your video stays on your device.</p>
          {signInError && (
            <p role="alert" className="rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-800">
              Sign-in didn&apos;t work: {signInError}
            </p>
          )}
          <button onClick={() => signIn("/translate")} className="btn-primary">Sign in with Google</button>
        </div>
      )}
    </section>
  );
}
