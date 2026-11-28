"use client";

import { useAuth } from "@/components/AuthProvider";
import { Translator } from "@/components/Translator";
import { WordList } from "@/components/WordList";

export default function TranslatePage() {
  const { user, token, loading, signIn } = useAuth();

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
          <button onClick={() => signIn("/translate")} className="btn-primary">Sign in with Google</button>
        </div>
      )}
    </section>
  );
}
