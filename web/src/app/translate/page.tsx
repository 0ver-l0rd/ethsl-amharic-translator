"use client";

import { useAuth } from "@/components/AuthProvider";
import { SignInGate } from "@/components/SignInGate";
import { Translator } from "@/components/Translator";
import { WordList } from "@/components/WordList";

export default function TranslatePage() {
  const { token } = useAuth();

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
      <SignInGate reason="We use your Google account only to know who is using it. Your video stays on your device.">
        <Translator token={token} />
        <WordList />
      </SignInGate>
    </section>
  );
}
