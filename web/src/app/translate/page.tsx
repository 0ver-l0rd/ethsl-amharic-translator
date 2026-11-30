"use client";

import { useAuth } from "@/components/AuthProvider";
import { SignInGate } from "@/components/SignInGate";
import { Translator } from "@/components/Translator";
import { WordList } from "@/components/WordList";
import { useI18n } from "@/lib/i18n";

export default function TranslatePage() {
  const { token } = useAuth();
  const { t } = useI18n();

  return (
    <section className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-8 sm:px-6">
      <div>
        <p className="eyebrow">{t.translate.eyebrow}</p>
        <h1 className="mt-1 font-display text-3xl font-semibold">{t.translate.title}</h1>
        <p className="mt-2 text-ink-soft">
          {t.translate.lead}
        </p>
      </div>
      <SignInGate reason={t.translate.gate}>
        <Translator token={token} />
        <WordList />
      </SignInGate>
    </section>
  );
}
