"use client";

import Link from "next/link";
import { Camera, ShieldCheck, Hand, Volume2 } from "lucide-react";
import { useAuth } from "@/components/AuthProvider";
import { useI18n } from "@/lib/i18n";

const STEP_ICONS = [ShieldCheck, Camera, Hand, Volume2];
const FACT_VALUES = ["75", "26", "80.5%", "0"];

export default function Home() {
  const { user, signIn } = useAuth();
  const { t } = useI18n();
  const STEPS = t.home.steps.map(([title, text], i) => ({ icon: STEP_ICONS[i], title, text }));
  const FACTS = FACT_VALUES.map((value, i) => ({ value, label: t.home.facts[i] }));
  const start = user ? (
    <Link href="/translate" className="btn-primary">{t.home.open}</Link>
  ) : (
    <button onClick={() => signIn("/translate")} className="btn-primary">{t.home.signInToStart}</button>
  );

  return (
    <>
      <section className="mx-auto grid max-w-6xl items-center gap-10 px-4 py-12 sm:px-6 md:py-20 lg:grid-cols-[1.15fr_1fr]">
        <div className="flex flex-col gap-6">
          <p className="eyebrow">{t.home.eyebrow}</p>
          <h1 className="font-display text-4xl font-bold leading-tight sm:text-5xl">
            {t.home.title}
          </h1>
          <p className="max-w-xl text-lg text-ink-soft">
            {t.home.lead}
          </p>
          <div className="flex flex-wrap gap-3">{start}<Link href="/privacy" className="btn-quiet">{t.home.dataLink}</Link></div>
        </div>

        <div className="card overflow-hidden shadow-sm" aria-hidden="true">
          <div className="bg-night px-6 py-3 text-sm font-semibold text-gold">{t.home.demoStatus}</div>
          <div className="flex flex-col gap-2 p-6">
            <p className="font-ethiopic text-6xl leading-tight">እንዴት ነህ?</p>
            <p className="text-ink-soft"><span className="font-ethiopic">እንዴት + አንተ</span> · How are you?</p>
            <div className="mt-2 h-3 overflow-hidden rounded-full bg-paper-deep"><div className="h-3 w-[96%] rounded-full bg-brand" /></div>
            <p className="text-sm text-ink-quiet">{t.home.demoSure}</p>
          </div>
        </div>
      </section>

      <section className="border-y border-paper-line bg-paper-deep">
        <div className="mx-auto grid max-w-6xl grid-cols-2 gap-6 px-4 py-10 sm:px-6 md:grid-cols-4">
          {FACTS.map((f) => (
            <div key={f.label}>
              <p className="font-display text-4xl font-bold text-brand">{f.value}</p>
              <p className="mt-1 text-sm text-ink-soft">{f.label}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-4 py-14 sm:px-6">
        <p className="eyebrow">{t.home.howEyebrow}</p>
        <h2 className="mt-2 font-display text-3xl font-semibold">{t.home.howTitle}</h2>
        <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {STEPS.map((s, i) => (
            <div key={s.title} className="card flex flex-col gap-3 p-6">
              <span className="grid h-10 w-10 place-items-center rounded-xl bg-brand-tint text-brand"><s.icon size={20} /></span>
              <p className="text-sm font-semibold text-brand">{t.home.step(i + 1)}</p>
              <h3 className="font-display text-xl font-semibold">{s.title}</h3>
              <p className="text-ink-soft">{s.text}</p>
            </div>
          ))}
        </div>
        <p className="mt-8 max-w-3xl text-sm text-ink-quiet">{t.home.disclaimer}</p>
      </section>
    </>
  );
}
