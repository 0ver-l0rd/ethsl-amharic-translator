"use client";

import Link from "next/link";
import { Camera, ShieldCheck, Hand, Volume2 } from "lucide-react";
import { useAuth } from "@/components/AuthProvider";

const STEPS = [
  { icon: ShieldCheck, title: "Sign in with Google", text: "We keep only your name and email." },
  { icon: Camera, title: "Allow the camera", text: "The video stays on your device. Only the positions of your body and hands are sent." },
  { icon: Hand, title: "Sign one word at a time", text: "Lower your hands, or hold them still, after each sign." },
  { icon: Volume2, title: "Read it and hear it", text: "The Amharic word or phrase appears and is spoken aloud." },
];

const FACTS = [
  { value: "75", label: "EthSL words" },
  { value: "26", label: "short phrases" },
  { value: "80.5%", label: "right for a person it has never seen" },
  { value: "0", label: "seconds of video stored while translating" },
];

export default function Home() {
  const { user, signIn } = useAuth();
  const start = user ? (
    <Link href="/translate" className="btn-primary">Open the translator</Link>
  ) : (
    <button onClick={() => signIn("/translate")} className="btn-primary">Sign in with Google to start</button>
  );

  return (
    <>
      <section className="mx-auto grid max-w-6xl items-center gap-10 px-4 py-12 sm:px-6 md:py-20 lg:grid-cols-[1.15fr_1fr]">
        <div className="flex flex-col gap-6">
          <p className="eyebrow">Ethiopian Sign Language → Amharic</p>
          <h1 className="font-display text-4xl font-bold leading-tight sm:text-5xl">
            Sign in front of your camera. Read and hear it in Amharic.
          </h1>
          <p className="max-w-xl text-lg text-ink-soft">
            The EthSL Translator recognises 75 everyday signs live in your browser and turns them into Amharic text and
            speech, including short phrases such as “How are you?”.
          </p>
          <div className="flex flex-wrap gap-3">{start}<Link href="/privacy" className="btn-quiet">How we handle your data</Link></div>
        </div>

        <div className="card overflow-hidden shadow-sm" aria-hidden="true">
          <div className="bg-night px-6 py-3 text-sm font-semibold text-gold">READY · raise your hands and sign</div>
          <div className="flex flex-col gap-2 p-6">
            <p className="font-ethiopic text-6xl leading-tight">እንዴት ነህ?</p>
            <p className="text-ink-soft"><span className="font-ethiopic">እንዴት + አንተ</span> · How are you?</p>
            <div className="mt-2 h-3 overflow-hidden rounded-full bg-paper-deep"><div className="h-3 w-[96%] rounded-full bg-brand" /></div>
            <p className="text-sm text-ink-quiet">96% sure</p>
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
        <p className="eyebrow">How it works</p>
        <h2 className="mt-2 font-display text-3xl font-semibold">Four steps, no installation</h2>
        <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {STEPS.map((s, i) => (
            <div key={s.title} className="card flex flex-col gap-3 p-6">
              <span className="grid h-10 w-10 place-items-center rounded-xl bg-brand-tint text-brand"><s.icon size={20} /></span>
              <p className="text-sm font-semibold text-brand">Step {i + 1}</p>
              <h3 className="font-display text-xl font-semibold">{s.title}</h3>
              <p className="text-ink-soft">{s.text}</p>
            </div>
          ))}
        </div>
        <p className="mt-8 max-w-3xl text-sm text-ink-quiet">
          Accuracy is measured on team members left out of training: 80.5% of signs right on the first guess, 93.6% among
          the top three. It can be lower for signs made differently, and it does not understand EthSL grammar or facial
          expressions. Please don’t rely on it in medical or legal situations.
        </p>
      </section>
    </>
  );
}
