"use client";

import { useEffect, useState } from "react";
import { ChevronDown } from "lucide-react";
import { RECOGNITION_URL } from "@/lib/config";
import { useI18n } from "@/lib/i18n";

type Word = { amharic: string; label: string; english: string; category: string };
type Phrase = { signs: string[]; amharic: string; english: string };

/** The 75 words and 26 phrases the model knows, from the recognition server. */
export function WordList() {
  const [open, setOpen] = useState(false);
  const [data, setData] = useState<{ words: Word[]; phrases: Phrase[] } | null>(null);
  const [error, setError] = useState(false);
  const { t } = useI18n();

  useEffect(() => {
    if (!open || data) return;
    fetch(`${RECOGNITION_URL}/vocabulary`).then((r) => r.json()).then(setData).catch(() => setError(true));
  }, [open, data]);

  const groups = data ? Object.entries(
    data.words.reduce<Record<string, Word[]>>((g, w) => ((g[w.category] ||= []).push(w), g), {})) : [];

  return (
    <div className="card">
      <button onClick={() => setOpen(!open)} className="flex w-full items-center justify-between px-5 py-4 text-left" aria-expanded={open}>
        <span className="font-display text-lg font-semibold">{t.words.title}</span>
        <ChevronDown className={`transition ${open ? "rotate-180" : ""}`} size={20} />
      </button>
      {open && (
        <div className="border-t border-paper-line px-5 pb-5 pt-4">
          {error && <p className="text-ink-soft">{t.words.error}</p>}
          {!data && !error && <p className="text-ink-soft">{t.words.loading}</p>}
          {groups.map(([category, words]) => (
            <div key={category} className="mb-4">
              <p className="eyebrow mb-2">{t.words.categories[category] ?? category}</p>
              <div className="flex flex-wrap gap-2">
                {words.map((w) => (
                  <span key={w.label} className="rounded-lg border border-paper-line bg-paper px-3 py-1.5 text-sm">
                    <span className="font-ethiopic text-base">{w.amharic}</span>
                    <span className="ml-2 text-ink-quiet">{w.english}</span>
                  </span>
                ))}
              </div>
            </div>
          ))}
          {data && (
            <div>
              <p className="eyebrow mb-2">{t.words.phrases}</p>
              <ul className="grid gap-2 sm:grid-cols-2">
                {data.phrases.map((p) => (
                  <li key={p.signs.join("+")} className="rounded-lg border border-paper-line bg-paper px-3 py-2 text-sm">
                    <span className="font-ethiopic">{p.signs.join(" + ")}</span> → <b className="font-ethiopic">{p.amharic}</b>
                    {p.english && <span className="ml-1 text-ink-quiet">({p.english})</span>}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
