"use client";

import { useState } from "react";

type Lang = "en" | "am";

const TEXT: Record<Lang, { eyebrow: string; title: string; lead: string; items: [string, string][] }> = {
  en: {
    eyebrow: "Privacy",
    title: "How we handle your data",
    lead: "We keep as little as we can. Here is everything we store and why.",
    items: [
      ["While you translate", "Your camera picture never leaves your device. Your browser finds the positions of your body and hands and sends only those numbers to our recognition server, which does not store them."],
      ["Your account", "When you sign in with Google we keep your name, email address, photo and an internal user ID, so we know who added a video and who is on the team."],
      ["Videos you add", "A video is stored privately in Cloudinary, and only after you tick the consent box. Only you and the team can watch it. When it is used to train the model it carries an anonymous code such as c01, never your name. A rejected video is deleted straight away."],
      ["Deleting your data", "Delete any of your videos at any time on “My uploads”. “Delete my account” there deletes all your videos and your sign-in. Copies the team already took for training are deleted the next time the team updates its training data; a model trained before that can’t unlearn them."],
      ["The model and data", "The trained model and the data it learned from are not shared. Some of that data was provided by other researchers for academic use only."],
      ["Services we use", "Google (sign-in), Supabase (accounts and upload records), Cloudinary (videos), Hugging Face (the recognition server) and Vercel (this website)."],
    ],
  },
  am: {
    eyebrow: "ግላዊነት",
    title: "ውሂብዎን እንዴት እንደምንይዝ",
    lead: "የምንችለውን ያህል ትንሽ ብቻ እናስቀምጣለን። የምናስቀምጠው ሁሉና ምክንያቱ ይኸውና።",
    items: [
      ["በሚተረጉሙበት ጊዜ", "የካሜራዎ ምስል ከመሣሪያዎ አይወጣም። አሳሽዎ የሰውነትዎንና የእጆችዎን ቦታዎች ያገኛል፤ እነዚያን ቁጥሮች ብቻ ወደ መለያ አገልጋያችን ይልካል። አገልጋዩ አያስቀምጣቸውም።"],
      ["መለያዎ", "በጉግል ሲገቡ ስምዎን፣ የኢሜይል አድራሻዎን፣ ፎቶዎንና የውስጥ መለያ ቁጥርን እናስቀምጣለን፤ ቪዲዮ ማን እንደጨመረና ማን የቡድኑ አባል እንደሆነ ለማወቅ።"],
      ["የሚጨምሯቸው ቪዲዮዎች", "ቪዲዮ የሚቀመጠው የፈቃድ ሳጥኑን ምልክት ካደረጉ በኋላ ብቻ ነው፤ በCloudinary በግል ይቀመጣል። ሊያዩት የሚችሉት እርስዎና ቡድኑ ብቻ ናቸው። ሞዴሉን ለማሰልጠን ሲውል እንደ c01 ያለ ስም-አልባ ኮድ ይይዛል እንጂ ስምዎን አይይዝም። ውድቅ የተደረገ ቪዲዮ ወዲያውኑ ይሰረዛል።"],
      ["ውሂብዎን መሰረዝ", "ማንኛውንም ቪዲዮዎን በማንኛውም ጊዜ በ«የእኔ ቪዲዮዎች» (My uploads) ገጽ ላይ መሰረዝ ይችላሉ። እዚያው ያለው «መለያዬን ሰርዝ» ሁሉንም ቪዲዮዎችዎንና መለያዎን ይሰርዛል። ቡድኑ ለሥልጠና የወሰዳቸው ቅጂዎች ቡድኑ የሥልጠና ውሂቡን በሚያዘምንበት በሚቀጥለው ጊዜ ይሰረዛሉ፤ ከዚያ በፊት የሰለጠነ ሞዴል ግን የተማረውን ሊረሳ አይችልም።"],
      ["ሞዴሉና ውሂቡ", "የሰለጠነው ሞዴልና የተማረበት ውሂብ ለማንም አይጋሩም። ከዚህ ውሂብ ከፊሉ በሌሎች ተመራማሪዎች ለትምህርታዊ አገልግሎት ብቻ የተሰጠ ነው።"],
      ["የምንጠቀምባቸው አገልግሎቶች", "Google (መግቢያ)፣ Supabase (መለያዎችና የቪዲዮ መዝገቦች)፣ Cloudinary (ቪዲዮዎች)፣ Hugging Face (የምልክት መለያ አገልጋይ) እና Vercel (ይህ ድረ-ገጽ)።"],
    ],
  },
};

export default function Privacy() {
  const [lang, setLang] = useState<Lang>("en");
  const t = TEXT[lang];
  return (
    <section className="mx-auto max-w-3xl px-4 py-12 sm:px-6" lang={lang}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className={`eyebrow ${lang === "am" ? "tracking-normal" : ""}`}>{t.eyebrow}</p>
        <div className="flex gap-1 rounded-xl bg-paper-deep p-1" role="group" aria-label="Language">
          {(["en", "am"] as Lang[]).map((l) => (
            <button key={l} onClick={() => setLang(l)} aria-pressed={lang === l}
              className={`rounded-lg px-3 py-1.5 text-sm font-semibold ${lang === l ? "bg-paper-card text-ink shadow-sm" : "text-ink-soft"}`}>
              {l === "en" ? "English" : "አማርኛ"}
            </button>
          ))}
        </div>
      </div>
      <h1 className="mt-2 font-display text-4xl font-bold">{t.title}</h1>
      <p className="mt-4 text-lg text-ink-soft">{t.lead}</p>
      <div className="mt-8 flex flex-col gap-4">
        {t.items.map(([title, text]) => (
          <div key={title} className="card p-6">
            <h2 className="font-display text-xl font-semibold">{title}</h2>
            <p className="mt-2 text-ink-soft">{text}</p>
          </div>
        ))}
      </div>
    </section>
  );
}
