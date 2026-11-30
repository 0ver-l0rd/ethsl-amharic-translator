"use client";

import Link from "next/link";
import { useI18n } from "@/lib/i18n";

export function Footer() {
  const { t } = useI18n();
  return (
    <footer className="border-t border-paper-line">
      <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-6 text-sm text-ink-quiet sm:flex-row sm:justify-between sm:px-6">
        <p>{t.footer}</p>
        <Link href="/privacy" className="underline underline-offset-4 hover:text-ink">{t.nav.privacy}</Link>
      </div>
    </footer>
  );
}
