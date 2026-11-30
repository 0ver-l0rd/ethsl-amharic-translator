"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { LogOut, Menu, X } from "lucide-react";
import { useAuth } from "./AuthProvider";
import { Logo } from "./Logo";
import { ThemeToggle } from "./ThemeToggle";
import { LanguageToggle, useI18n, type Messages } from "@/lib/i18n";

// "signed": shown only when signed in; "admin": only to admins.
const NAV: { href: string; key: keyof Messages["nav"]; show?: "signed" | "admin" }[] = [
  { href: "/translate", key: "translate" },
  { href: "/contribute", key: "contribute" },
  { href: "/uploads", key: "uploads", show: "signed" },
  { href: "/admin", key: "admin", show: "admin" },
  { href: "/privacy", key: "privacy" },
];

export function Header() {
  const { user, role, signIn, signOut, loading } = useAuth();
  const path = usePathname();
  const [open, setOpen] = useState(false);
  const { t } = useI18n();
  const nav = NAV.filter((n) => !n.show || (n.show === "signed" ? Boolean(user) : role === "admin"));

  return (
    <header className="sticky top-0 z-30 border-b border-paper-line bg-paper/90 backdrop-blur">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4 sm:px-6">
        <Link href="/" className="flex items-center gap-2">
          <Logo size={36} />
          <span className="font-display text-lg font-semibold">EthSL Translator</span>
        </Link>

        <nav className="hidden items-center gap-1 md:flex">
          {nav.map((n) => (
            <Link key={n.href} href={n.href}
              className={`rounded-lg px-3 py-2 text-sm font-medium ${path === n.href ? "bg-paper-deep text-ink" : "text-ink-soft hover:text-ink"}`}>
              {t.nav[n.key]}
            </Link>
          ))}
          <LanguageToggle />
          <ThemeToggle />
          <div className="ml-1">
            {loading ? null : user ? (
              <div className="flex items-center gap-3">
                {role === "admin" && (
                  <span className="rounded-full bg-gold/20 px-2.5 py-1 text-xs font-semibold uppercase tracking-wide text-ink">{t.nav.admin}</span>
                )}
                {user.avatar ? (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img src={user.avatar} alt="" className="h-8 w-8 rounded-full" referrerPolicy="no-referrer" />
                ) : (
                  <span className="grid h-8 w-8 place-items-center rounded-full bg-brand-tint text-sm font-semibold text-brand">{user.name[0]}</span>
                )}
                <button onClick={signOut} className="rounded-lg p-2 text-ink-soft hover:bg-paper-deep hover:text-ink" aria-label={t.header.signOut}>
                  <LogOut size={18} />
                </button>
              </div>
            ) : (
              <button onClick={() => signIn()} className="btn-primary px-4 py-2 text-sm">{t.header.signIn}</button>
            )}
          </div>
        </nav>

        <button className="rounded-lg p-2 md:hidden" onClick={() => setOpen(!open)} aria-label={t.header.menu} aria-expanded={open}>
          {open ? <X size={22} /> : <Menu size={22} />}
        </button>
      </div>

      {open && (
        <div className="border-t border-paper-line bg-paper px-4 pb-4 md:hidden">
          {nav.map((n) => (
            <Link key={n.href} href={n.href} onClick={() => setOpen(false)} className="block rounded-lg px-3 py-3 font-medium">
              {t.nav[n.key]}
            </Link>
          ))}
          {user && role === "admin" && (
            <p className="px-3 py-2 text-xs font-semibold uppercase tracking-wide text-ink-soft">{t.header.signedInAdmin}</p>
          )}
          <LanguageToggle withLabel />
          <ThemeToggle withLabel />
          {user ? (
            <button onClick={signOut} className="btn-quiet mt-2 w-full">{t.header.signOut}</button>
          ) : (
            <button onClick={() => signIn()} className="btn-primary mt-2 w-full">{t.header.signIn}</button>
          )}
        </div>
      )}
    </header>
  );
}
