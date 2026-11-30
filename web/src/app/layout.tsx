import type { Metadata, Viewport } from "next";
import { Inter, Noto_Sans_Ethiopic, Space_Grotesk } from "next/font/google";
import "./globals.css";
import { AuthProvider } from "@/components/AuthProvider";
import { Header } from "@/components/Header";
import { THEME_SCRIPT } from "@/components/ThemeToggle";

const inter = Inter({ subsets: ["latin"], variable: "--font-inter", display: "swap" });
const grotesk = Space_Grotesk({ subsets: ["latin"], variable: "--font-grotesk", display: "swap" });
const ethiopic = Noto_Sans_Ethiopic({ subsets: ["ethiopic"], weight: ["400", "600"], variable: "--font-ethiopic", display: "swap" });

export const metadata: Metadata = {
  title: "EthSL Translator",
  description: "Ethiopian Sign Language signs to Amharic text and speech, live in your browser.",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#F6F3EC" },
    { media: "(prefers-color-scheme: dark)", color: "#0D1521" },
  ],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${inter.variable} ${grotesk.variable} ${ethiopic.variable}`} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body className="min-h-screen font-sans">
        <AuthProvider>
          <Header />
          <main>{children}</main>
          <footer className="border-t border-paper-line">
            <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-6 text-sm text-ink-quiet sm:flex-row sm:justify-between sm:px-6">
              <p>A HiLCoE senior project. It recognises 75 words and is not a replacement for an interpreter.</p>
              <a href="/privacy" className="underline underline-offset-4 hover:text-ink">Privacy</a>
            </div>
          </footer>
        </AuthProvider>
      </body>
    </html>
  );
}
