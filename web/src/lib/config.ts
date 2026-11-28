// Settings come from environment variables (see .env.example). NEXT_PUBLIC_ ones reach the browser.

export const RECOGNITION_URL = (process.env.NEXT_PUBLIC_RECOGNITION_URL || "http://localhost:8000").replace(/\/$/, "");

export const SUPABASE_URL = process.env.NEXT_PUBLIC_SUPABASE_URL || "";
// The public browser key: "publishable" in new Supabase projects, "anon" in older ones.
export const SUPABASE_ANON_KEY =
  process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY || process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY || "";

// Local development without Supabase: everyone counts as signed in. Never set this in production.
export const AUTH_DISABLED = process.env.NEXT_PUBLIC_AUTH_DISABLED === "1" || !SUPABASE_URL || !SUPABASE_ANON_KEY;

export const translateSocketUrl = (token: string | null) =>
  `${RECOGNITION_URL.replace(/^http/, "ws")}/ws/translate${token ? `?token=${encodeURIComponent(token)}` : ""}`;
