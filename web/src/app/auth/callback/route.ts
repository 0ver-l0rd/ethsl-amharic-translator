import { NextResponse, type NextRequest } from "next/server";
import { createServerClient } from "@supabase/ssr";
import { SUPABASE_ANON_KEY, SUPABASE_URL } from "@/lib/config";

// Google sends the visitor back here with a one-time code; Supabase turns it into a session cookie.
export async function GET(request: NextRequest) {
  const url = new URL(request.url);
  const code = url.searchParams.get("code");
  const next = url.searchParams.get("next") || "/translate";
  const safeNext = next.startsWith("/") && !next.startsWith("//") ? next : "/translate";
  const response = NextResponse.redirect(new URL(safeNext, url.origin));
  if (code && SUPABASE_URL && SUPABASE_ANON_KEY) {
    const sb = createServerClient(SUPABASE_URL, SUPABASE_ANON_KEY, {
      cookies: {
        getAll: () => request.cookies.getAll(),
        setAll: (cookies) => cookies.forEach(({ name, value, options }) => response.cookies.set(name, value, options)),
      },
    });
    const { error } = await sb.auth.exchangeCodeForSession(code);
    if (error) return NextResponse.redirect(new URL("/?signin=failed", url.origin));
  }
  return response;
}
