// Who is calling an API route. Runs only on the server (Vercel), never in the browser.
import { createClient, type SupabaseClient, type User } from "@supabase/supabase-js";
import { SUPABASE_ANON_KEY, SUPABASE_URL } from "@/lib/config";

export type Caller = {
  user: User;
  /** Supabase as this user: the database's rules decide what they may read and change. */
  db: SupabaseClient;
  isAdmin: boolean;
};

/** The signed-in caller from the request's "Authorization: Bearer <token>" header, or null. */
export async function caller(req: Request): Promise<Caller | null> {
  const token = req.headers.get("authorization")?.replace(/^Bearer\s+/i, "").trim();
  if (!token || !SUPABASE_URL || !SUPABASE_ANON_KEY) return null;
  const db = createClient(SUPABASE_URL, SUPABASE_ANON_KEY, {
    global: { headers: { Authorization: `Bearer ${token}` } },
    auth: { persistSession: false, autoRefreshToken: false },
  });
  const { data, error } = await db.auth.getUser(token); // asks Supabase, so a forged or expired token fails
  if (error || !data.user) return null;
  const { data: admin } = await db.rpc("is_admin");
  return { user: data.user, db, isAdmin: admin === true };
}

export const json = (body: unknown, status = 200) => Response.json(body, { status });
export const fail = (message: string, status: number) => Response.json({ error: message }, { status });
