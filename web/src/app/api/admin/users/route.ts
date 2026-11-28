import { caller, fail, json } from "@/lib/server/auth";

export const runtime = "nodejs";

// Admins: everyone who has signed in, with their role and how many videos they added.
export async function GET(req: Request) {
  const c = await caller(req);
  if (!c) return fail("Please sign in again.", 401);
  if (!c.isAdmin) return fail("Admins only.", 403);
  const [profiles, uploads, roles] = await Promise.all([
    c.db.from("profiles").select("id, name, email, avatar_url, created_at").order("created_at", { ascending: false }),
    c.db.from("uploads").select("user_id, status"),
    c.db.from("user_roles").select("user_id, role"),
  ]);
  if (profiles.error || uploads.error || roles.error) return fail("Could not load the users.", 500);
  const admins = new Set(roles.data.filter((r) => r.role === "admin").map((r) => r.user_id));
  const counts: Record<string, { pending: number; approved: number; rejected: number }> = {};
  for (const u of uploads.data) {
    const k = (counts[u.user_id] ||= { pending: 0, approved: 0, rejected: 0 });
    k[u.status as "pending" | "approved" | "rejected"] += 1;
  }
  return json({
    users: profiles.data.map((p) => ({
      ...p, uploads: counts[p.id] || { pending: 0, approved: 0, rejected: 0 },
      isAdmin: admins.has(p.id), isYou: p.id === c.user.id,
    })),
  });
}
