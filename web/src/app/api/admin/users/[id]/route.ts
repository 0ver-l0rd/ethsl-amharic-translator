import { caller, fail, json } from "@/lib/server/auth";

export const runtime = "nodejs";
type Ctx = { params: Promise<{ id: string }> };

// Admins: make someone an admin, or remove their admin role. The database function
// set_admin() checks again that the caller is an admin, and refuses removing yourself.
export async function PATCH(req: Request, { params }: Ctx) {
  const c = await caller(req);
  if (!c) return fail("Please sign in again.", 401);
  if (!c.isAdmin) return fail("Admins only.", 403);
  const { id } = await params;
  const b = await req.json().catch(() => null);
  if (typeof b?.admin !== "boolean") return fail("Bad request.", 400);
  if (!b.admin && id === c.user.id) return fail("You can't remove your own admin role. Ask another admin.", 400);
  const { error } = await c.db.rpc("set_admin", { target: id, make_admin: b.admin });
  if (error) return fail(error.message || "Could not change the role.", error.code === "42501" ? 403 : 400);
  return json({ ok: true, admin: b.admin });
}
