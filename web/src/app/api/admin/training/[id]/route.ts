import { caller, fail, json } from "@/lib/server/auth";

export const runtime = "nodejs";
type Ctx = { params: Promise<{ id: string }> };

// Admins: cancel a training run that the laptop hasn't started yet.
export async function DELETE(req: Request, { params }: Ctx) {
  const c = await caller(req);
  if (!c) return fail("Please sign in again.", 401);
  if (!c.isAdmin) return fail("Admins only.", 403);
  const { id } = await params;
  const { data, error } = await c.db.from("training_runs")
    .update({ status: "cancelled", finished_at: new Date().toISOString() })
    .eq("id", id).eq("status", "queued").select("id");
  if (error) return fail("Could not cancel it.", 500);
  if (!data?.length) return fail("It has already started or finished.", 409);
  return json({ ok: true });
}
