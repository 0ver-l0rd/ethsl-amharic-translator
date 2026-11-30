import { caller, fail, json } from "@/lib/server/auth";
import { cloudinaryReady, deleteVideo } from "@/lib/server/cloudinary";

export const runtime = "nodejs";

// "Delete my account": every video in Cloudinary, then the sign-in, profile, role and upload records.
export async function DELETE(req: Request) {
  const c = await caller(req);
  if (!c) return fail("Please sign in again.", 401);
  const { data: rows, error } = await c.db.from("uploads").select("public_id, status").eq("user_id", c.user.id);
  if (error) return fail("Could not load your uploads.", 500);
  if (rows.some((r) => r.status !== "rejected") && !cloudinaryReady)
    return fail("Video deletion isn't set up yet. Please try again later.", 503);
  for (const r of rows) {
    if (r.status === "rejected") continue; // already deleted from Cloudinary
    try { await deleteVideo(r.public_id); } catch { return fail("Could not delete a video. Please try again.", 502); }
  }
  const { error: e2 } = await c.db.rpc("delete_my_account");
  if (e2) return fail("Your videos are deleted, but the account could not be. Please try again.", 500);
  return json({ ok: true });
}
