import { caller, fail, json } from "@/lib/server/auth";
import { cloudinaryReady, deleteVideo } from "@/lib/server/cloudinary";

export const runtime = "nodejs";
type Ctx = { params: Promise<{ id: string }> };

// Delete one upload (its owner or an admin): the video in Cloudinary, then the record.
export async function DELETE(req: Request, { params }: Ctx) {
  const c = await caller(req);
  if (!c) return fail("Please sign in again.", 401);
  const { id } = await params;
  // The database only shows this row to its owner or an admin.
  const { data: row } = await c.db.from("uploads").select("id, public_id, status").eq("id", id).maybeSingle();
  if (!row) return fail("Upload not found.", 404);
  if (cloudinaryReady && row.status !== "rejected") {
    try { await deleteVideo(row.public_id); } catch { return fail("Could not delete the video. Please try again.", 502); }
  }
  const { error } = await c.db.from("uploads").delete().eq("id", id);
  if (error) return fail("Could not delete the record.", 500);
  return json({ ok: true });
}

// Admins: approve or reject an upload. A rejected video is deleted from Cloudinary.
export async function PATCH(req: Request, { params }: Ctx) {
  const c = await caller(req);
  if (!c) return fail("Please sign in again.", 401);
  if (!c.isAdmin) return fail("Admins only.", 403);
  const { id } = await params;
  const b = await req.json().catch(() => ({}));
  const status = b?.status;
  if (!["approved", "rejected", "pending"].includes(status)) return fail("Bad status.", 400);
  const note = typeof b?.note === "string" ? b.note.trim().slice(0, 300) || null : null;

  const { data: row } = await c.db.from("uploads").select("id, public_id, status").eq("id", id).maybeSingle();
  if (!row) return fail("Upload not found.", 404);
  if (row.status === "rejected" && status !== "rejected") return fail("This video was deleted when it was rejected.", 409);
  if (status === "rejected" && cloudinaryReady) {
    try { await deleteVideo(row.public_id); } catch { return fail("Could not delete the video. Please try again.", 502); }
  }
  const { data, error } = await c.db.from("uploads").update({
    status, review_note: note,
    reviewed_by: status === "pending" ? null : c.user.id,
    reviewed_at: status === "pending" ? null : new Date().toISOString(),
  }).eq("id", id).select("id, status, review_note, reviewed_at").single();
  if (error) return fail("Could not save the review.", 500);
  return json({ upload: data });
}
