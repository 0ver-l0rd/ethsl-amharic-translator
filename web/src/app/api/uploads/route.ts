import { caller, fail, json } from "@/lib/server/auth";
import { MAX_BYTES, MAX_SECONDS, cloudinaryReady, deleteVideo, userFolder, videoInfo, videoLinks } from "@/lib/server/cloudinary";

export const runtime = "nodejs";

const LABEL = /^[a-z][a-z0-9_]{0,39}$/;
const COLUMNS = "id, user_id, label, amharic, english, new_word, public_id, duration_s, bytes, status, review_note, reviewed_at, synced_at, created_at";

export type UploadRow = {
  id: string; user_id: string; label: string; amharic: string; english: string | null; new_word: boolean;
  public_id: string; duration_s: number | null; bytes: number | null;
  status: "pending" | "approved" | "rejected"; review_note: string | null;
  reviewed_at: string | null; synced_at: string | null; created_at: string;
};

// The caller's uploads, or (admins, ?all=1) everyone's, newest first, with signed links to play them.
export async function GET(req: Request) {
  const c = await caller(req);
  if (!c) return fail("Please sign in again.", 401);
  const params = new URL(req.url).searchParams;
  const all = params.get("all") === "1";
  if (all && !c.isAdmin) return fail("Admins only.", 403);
  let q = c.db.from("uploads").select(COLUMNS).order("created_at", { ascending: false }).limit(200);
  if (!all) q = q.eq("user_id", c.user.id);
  const status = params.get("status");
  if (status && ["pending", "approved", "rejected"].includes(status)) q = q.eq("status", status);
  const { data, error } = await q;
  if (error) return fail("Could not load the uploads.", 500);
  const rows = (data as UploadRow[]).map((u) => ({
    ...u,
    links: cloudinaryReady && u.status !== "rejected" ? videoLinks(u.public_id) : null,
  }));
  return json({ uploads: rows });
}

// Step 2 of adding a video: record it once Cloudinary has it.
export async function POST(req: Request) {
  const c = await caller(req);
  if (!c) return fail("Please sign in again.", 401);
  if (!cloudinaryReady) return fail("Video uploads aren't set up yet.", 503);
  const b = await req.json().catch(() => null);
  if (!b || typeof b !== "object") return fail("Bad request.", 400);

  const publicId = String(b.public_id || "");
  if (!publicId.startsWith(`${userFolder(c.user.id)}/`)) return fail("That video isn't yours.", 403);
  const label = String(b.label || "").trim().toLowerCase();
  const amharic = String(b.amharic || "").trim();
  const english = String(b.english || "").trim() || null;
  if (b.consent !== true) return fail("Please tick the consent box.", 400);
  if (!LABEL.test(label) || !amharic || amharic.length > 60 || (english && english.length > 80))
    return fail("Please pick a word, or fill in the new word's Amharic and English.", 400);

  const info = await videoInfo(publicId);
  if (!info) return fail("The video didn't arrive. Please try again.", 400);
  if (info.duration > MAX_SECONDS || info.bytes > MAX_BYTES) {
    await deleteVideo(publicId).catch(() => {});
    return fail(`Videos can be at most ${MAX_SECONDS / 60} minutes and ${MAX_BYTES / 1024 / 1024} MB.`, 413);
  }

  const { data, error } = await c.db.from("uploads").insert({
    user_id: c.user.id, label, amharic, english, new_word: b.new_word === true,
    public_id: publicId, duration_s: info.duration, bytes: info.bytes, consent: true,
  }).select(COLUMNS).single();
  if (error) {
    await deleteVideo(publicId).catch(() => {});
    return fail("Could not save the upload. Please try again.", 500);
  }
  return json({ upload: data }, 201);
}
