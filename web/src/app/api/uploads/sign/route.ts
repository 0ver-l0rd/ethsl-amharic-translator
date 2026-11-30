import { caller, fail, json } from "@/lib/server/auth";
import { cloudinaryReady, signUpload } from "@/lib/server/cloudinary";

export const runtime = "nodejs";
const MAX_PENDING = 10; // per person, so one account can't fill the free storage

// Step 1 of adding a video: a one-time permission to upload one video into the caller's own folder.
export async function POST(req: Request) {
  const c = await caller(req);
  if (!c) return fail("Please sign in again.", 401);
  if (!cloudinaryReady) return fail("Video uploads aren't set up yet.", 503);
  const { count } = await c.db.from("uploads").select("id", { count: "exact", head: true })
    .eq("user_id", c.user.id).eq("status", "pending");
  if ((count ?? 0) >= MAX_PENDING)
    return fail(`You have ${MAX_PENDING} videos waiting for review. Please wait until the team has looked at them.`, 429);
  return json(signUpload(c.user.id));
}
