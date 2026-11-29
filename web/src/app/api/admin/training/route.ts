import { caller, fail, json } from "@/lib/server/auth";

export const runtime = "nodejs";

export type TrainingRun = {
  id: string; requested_by: string | null; requested_at: string;
  status: "queued" | "running" | "published" | "kept_old" | "nothing_new" | "failed" | "cancelled";
  step: string | null; started_at: string | null; finished_at: string | null;
  videos_added: number | null; clips_added: number | null; test_signer: string | null;
  old_accuracy: number | null; new_accuracy: number | null; message: string | null;
};

// Admins: recent training runs, when the team laptop last checked in, and how many approved
// videos are waiting to be trained on.
export async function GET(req: Request) {
  const c = await caller(req);
  if (!c) return fail("Please sign in again.", 401);
  if (!c.isAdmin) return fail("Admins only.", 403);
  const [runs, worker, waiting] = await Promise.all([
    c.db.from("training_runs").select("*").order("requested_at", { ascending: false }).limit(10),
    c.db.from("training_worker").select("last_seen").eq("id", 1).maybeSingle(),
    c.db.from("uploads").select("id", { count: "exact", head: true }).eq("status", "approved").is("synced_at", null),
  ]);
  if (runs.error) return fail("Could not load the training runs. Has supabase/migrations/0004_training.sql been run?", 500);
  return json({ runs: runs.data as TrainingRun[], workerLastSeen: worker.data?.last_seen ?? null, waiting: waiting.count ?? 0 });
}

// Admins: queue a training run (only one can be waiting or running).
export async function POST(req: Request) {
  const c = await caller(req);
  if (!c) return fail("Please sign in again.", 401);
  if (!c.isAdmin) return fail("Admins only.", 403);
  const { data, error } = await c.db.from("training_runs")
    .insert({ requested_by: c.user.id, status: "queued" }).select("*").single();
  if (error) {
    if (error.code === "23505") return fail("A training run is already waiting or running.", 409);
    return fail("Could not queue the training run.", 500);
  }
  // Wake the trainer Space if it is asleep (visiting its page does that); it then picks the run up.
  const trainer = process.env.TRAINER_URL;
  if (trainer) await fetch(trainer, { signal: AbortSignal.timeout(5000) }).catch(() => {});
  return json({ run: data }, 201);
}
