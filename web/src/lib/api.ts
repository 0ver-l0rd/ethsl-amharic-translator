// Calling our own API routes from the browser, with the visitor's sign-in token.

export async function api<T>(path: string, token: string | null, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { ...(init.headers as Record<string, string>) };
  if (token) headers.Authorization = `Bearer ${token}`;
  if (init.body && !(init.body instanceof FormData)) headers["Content-Type"] = "application/json";
  const r = await fetch(path, { ...init, headers });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || `Something went wrong (${r.status}). Please try again.`);
  return body as T;
}

export type UploadStatus = "pending" | "approved" | "rejected";

export type Upload = {
  id: string; user_id: string; label: string; amharic: string; english: string | null; new_word: boolean;
  public_id: string; duration_s: number | null; bytes: number | null; status: UploadStatus;
  review_note: string | null; reviewed_at: string | null; synced_at: string | null; created_at: string;
  links: { video: string; poster: string } | null;
};

export type Word = { amharic: string; label: string; english: string; category: string };

export const MAX_SECONDS = 180;
export const MAX_BYTES = 100 * 1024 * 1024;

export const formatDate = (iso: string) =>
  new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });

export const formatDuration = (s: number | null) =>
  s == null ? "" : s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
