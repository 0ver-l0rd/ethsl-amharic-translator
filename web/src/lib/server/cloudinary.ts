// Cloudinary on the server only: the API secret never reaches a browser.
// Videos are uploaded as "authenticated" assets, so they can be played only through
// signed links that this server hands to the uploader or an admin.
import { randomUUID } from "crypto";
import { v2 as cloudinary } from "cloudinary";

const CLOUD_NAME = process.env.CLOUDINARY_CLOUD_NAME || "";
const API_KEY = process.env.CLOUDINARY_API_KEY || "";
const API_SECRET = process.env.CLOUDINARY_API_SECRET || "";

export const cloudinaryReady = Boolean(CLOUD_NAME && API_KEY && API_SECRET);
cloudinary.config({ cloud_name: CLOUD_NAME, api_key: API_KEY, api_secret: API_SECRET, secure: true });

export const MAX_SECONDS = 180;
export const MAX_BYTES = 100 * 1024 * 1024; // the free Cloudinary plan's largest video
const VIDEO = { resource_type: "video", type: "authenticated" } as const;

/** Each user's videos live in their own folder; the database checks this too. */
export const userFolder = (userId: string) => `ethsl/uploads/${userId}`;

/** Everything the browser needs to upload one video straight to Cloudinary. */
export function signUpload(userId: string) {
  const timestamp = Math.round(Date.now() / 1000);
  const params = { public_id: `${userFolder(userId)}/${randomUUID()}`, timestamp, type: "authenticated" };
  const signature = cloudinary.utils.api_sign_request(params, API_SECRET);
  return {
    url: `https://api.cloudinary.com/v1_1/${CLOUD_NAME}/video/upload`,
    fields: { ...params, api_key: API_KEY, signature },
  };
}

/** The uploaded video's facts, or null if it isn't there. */
export async function videoInfo(publicId: string): Promise<{ duration: number; bytes: number } | null> {
  try {
    const r = await cloudinary.api.resource(publicId, VIDEO);
    return { duration: Number(r.duration) || 0, bytes: Number(r.bytes) || 0 };
  } catch {
    return null;
  }
}

/** Signed links to play the video (as MP4, which every browser plays) and a still for lists. */
export function videoLinks(publicId: string) {
  return {
    video: cloudinary.url(publicId, { ...VIDEO, sign_url: true, format: "mp4" }),
    poster: cloudinary.url(publicId, {
      ...VIDEO, sign_url: true, format: "jpg",
      transformation: [{ start_offset: "1", width: 480, crop: "limit" }],
    }),
  };
}

export async function deleteVideo(publicId: string): Promise<void> {
  await cloudinary.uploader.destroy(publicId, { ...VIDEO, invalidate: true });
}
