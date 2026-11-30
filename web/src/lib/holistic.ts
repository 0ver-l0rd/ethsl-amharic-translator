// MediaPipe Holistic in the browser: the same version and settings that matched the Python tracker
// in the accuracy check of 28 November 2026 (experiments/browser_mediapipe_2026-11-28).

export const HOLISTIC_VERSION = "0.5.1675471629";
const CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/holistic@${HOLISTIC_VERSION}`;

export type Landmark = { x: number; y: number; z: number; visibility?: number };
export type HolisticResults = {
  image: CanvasImageSource;
  poseLandmarks?: Landmark[];
  leftHandLandmarks?: Landmark[];
  rightHandLandmarks?: Landmark[];
};
type HolisticInstance = {
  setOptions(o: Record<string, unknown>): void;
  onResults(cb: (r: HolisticResults) => void): void;
  initialize(): Promise<void>;
  send(input: { image: HTMLVideoElement | HTMLCanvasElement }): Promise<void>;
  close(): Promise<void>;
};
declare global {
  interface Window { Holistic?: new (c: { locateFile: (f: string) => string }) => HolisticInstance }
}

export const FEATURES = 258;

function loadScript(): Promise<void> {
  if (window.Holistic) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = `${CDN}/holistic.js`;
    s.crossOrigin = "anonymous";
    s.onload = () => resolve();
    s.onerror = () => reject(new Error("Could not load the hand-tracking library."));
    document.head.appendChild(s);
  });
}

/**
 * A ready Holistic tracker. selfieMode mirrors the picture, as the local apps do (they flip each camera
 * frame before tracking), so the signer sees themselves as in a mirror.
 */
export async function createHolistic(onResults: (r: HolisticResults) => void, lite = false): Promise<HolisticInstance> {
  await loadScript();
  const h = new window.Holistic!({ locateFile: (f) => `${CDN}/${f}` });
  h.setOptions({
    modelComplexity: lite ? 0 : 1,
    smoothLandmarks: true,
    enableSegmentation: false,
    refineFaceLandmarks: false,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5,
    selfieMode: true,
  });
  h.onResults(onResults);
  await h.initialize();
  return h;
}

/** The 258 numbers in the Python extractor's layout: pose 33 x (x, y, z, visibility), left hand, right hand 21 x (x, y, z). */
export function toFeatures(r: HolisticResults): Float32Array {
  const out = new Float32Array(FEATURES);
  let i = 0;
  for (let k = 0; k < 33; k++) {
    const p = r.poseLandmarks?.[k];
    out[i++] = p?.x ?? 0; out[i++] = p?.y ?? 0; out[i++] = p?.z ?? 0; out[i++] = p?.visibility ?? 0;
  }
  for (const hand of [r.leftHandLandmarks, r.rightHandLandmarks]) {
    for (let k = 0; k < 21; k++) {
      const p = hand?.[k];
      out[i++] = p?.x ?? 0; out[i++] = p?.y ?? 0; out[i++] = p?.z ?? 0;
    }
  }
  return out;
}

/** One frame for the server: float64 time in seconds, then the 258 float32 numbers, little-endian. */
export function packFrame(t: number, f: Float32Array): ArrayBuffer {
  const buf = new ArrayBuffer(8 + 4 * FEATURES);
  const view = new DataView(buf);
  view.setFloat64(0, t, true);
  for (let k = 0; k < FEATURES; k++) view.setFloat32(8 + 4 * k, f[k], true);
  return buf;
}

const HAND_LINKS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const ARM_LINKS = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24]];

/** Draw the camera picture and the tracked arms and hands. */
/** Draws the camera picture. With `lines`, also the tracked arms and hands (off on the site: people found them distracting). */
export function drawResults(ctx: CanvasRenderingContext2D, r: HolisticResults, lines = false) {
  const { width: w, height: h } = ctx.canvas;
  ctx.drawImage(r.image, 0, 0, w, h);
  if (!lines) return;
  const line = (pts: Landmark[] | undefined, links: number[][], color: string, width: number) => {
    if (!pts) return;
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = "round";
    for (const [a, b] of links) {
      if (!pts[a] || !pts[b]) continue;
      ctx.beginPath(); ctx.moveTo(pts[a].x * w, pts[a].y * h); ctx.lineTo(pts[b].x * w, pts[b].y * h); ctx.stroke();
    }
  };
  line(r.poseLandmarks, ARM_LINKS, "rgba(246,243,236,0.75)", 3);
  line(r.leftHandLandmarks, HAND_LINKS, "#E3A72F", 3);
  line(r.rightHandLandmarks, HAND_LINKS, "#4FB3AF", 3);
}
