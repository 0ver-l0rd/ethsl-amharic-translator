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

/** The model file: 17 MB unpacked, 13.6 MB compressed; most of the ~16 MB first download (the browser keeps it afterwards). */
export const MODEL_BYTES = 16_877_755;

/**
 * Reports the model file's download progress. MediaPipe fetches it with XMLHttpRequest and gives no
 * progress of its own, so this listens on that request. Returns a function that stops listening.
 */
function watchModelDownload(onProgress: (loaded: number, total: number) => void): () => void {
  const open = XMLHttpRequest.prototype.open;
  XMLHttpRequest.prototype.open = function (this: XMLHttpRequest, ...args: Parameters<typeof open>) {
    if (String(args[1]).includes("holistic_solution_packed_assets.data"))
      this.addEventListener("progress", (e) => onProgress(e.loaded, e.lengthComputable ? e.total : MODEL_BYTES));
    return open.apply(this, args);
  } as typeof open;
  return () => { XMLHttpRequest.prototype.open = open; };
}

/**
 * A ready Holistic tracker. selfieMode mirrors the picture, as the local apps do (they flip each camera
 * frame before tracking), so the signer sees themselves as in a mirror.
 */
export async function createHolistic(
  onResults: (r: HolisticResults) => void,
  { lite = false, onProgress }: { lite?: boolean; onProgress?: (loaded: number, total: number) => void } = {},
): Promise<HolisticInstance> {
  await loadScript();
  const unwatch = onProgress ? watchModelDownload(onProgress) : () => {};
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
  try {
    await h.initialize();
  } finally {
    unwatch();
  }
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
