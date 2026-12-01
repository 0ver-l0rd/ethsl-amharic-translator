import { useState, type CSSProperties, type SyntheticEvent } from "react";

/**
 * Opens the front camera. If the preferred size or facing mode is refused (some phones and Firefox
 * builds do), it asks again for any camera. A refused permission is not retried.
 */
export async function openCamera(): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) throw new DOMException("No camera API", "NotSupportedError");
  try {
    return await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  } catch (e) {
    const name = e instanceof DOMException ? e.name : "";
    if (name === "NotAllowedError" || name === "SecurityError") throw e;
    return navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  }
}

/**
 * Shapes a video box like the camera picture (tall on a phone held upright, wide on a laptop), no taller
 * than `maxHeight`, so the picture fills it without black bars or cropping off the hands.
 * Spread the result on the video; put `style` on the box (or the video itself when it is the box).
 */
export function useVideoShape(maxHeight = "70vh") {
  const [ratio, setRatio] = useState(16 / 9);
  const onShape = (e: SyntheticEvent<HTMLVideoElement>) => {
    const v = e.currentTarget;
    if (v.videoWidth && v.videoHeight) setRatio(v.videoWidth / v.videoHeight);
  };
  const style: CSSProperties = { aspectRatio: String(ratio), width: `min(100%, calc(${maxHeight} * ${ratio.toFixed(4)}))` };
  return { style, events: { onLoadedMetadata: onShape, onResize: onShape } };
}
