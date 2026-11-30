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
