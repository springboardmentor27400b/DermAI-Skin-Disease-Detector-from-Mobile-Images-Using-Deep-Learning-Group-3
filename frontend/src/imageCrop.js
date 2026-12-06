export const FULL_IMAGE_CROP = Object.freeze({ x: 0, y: 0, width: 1, height: 1 });

export function resizeCropAroundCenter(crop, zoomRatio) {
  const ratio = Number(zoomRatio);
  if (!Number.isFinite(ratio) || ratio <= 0) return crop;
  const width = Math.min(1, crop.width / ratio);
  const height = Math.min(1, crop.height / ratio);
  const centerX = crop.x + crop.width / 2;
  const centerY = crop.y + crop.height / 2;
  return {
    x: Math.max(0, Math.min(1 - width, centerX - width / 2)),
    y: Math.max(0, Math.min(1 - height, centerY - height / 2)),
    width,
    height,
  };
}

export function moveCrop(crop, deltaX, deltaY) {
  const dx = Number.isFinite(deltaX) ? deltaX : 0;
  const dy = Number.isFinite(deltaY) ? deltaY : 0;
  return {
    ...crop,
    x: Math.max(0, Math.min(1 - crop.width, crop.x + dx)),
    y: Math.max(0, Math.min(1 - crop.height, crop.y + dy)),
  };
}

export function resizeCrop(crop, handle, deltaX, deltaY, minWidth = 0.04, minHeight = 0.04) {
  const dx = Number.isFinite(deltaX) ? deltaX : 0;
  const dy = Number.isFinite(deltaY) ? deltaY : 0;
  const leftHandle = handle.includes("w");
  const rightHandle = handle.includes("e");
  const topHandle = handle.includes("n");
  const bottomHandle = handle.includes("s");
  let left = crop.x;
  let top = crop.y;
  let right = crop.x + crop.width;
  let bottom = crop.y + crop.height;

  if (leftHandle) left = Math.max(0, Math.min(right - minWidth, left + dx));
  if (rightHandle) right = Math.min(1, Math.max(left + minWidth, right + dx));
  if (topHandle) top = Math.max(0, Math.min(bottom - minHeight, top + dy));
  if (bottomHandle) bottom = Math.min(1, Math.max(top + minHeight, bottom + dy));

  return { x: left, y: top, width: right - left, height: bottom - top };
}

export function getCropPixelBounds(sourceWidth, sourceHeight, crop) {
  if (!Number.isInteger(sourceWidth) || !Number.isInteger(sourceHeight) || sourceWidth < 1 || sourceHeight < 1) {
    throw new Error("The image dimensions are invalid.");
  }
  const left = Math.max(0, Math.min(1, crop.x));
  const top = Math.max(0, Math.min(1, crop.y));
  const right = Math.max(left, Math.min(1, crop.x + crop.width));
  const bottom = Math.max(top, Math.min(1, crop.y + crop.height));
  const x = Math.min(sourceWidth - 1, Math.floor(left * sourceWidth));
  const y = Math.min(sourceHeight - 1, Math.floor(top * sourceHeight));
  const endX = Math.min(sourceWidth, Math.max(x + 1, Math.ceil(right * sourceWidth)));
  const endY = Math.min(sourceHeight, Math.max(y + 1, Math.ceil(bottom * sourceHeight)));
  return { x, y, width: endX - x, height: endY - y };
}

export function cropCanvas(sourceCanvas, crop) {
  const bounds = getCropPixelBounds(sourceCanvas.width, sourceCanvas.height, crop);
  const result = document.createElement("canvas");
  result.width = bounds.width;
  result.height = bounds.height;
  const context = result.getContext("2d");
  if (!context) throw new Error("Image cropping is unavailable in this browser.");
  context.drawImage(
    sourceCanvas,
    bounds.x,
    bounds.y,
    bounds.width,
    bounds.height,
    0,
    0,
    bounds.width,
    bounds.height
  );
  return result;
}
