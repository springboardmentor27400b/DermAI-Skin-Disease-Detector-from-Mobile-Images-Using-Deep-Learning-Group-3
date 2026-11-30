import type { SegmentationResult } from "@/lib/api";

type SegmentationPageData = {
  results: SegmentationResult[];
  originalImage: string | null;
};

let pageData: SegmentationPageData | null = null;

export function saveSegmentationResults(
  results: SegmentationResult[],
  originalImage: string | null,
) {
  // Keep large Base64 images in memory.
  // Do not save them in sessionStorage.
  pageData = { results, originalImage };
}

export function getSegmentationResults(): SegmentationPageData | null {
  return pageData;
}