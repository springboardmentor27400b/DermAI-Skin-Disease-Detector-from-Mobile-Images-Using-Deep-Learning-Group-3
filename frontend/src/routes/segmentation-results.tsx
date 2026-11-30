import { createFileRoute, Link } from "@tanstack/react-router";
import { SiteLayout } from "@/components/SiteLayout";
import { getSegmentationResults } from "@/lib/segmentation-results-store";

export const Route = createFileRoute("/segmentation-results")({
  component: SegmentationResultsPage,
});

function SegmentationResultsPage() {
  const pageData = getSegmentationResults();

  return (
    <SiteLayout>
      <main className="mx-auto max-w-7xl space-y-6 p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold">Segmentation Results</h1>
            <p className="mt-1 text-sm text-muted-foreground">
              Comparison of six skin lesion segmentation models.
            </p>
          </div>

          <Link
            to="/upload"
            className="rounded-lg border border-border px-4 py-2 text-sm font-medium hover:bg-muted"
          >
            Back to Classification
          </Link>
        </div>

        {!pageData || pageData.results.length === 0 ? (
          <div className="rounded-xl border border-border p-6">
            <p className="font-medium">No segmentation results available.</p>
            <p className="mt-2 text-sm text-muted-foreground">
              Upload an image and complete the analysis first.
            </p>
          </div>
        ) : (
          <>
            {pageData.originalImage && (
              <section className="rounded-xl border border-border p-5">
                <h2 className="mb-3 font-semibold">Original Image</h2>
                <img
                  src={pageData.originalImage}
                  alt="Original uploaded skin image"
                  className="max-h-72 rounded-lg object-contain"
                />
              </section>
            )}

            <div className="grid gap-6 md:grid-cols-2">
              {pageData.results.map((item) => (
                <section
                  key={item.model_name}
                  className="space-y-4 rounded-xl border border-border p-5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h2 className="text-lg font-semibold">
                      {item.model_name}
                    </h2>
                    <span
                      className={`rounded-full px-3 py-1 text-xs font-medium ${
                        item.status === "success"
                          ? "bg-green-100 text-green-800"
                          : "bg-red-100 text-red-800"
                      }`}
                    >
                      {item.status === "success" ? "Completed" : "Failed"}
                    </span>
                  </div>

                  {item.status === "success" ? (
                    <>
                      <p className="text-sm text-muted-foreground">
                        Inference time: {item.inference_time_seconds.toFixed(2)}{" "}
                        seconds
                      </p>

                      <div className="grid grid-cols-2 gap-3">
                        <div>
                          <p className="mb-2 text-sm font-medium">
                            Predicted Mask
                          </p>
                          {item.mask_image && (
                            <img
                              src={item.mask_image}
                              alt={`${item.model_name} predicted mask`}
                              className="w-full rounded-lg border border-border"
                            />
                          )}
                        </div>

                        <div>
                          <p className="mb-2 text-sm font-medium">
                            Image Overlay
                          </p>
                          {item.overlay_image && (
                            <img
                              src={item.overlay_image}
                              alt={`${item.model_name} lesion overlay`}
                              className="w-full rounded-lg border border-border"
                            />
                          )}
                        </div>
                      </div>

                      <p className="text-xs text-muted-foreground">
                        Lesion pixels: {item.lesion_pixels.toLocaleString()}
                      </p>
                    </>
                  ) : (
                    <p className="text-sm text-red-600">
                      {item.error || "This model could not generate a result."}
                    </p>
                  )}
                </section>
              ))}
            </div>
          </>
        )}

        <p className="text-xs text-muted-foreground">
          These are experimental research outputs and are not a medical
          diagnosis.
        </p>
      </main>
    </SiteLayout>
  );
}