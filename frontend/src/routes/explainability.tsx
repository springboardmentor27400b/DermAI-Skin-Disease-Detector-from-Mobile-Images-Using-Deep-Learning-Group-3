import { createFileRoute, useNavigate } from "@tanstack/react-router";
import { useEffect, useState } from "react";

type ExplainabilityImages = {
  original: string;
  gradCam: string;
  gradCamPp: string;
  saliency: string;
};

function ExplainabilityPage() {
  const navigate = useNavigate();
  const [images, setImages] = useState<ExplainabilityImages | null>(null);

  useEffect(() => {
    const saved = sessionStorage.getItem("dermai_explainability_images");

    if (saved) {
      try {
        setImages(JSON.parse(saved) as ExplainabilityImages);
      } catch {
        setImages(null);
      }
    }
  }, []);

  const imageSections = images
    ? [
        { title: "Original uploaded image", src: images.original },
        { title: "Grad-CAM visualization", src: images.gradCam },
        { title: "Grad-CAM++ visualization", src: images.gradCamPp },
        { title: "Input-gradient saliency visualization", src: images.saliency },
      ]
    : [];

  return (
    <main className="min-h-screen bg-background p-6">
      <div className="mx-auto max-w-6xl space-y-6">
        <button
          type="button"
          onClick={() => void navigate({ to: "/upload" })}
          className="rounded-lg border border-border px-4 py-2 font-medium hover:bg-muted"
        >
          Back to Analysis
        </button>

        <h1 className="text-2xl font-bold text-navy">
          Explainability Images
        </h1>

        {images ? (
          <div className="grid gap-6 md:grid-cols-2">
            {imageSections.map((item) => (
              <section
                key={item.title}
                className="space-y-3 rounded-xl border border-border p-5"
              >
                <h2 className="text-lg font-semibold text-navy">
                  {item.title}
                </h2>
                <img
                  src={item.src}
                  alt={item.title}
                  className="w-full rounded-lg border object-contain"
                />
              </section>
            ))}
          </div>
        ) : (
          <p className="text-muted-foreground">
            Explainability images are unavailable. Return to the analysis page and run an image analysis first.
          </p>
        )}
      </div>
    </main>
  );
}

export const Route = createFileRoute("/explainability")({
  component: ExplainabilityPage,
});