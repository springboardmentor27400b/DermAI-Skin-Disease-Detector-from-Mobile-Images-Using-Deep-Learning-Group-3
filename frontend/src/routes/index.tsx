import { createFileRoute, Link } from "@tanstack/react-router";
import { ShieldCheck, Upload, Microscope } from "lucide-react";
import { SiteLayout } from "@/components/SiteLayout";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "DermAI — Skin Lesion Analysis Research Project" },
      { name: "description", content: "DermAI is a research project exploring AI-assisted skin lesion image analysis." },
      { property: "og:title", content: "DermAI — Skin Lesion Analysis" },
      { property: "og:description", content: "A research project exploring AI-assisted skin lesion image analysis." },
    ],
  }),
  component: Home,
});

const features = [
  { icon: Upload, title: "Simple uploads", text: "Upload a clear photo of a skin lesion and preview it before submitting." },
  { icon: Microscope, title: "Research-driven", text: "Built to connect with a FastAPI model service as the project develops." },
  { icon: ShieldCheck, title: "Privacy-minded", text: "Designed with care for sensitive health images and accessible use." },
];

function Home() {
  return (
    <SiteLayout>
      <section className="hero-bg">
        <div className="mx-auto grid max-w-6xl gap-10 px-4 py-20 md:py-28">
          <div className="max-w-2xl">
            <h1 className="font-display text-4xl font-bold leading-tight text-navy md:text-6xl">Smarter insight into skin health with <span className="text-primary">DermAI</span></h1>
            <div className="mt-8 flex flex-wrap gap-3">
              <Link to="/register" className="btn-primary px-6 py-3 text-base">Get Started</Link>
            </div>
          </div>
        </div>
      </section>
      <section className="mx-auto grid max-w-6xl gap-6 px-4 py-16 md:grid-cols-3">
        {features.map((f) => (
          <div key={f.title} className="card-surface p-6">
            <span className="grid h-11 w-11 place-items-center rounded-xl bg-accent text-primary"><f.icon className="h-5 w-5" /></span>
            <h3 className="mt-4 font-display text-lg font-semibold text-navy">{f.title}</h3>
            <p className="mt-2 text-sm text-muted-foreground">{f.text}</p>
          </div>
        ))}
      </section>
    </SiteLayout>
  );
}
