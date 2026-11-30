import { createFileRoute } from "@tanstack/react-router";
import { SiteLayout } from "@/components/SiteLayout";
import { AuthForm } from "@/components/AuthForm";

export const Route = createFileRoute("/login")({
  head: () => ({
    meta: [
      { title: "Log in — DermAI" },
      { name: "description", content: "Log in to your DermAI account." },
      { property: "og:title", content: "Log in — DermAI" },
      { property: "og:description", content: "Log in to your DermAI account." },
    ],
  }),
  component: () => <SiteLayout><AuthForm mode="login" /></SiteLayout>,
});
