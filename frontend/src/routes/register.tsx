import { createFileRoute } from "@tanstack/react-router";
import { SiteLayout } from "@/components/SiteLayout";
import { AuthForm } from "@/components/AuthForm";

export const Route = createFileRoute("/register")({
  head: () => ({
    meta: [
      { title: "Create account — DermAI" },
      { name: "description", content: "Register for a DermAI account." },
      { property: "og:title", content: "Create account — DermAI" },
      { property: "og:description", content: "Register for a DermAI account." },
    ],
  }),
  component: () => <SiteLayout><AuthForm mode="register" /></SiteLayout>,
});
