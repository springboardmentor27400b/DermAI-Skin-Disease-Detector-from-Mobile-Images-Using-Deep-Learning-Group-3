import { Link } from "@tanstack/react-router";
import { useState, type ReactNode } from "react";
import { Menu, X, Activity } from "lucide-react";
import { session } from "@/lib/api";

const links = [
  { to: "/", label: "Home" },
  { to: "/dashboard", label: "Dashboard" },
  { to: "/upload", label: "Analyze" },
] as const;

export function SiteLayout({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="flex min-h-screen flex-col">
      <header className="sticky top-0 z-30 border-b border-border bg-background/90 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4">
          <Link to="/" className="flex items-center gap-2 font-display text-xl font-bold text-navy">
            <span className="grid h-9 w-9 place-items-center rounded-xl bg-primary text-primary-foreground">
              <Activity className="h-5 w-5" />
            </span>
            DermAI
          </Link>
          <nav className="hidden items-center gap-1 md:flex">
            {links.map((l) => (
              <Link
                key={l.to}
                to={l.to}
                className="nav-link"
                activeProps={{ className: "nav-link-active" }}
                activeOptions={{ exact: true }}
              >
                {l.label}
              </Link>
            ))}
            {session.user?.role === "admin" && (
              <Link to="/admin/dashboard" className="nav-link">
                Admin
              </Link>
            )}
            <Link to="/login" className="nav-link ml-2">
              Log in
            </Link>
            <Link to="/register" className="btn-primary ml-1">
              Sign up
            </Link>
          </nav>
          <button className="md:hidden p-2" aria-label="Toggle menu" onClick={() => setOpen(!open)}>
            {open ? <X /> : <Menu />}
          </button>
        </div>
        {open && (
          <nav className="flex flex-col gap-1 border-t border-border px-4 py-3 md:hidden">
            {[
              ...links,
              ...(session.user?.role === "admin"
                ? [{ to: "/admin/dashboard", label: "Admin" }]
                : []),
              { to: "/login", label: "Log in" },
              { to: "/register", label: "Sign up" },
            ].map((l) => (
              <Link key={l.to} to={l.to} className="nav-link" onClick={() => setOpen(false)}>
                {l.label}
              </Link>
            ))}
          </nav>
        )}
      </header>
      <main className="flex-1">{children}</main>
    </div>
  );
}

export function DemoBadge({ children = "Demo content" }: { children?: ReactNode }) {
  return (
    <span className="inline-flex items-center rounded-full border border-warning/40 bg-warning/15 px-2.5 py-0.5 text-xs font-semibold text-warning-foreground">
      {children}
    </span>
  );
}
