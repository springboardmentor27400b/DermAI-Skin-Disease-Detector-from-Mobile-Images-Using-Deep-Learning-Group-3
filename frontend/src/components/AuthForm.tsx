
import { Link, useNavigate } from "@tanstack/react-router";
import { useState, type FormEvent } from "react";
import { api, session } from "@/lib/api";
import { fieldErrors, loginSchema, registerSchema } from "@/lib/validation";

export function AuthForm({ mode }: { mode: "login" | "register" }) {
  const navigate = useNavigate();
  const [values, setValues] = useState({ name: "", email: "", password: "" });
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [formError, setFormError] = useState("");
  const [busy, setBusy] = useState(false);
  const isReg = mode === "register";

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setFormError("");
    const parsed = (isReg ? registerSchema : loginSchema).safeParse(values);
    if (!parsed.success) return setErrors(fieldErrors(parsed.error));
    setErrors({});
    setBusy(true);
    try {
      const res = isReg ? await api.register(parsed.data as never) : await api.login(parsed.data);
      session.save(res.access_token, res.user);
      navigate({ to: "/select-role" });
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Something went wrong");
    } finally {
      setBusy(false);
    }
  }

  const field = (name: "name" | "email" | "password", label: string, type: string, auto: string) => (
    <div>
      <label htmlFor={name} className="mb-1.5 block text-sm font-medium text-navy">{label}</label>
      <input
        id={name} type={type} autoComplete={auto} value={values[name]}
        aria-invalid={!!errors[name]} aria-describedby={errors[name] ? `${name}-err` : undefined}
        onChange={(e) => setValues({ ...values, [name]: e.target.value })}
        className="input-field"
      />
      {errors[name] && <p id={`${name}-err`} className="mt-1 text-sm text-destructive">{errors[name]}</p>}
    </div>
  );

  return (
    <div className="mx-auto max-w-md px-4 py-16">
      <div className="card-surface p-8">
        <h1 className="font-display text-2xl font-bold text-navy">{isReg ? "Create your account" : "Welcome back"}</h1>
        <p className="mt-1 text-sm text-muted-foreground">{isReg ? "Join DermAI to start analyzing images." : "Log in to your DermAI account."}</p>
        <form onSubmit={onSubmit} noValidate className="mt-6 space-y-4">
          {isReg && field("name", "Full name", "text", "name")}
          {field("email", "Email", "email", "email")}
          {field("password", "Password", "password", isReg ? "new-password" : "current-password")}
          {formError && <p role="alert" className="rounded-lg bg-destructive/10 p-3 text-sm text-destructive">{formError}</p>}
          <button type="submit" disabled={busy} className="btn-primary w-full py-3">{busy ? "Please wait…" : isReg ? "Create account" : "Log in"}</button>
        </form>
        <p className="mt-6 text-center text-sm text-muted-foreground">
          {isReg ? "Already have an account? " : "New to DermAI? "}
          <Link to={isReg ? "/login" : "/register"} className="font-semibold text-primary hover:underline">{isReg ? "Log in" : "Create one"}</Link>
        </p>
      </div>
    </div>
  );
}
