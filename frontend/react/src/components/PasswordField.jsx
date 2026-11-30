import { useState } from "react";

export function PasswordField({ value, onChange, autoComplete, required = false, minLength, maxLength = 128 }) {
  const [visible, setVisible] = useState(false);
  return <span className="password-field-control">
    <input type={visible ? "text" : "password"} autoComplete={autoComplete} required={required}
      minLength={minLength} maxLength={maxLength} value={value} onChange={onChange} />
    <button className="password-field-toggle" type="button" aria-label={visible ? "Hide password" : "Show password"}
      aria-pressed={visible} onClick={() => setVisible((shown) => !shown)}>
      <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
        {visible ? <><path d="M3 3l18 18M10.6 10.6a2 2 0 0 0 2.8 2.8" /><path d="M9.9 5.2A10.9 10.9 0 0 1 12 5c6.4 0 10 7 10 7s-1 2-3.1 3.8M6.2 6.2C3.5 8.1 2 12 2 12s3.6 7 10 7a10 10 0 0 0 4-.8" /></>
          : <><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7-10-7-10-7Z" /><circle cx="12" cy="12" r="3" /></>}
      </svg>
    </button>
  </span>;
}
