const ROLE_PAGES = {
  patient: new Set(["dashboard", "cases", "history", "notifications", "analysis", "profile"]),
  clinician: new Set(["dashboard", "cases", "history", "notifications", "profile"]),
  researcher: new Set(["dashboard", "dataset", "history", "notifications", "profile"]),
  data_scientist: new Set(["dashboard", "dataset", "history", "notifications", "profile"]),
  administrator: new Set(["dashboard", "cases", "dataset", "history", "notifications", "users", "profile"]),
};

export function isWorkspacePageAllowed(role, page) {
  return ROLE_PAGES[role]?.has(page) ?? false;
}
