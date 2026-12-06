import assert from "node:assert/strict";
import test from "node:test";
import { isWorkspacePageAllowed } from "./workspaceAccess.js";

test("workspace pages are restricted by role", () => {
  const cases = ["patient", "clinician", "administrator"];
  const research = ["researcher", "data_scientist"];

  for (const role of ["patient", "clinician", "researcher", "data_scientist", "administrator"]) {
    assert.equal(isWorkspacePageAllowed(role, "dashboard"), true);
    assert.equal(isWorkspacePageAllowed(role, "profile"), true);
    assert.equal(isWorkspacePageAllowed(role, "analysis"), role === "patient");
    assert.equal(isWorkspacePageAllowed(role, "notifications"), true);
    assert.equal(isWorkspacePageAllowed(role, "cases"), cases.includes(role));
    assert.equal(isWorkspacePageAllowed(role, "dataset"), research.includes(role) || role === "administrator");
    assert.equal(isWorkspacePageAllowed(role, "users"), role === "administrator");
    assert.equal(isWorkspacePageAllowed(role, "history"), role !== "unknown");
  }

  assert.equal(isWorkspacePageAllowed("unknown", "dashboard"), false);
  assert.equal(isWorkspacePageAllowed("patient", "not-a-page"), false);
});

test("notification inbox is available to every supported workspace role", () => {
  for (const role of ["patient", "clinician", "researcher", "data_scientist", "administrator"]) {
    assert.equal(isWorkspacePageAllowed(role, "notifications"), true);
  }
});
