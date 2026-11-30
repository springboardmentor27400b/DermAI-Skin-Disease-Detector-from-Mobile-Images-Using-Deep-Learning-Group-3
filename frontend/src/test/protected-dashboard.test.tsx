import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { navigateMock } = vi.hoisted(() => ({
  navigateMock: vi.fn(),
}));

vi.mock("@tanstack/react-router", () => ({
  useNavigate: () => navigateMock,
}));

import { ProtectedDashboard } from "@/components/ProtectedDashboard";
import { api, session } from "@/lib/api";

describe("protected dashboards", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    session.clear();
    vi.spyOn(api, "me").mockResolvedValue({
      id: 8,
      name: "Patient",
      email: "patient@example.test",
      role: "patient",
      is_active: true,
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("verifies the server role before rendering dashboard content", async () => {
    session.save("valid-token", {
      name: "Patient",
      email: "patient@example.test",
      role: "patient",
    });
    vi.mocked(api.me).mockResolvedValue({
      id: 8,
      name: "Patient",
      email: "patient@example.test",
      role: "patient",
      is_active: true,
    });

    render(
      <ProtectedDashboard role="patient">
        <p>Private patient data</p>
      </ProtectedDashboard>,
    );

    expect(await screen.findByText("Private patient data")).toBeInTheDocument();
  });

  it("redirects a valid user to their own dashboard without rendering protected content", async () => {
    session.save("valid-token", {
      name: "Researcher",
      email: "researcher@example.test",
      role: "researcher",
    });
    vi.mocked(api.me).mockResolvedValue({
      id: 9,
      name: "Researcher",
      email: "researcher@example.test",
      role: "researcher",
      is_active: true,
    });

    render(
      <ProtectedDashboard role="patient">
        <p>Private patient data</p>
      </ProtectedDashboard>,
    );

    await waitFor(() => {
      expect(navigateMock).toHaveBeenCalledWith({ to: "/researcher/dashboard" });
    });
    expect(screen.queryByText("Private patient data")).not.toBeInTheDocument();
  });

  it("redirects users without a session to login", async () => {
    render(
      <ProtectedDashboard role="admin">
        <p>Private admin data</p>
      </ProtectedDashboard>,
    );

    await waitFor(() => {
      expect(navigateMock).toHaveBeenCalledWith({ to: "/login" });
    });
    expect(api.me).not.toHaveBeenCalled();
    expect(screen.queryByText("Private admin data")).not.toBeInTheDocument();
  });
});
