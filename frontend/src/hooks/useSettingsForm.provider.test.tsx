import { cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { translate } from "@/lib/i18n";
import { providerBadge } from "@/components/settings/panels/ProviderPanel";
import {
  byId,
  go,
  lastUpdate,
  renderSettings,
} from "@/lib/settings/test-utils";
import type { EngineStatus } from "@/lib/settings/types";

const zh = (key: string, params?: Record<string, string | number>) =>
  translate("zh", key, params);

function pickOption(id: string, value: string) {
  fireEvent.click(byId(id));
  const option = document.querySelector<HTMLElement>(
    `[data-testid="${id}-option"][data-value="${value}"]`
  );
  if (!option) throw new Error(`option ${value} not found in ${id}`);
  fireEvent.click(option);
}

function openOptions(id: string): string[] {
  fireEvent.click(byId(id));
  return Array.from(
    document.querySelectorAll<HTMLElement>(`[data-testid="${id}-option"]`)
  ).map((element) => element.getAttribute("data-value") ?? "");
}

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

function engine(partial: Partial<EngineStatus>): EngineStatus {
  return {
    mode: "online",
    ready: true,
    hint: "",
    providerLabel: "在线 · deepseek-chat",
    onlineConfigured: true,
    localState: "stopped",
    localModelFile: "",
    localModelName: "",
    localError: "",
    engineAvailable: false,
    engineOutdated: false,
    ...partial,
  };
}


describe("provider badge mapping", () => {
  it("follows the legacy branch order for every engine state", () => {
    expect(providerBadge(engine({ mode: "online", ready: true }))).toEqual({
      tone: "ok",
      key: "settings.provider.onlineReady",
    });
    expect(providerBadge(engine({ mode: "online", ready: false, onlineConfigured: true }))).toEqual({
      tone: "warn",
      key: "settings.provider.onlineUnverified",
    });
    expect(providerBadge(engine({ mode: "online", ready: false, onlineConfigured: false }))).toEqual({
      tone: "warn",
      key: "settings.provider.onlineUnconfigured",
    });
    expect(providerBadge(engine({ mode: "local", localState: "ready" }))).toEqual({
      tone: "ok",
      key: "settings.provider.localRunning",
    });
    expect(providerBadge(engine({ mode: "local", localState: "starting" }))).toEqual({
      tone: "warn",
      key: "settings.provider.localStarting",
    });
    expect(providerBadge(engine({ mode: "local", localState: "error" }))).toEqual({
      tone: "error",
      key: "settings.provider.localError",
    });
    expect(
      providerBadge(engine({ mode: "local", localState: "stopped", engineAvailable: true }))
    ).toEqual({ tone: "muted", key: "settings.provider.localStopped" });
    expect(
      providerBadge(engine({ mode: "local", localState: "stopped", engineAvailable: false }))
    ).toEqual({ tone: "warn", key: "settings.provider.localNoEngine" });
  });
});

describe("online provider panel", () => {
  it("switches presets: fills URLs, clears key/model and cancels pending drafts", async () => {
    const { api } = await renderSettings({
      state: {
        settings: {
          provider: {
            online: {
              preset: "deepseek",
        baseUrl: "https://api.deepseek.com",
              apiKeySet: true,
              model: "deepseek-chat",
            },
          },
        },
      },
    });
    go("provider");
    const baseUrl = byId<HTMLInputElement>("online-base-url");
    const apiKey = byId<HTMLInputElement>("online-api-key");
    fireEvent.focus(baseUrl);
    fireEvent.change(baseUrl, { target: { value: "https://typed.example/v1" } });
    fireEvent.focus(apiKey);
    fireEvent.change(apiKey, { target: { value: "sk-typed" } });

    pickOption("online-preset", "opencode-go");
    await waitFor(() =>
      expect(api.state.settings.provider.online).toMatchObject({
        preset: "opencode-go",
        baseUrl: "https://opencode.ai/inference/go/openai/v1",
        modelsBaseUrl: "https://opencode.ai/inference/go/v1",
        model: "",
      })
    );
    expect(lastUpdate(api)).toEqual({
      provider: {
        online: {
          preset: "opencode-go",
          baseUrl: "https://opencode.ai/inference/go/openai/v1",
          modelsBaseUrl: "https://opencode.ai/inference/go/v1",
          model: "",
          models: [],
          modelLimits: {},
        },
      },
    });
    expect(byId<HTMLInputElement>("online-base-url").value).toBe(
      "https://opencode.ai/inference/go/openai/v1"
    );
    expect(byId<HTMLInputElement>("online-api-key").value).toBe("");

    /* Draft timers were cancelled: no late write can resurrect the old provider. */
    await new Promise((resolve) => setTimeout(resolve, 560));
    expect(api.callsOf("update_settings")).toHaveLength(1);
    expect(api.state.settings.provider.online.baseUrl).toBe(
      "https://opencode.ai/inference/go/openai/v1"
    );

    /* Selecting a different preset resets the hint copy. */
    expect(document.getElementById("online-preset-hint") ?? document.querySelector(".st-field .st-hint")).toBeTruthy();
    expect(screen.getByText(zh("settings.preset.opencode-go.hint"))).toBeInTheDocument();
  });

  it("fetches models with the typed URL/key, caches per credentials and selects/customizes the model", async () => {
    const { api } = await renderSettings({
      onlineModels: ["deepseek-chat", "deepseek-reasoner", "deepseek-chat"],
      onlineModelLimits: { "deepseek-chat": { contextWindow: 32768, maxOutputTokens: 4096 } },
    });
    go("provider");
    const apiKey = byId<HTMLInputElement>("online-api-key");
    fireEvent.focus(apiKey);
    fireEvent.change(apiKey, { target: { value: "sk-typed" } });
    fireEvent.click(byId("fetch-online-models"));

    await waitFor(() => expect(api.callsOf("list_online_models")).toHaveLength(1));
    expect(api.callsOf("list_online_models")[0].args).toEqual({
      baseUrl: "https://api.deepseek.com",
      apiKey: "sk-typed",
    });
    await waitFor(() =>
      expect(byId("online-model-hint")).toHaveTextContent(
        zh("settings.hint.modelsLoaded", { count: 2 })
      )
    );
    await waitFor(() =>
      expect(api.state.settings.provider.online.modelLimits).toEqual({
        "deepseek-chat": { contextWindow: 32768, maxOutputTokens: 4096 },
      })
    );
    const optionValues = openOptions("online-model");
    expect(optionValues).toEqual([
      "deepseek-chat",
      "deepseek-reasoner",
      "__custom__",
    ]);
    fireEvent.change(byId("online-model-search"), { target: { value: "reasoner" } });
    expect(
      Array.from(
        document.querySelectorAll<HTMLElement>('[data-testid="online-model-option"]')
      ).map((element) => element.getAttribute("data-value"))
    ).toEqual(["deepseek-reasoner"]);
    fireEvent.click(
      document.querySelector<HTMLElement>(
        '[data-testid="online-model-option"][data-value="deepseek-reasoner"]'
      )!
    );
    expect(byId("fetch-online-models")).toHaveTextContent(zh("settings.action.fetchModels"));

    await waitFor(() => expect(api.state.settings.provider.online.model).toBe("deepseek-reasoner"));
    expect(lastUpdate(api)).toEqual({
      provider: { online: { model: "deepseek-reasoner" } },
    });

    /* Choosing "__custom__" reveals the custom input, focuses/selects it, and
     * does not write a sentinel to the backend. */
    pickOption("online-model", "__custom__");
    const custom = await screen.findByDisplayValue("deepseek-reasoner");
    expect(custom.id).toBe("online-model-custom");
    expect(document.activeElement).toBe(custom);
    expect(api.state.settings.provider.online.model).toBe("deepseek-reasoner");

    fireEvent.focus(custom);
    fireEvent.change(custom, { target: { value: "  my-custom-model  " } });
    fireEvent.blur(custom);
    await waitFor(() => expect(api.state.settings.provider.online.model).toBe("my-custom-model"));
    expect(byId("online-model-custom")).toBeInTheDocument();

    /* Switching back to a listed model leaves custom mode and drops the draft. */
    pickOption("online-model", "deepseek-reasoner");
    await waitFor(() =>
      expect(document.getElementById("online-model-custom")).not.toBeInTheDocument()
    );
    await waitFor(() => expect(api.state.settings.provider.online.model).toBe("deepseek-reasoner"));
    pickOption("online-model", "__custom__");
    await waitFor(() => expect(byId<HTMLInputElement>("online-model-custom").value).toBe("deepseek-reasoner"));

    /* Leaving custom mode with an empty name restores the previous select value. */
    fireEvent.focus(byId("online-model-custom"));
    fireEvent.change(byId("online-model-custom"), { target: { value: "   " } });
    fireEvent.blur(byId("online-model-custom"));
    await waitFor(() =>
      expect(document.getElementById("online-model-custom")).not.toBeInTheDocument()
    );
    expect(byId("online-model")).toHaveAttribute("data-value", "deepseek-reasoner");
  });

  it("validates the base URL for fetch and surfaces backend errors/hints", async () => {
    const { api } = await renderSettings();
    go("provider");

    fireEvent.change(byId("online-base-url"), { target: { value: "   " } });
    fireEvent.click(byId("fetch-online-models"));
    await waitFor(() =>
      expect(byId("online-model-error")).toHaveTextContent(zh("settings.error.baseUrlRequired"))
    );
    expect(byId("online-model-error")).not.toHaveAttribute("hidden");

    fireEvent.change(byId("online-base-url"), { target: { value: "ftp://bad" } });
    fireEvent.click(byId("fetch-online-models"));
    await waitFor(() =>
      expect(byId("online-model-error")).toHaveTextContent(zh("settings.error.baseUrlScheme"))
    );
    expect(api.callsOf("list_online_models")).toHaveLength(0);

    api.listOnlineModels = vi.fn(async () => ({
      ok: false,
      models: [],
      error: "fetch denied",
      hint: "check the key",
    }));
    fireEvent.change(byId("online-base-url"), { target: { value: "https://new.example/v1" } });
    fireEvent.click(byId("fetch-online-models"));
    await waitFor(() => expect(byId("online-model-error")).toHaveTextContent("fetch denied"));
    expect(byId("online-model-hint")).toHaveTextContent("check the key");
    expect(api.listOnlineModels).toHaveBeenCalledWith({
      baseUrl: "https://new.example/v1",
      apiKey: "",
    });

    api.listOnlineModels = vi.fn(async () => ({
      ok: false,
      models: [],
      error: "",
      hint: "",
    }));
    fireEvent.click(byId("fetch-online-models"));
    await waitFor(() =>
      expect(byId("online-model-error")).toHaveTextContent(zh("settings.error.fetchModels"))
    );
    expect(byId("online-model-hint")).toHaveTextContent(zh("settings.hint.fetchModelsFallback"));

    api.listOnlineModels = vi.fn(async () => ({ ok: true, models: ["only"], error: "", hint: "" }));
    fireEvent.click(byId("fetch-online-models"));
    await waitFor(() => expect(byId("online-model-error")).toHaveAttribute("hidden"));
    await waitFor(() =>
      expect(byId("online-model-hint")).toHaveTextContent(
        zh("settings.hint.modelsLoaded", { count: 1 })
      )
    );

    api.listOnlineModels = vi.fn(async () => ({ ok: true, models: [], error: "", hint: "" }));
    fireEvent.click(byId("fetch-online-models"));
    await waitFor(() =>
      expect(byId("online-model-hint")).toHaveTextContent(zh("settings.hint.modelsEmpty"))
    );
  });

  it("tests the connection with typed values, reports success/missing model and failures", async () => {
    const { api } = await renderSettings({
      testResult: { ok: true, latencyMs: 321, models: ["deepseek-chat", "other"] },
    });
    go("provider");
    fireEvent.change(byId("online-base-url"), { target: { value: "https://typed.example/v1" } });
    fireEvent.change(byId("online-api-key"), { target: { value: "sk-draft" } });
    fireEvent.click(byId("test-connection"));
    await waitFor(() => expect(api.callsOf("test_online")).toHaveLength(1));
    expect(api.callsOf("test_online")[0].args).toEqual({
      baseUrl: "https://typed.example/v1",
      apiKey: "sk-draft",
      model: "deepseek-chat",
      timeoutMs: 60000,
    });
    await waitFor(() => expect(byId("test-badge")).toHaveTextContent(zh("settings.status.connected")));
    expect(byId("test-badge")).toHaveTextContent("321 ms");
    expect(byId("test-badge")).toHaveTextContent(zh("settings.hint.modelsAvailable", { count: 2 }));
    expect(byId("online-model-hint")).toHaveTextContent(
      zh("settings.hint.modelsLoaded", { count: 2 })
    );
    /* Returned models refresh the select cache under the typed credentials. */
    const options = openOptions("online-model");
    expect(options).toContain("other");
    fireEvent.keyDown(byId("online-model-search"), { key: "Escape" });
    expect(byId("test-error")).toHaveAttribute("hidden");

    /* Saved model missing from the returned list → inline model-missing error. */
    api.testOnline = vi.fn(async () => ({
      ok: true,
      latencyMs: 10,
      models: ["other"],
    }));
    fireEvent.click(byId("test-connection"));
    await waitFor(() =>
      expect(byId("test-error")).toHaveTextContent(
        zh("settings.error.modelMissing", { model: "deepseek-chat" })
      )
    );
    expect(byId("test-badge")).toHaveTextContent(zh("settings.status.connected"));

    /* Failure: badge connection-failed + backend error/hint in the inline error. */
    api.testOnline = vi.fn(async () => ({
      ok: false,
      error: "invalid key",
      hint: "check the key",
    }));
    fireEvent.click(byId("test-connection"));
    await waitFor(() => expect(byId("test-error")).toHaveTextContent("invalid key"));
    expect(byId("test-error").textContent).toBe("invalid key\ncheck the key");
    expect(byId("test-badge")).toHaveTextContent(zh("settings.badge.connectionFailed"));
    expect(byId("test-badge")).toHaveAttribute("data-tone", "error");

    /* No backend message → generic localized fallback. */
    api.testOnline = vi.fn(async () => ({ ok: false }));
    fireEvent.click(byId("test-connection"));
    await waitFor(() =>
      expect(byId("test-error")).toHaveTextContent(zh("settings.error.testConnection"))
    );

    /* Pre-flight validation never calls test_online. */
    api.testOnline = vi.fn(async () => ({ ok: true, latencyMs: 1 }));
    fireEvent.change(byId("online-base-url"), { target: { value: "" } });
    fireEvent.click(byId("test-connection"));
    await waitFor(() =>
      expect(byId("test-error")).toHaveTextContent(zh("settings.error.baseUrlRequired"))
    );
    expect(api.testOnline).not.toHaveBeenCalled();
    expect(document.getElementById("test-badge")).not.toBeInTheDocument();

    /* Custom model draft is sent when custom mode is active. */
    fireEvent.change(byId("online-base-url"), { target: { value: "https://ok.example/v1" } });
    pickOption("online-model", "__custom__");
    fireEvent.change(byId("online-model-custom"), { target: { value: "  custom-model  " } });
    fireEvent.click(byId("test-connection"));
    await waitFor(() => expect(api.testOnline).toHaveBeenCalled());
    const testMock = api.testOnline as unknown as {
      mock: { calls: Array<[Record<string, unknown>]> };
    };
    expect(testMock.mock.calls[0][0]).toMatchObject({ model: "custom-model" });
  });

  it("saves the model API key write-only and offers clearing instead of viewing", async () => {
    const { api } = await renderSettings();
    go("provider");
    const input = byId<HTMLInputElement>("online-api-key");
    expect(input.type).toBe("password");
    expect(input.value).toBe("");
    expect(document.getElementById("api-key-toggle")).toBeNull();
    expect(byId("save-online-key")).toHaveTextContent(zh("settings.onlineKey.save"));
    expect(byId("save-online-key")).toHaveTextContent("保存");
    expect(document.querySelector(".st-key-status")).toBeNull();
    fireEvent.click(screen.getByTestId("online-key-link"));
    await waitFor(() =>
      expect(api.callsOf("open_external").at(-1)?.args).toEqual({
        url: "https://platform.deepseek.com/api_keys",
      })
    );
    fireEvent.change(input, { target: { value: "sk-new-secret" } });
    fireEvent.click(byId("save-online-key"));
    await waitFor(() => expect(api.state.settings.provider.online.apiKeySet).toBe(true));
    expect(lastUpdate(api)).toEqual({ provider: { online: { apiKey: "sk-new-secret" } } });
    expect((byId<HTMLInputElement>("online-api-key") as HTMLInputElement).value).toBe("");
    expect(api.state.settings.provider.online.apiKey).toBeUndefined();
    expect(byId("online-api-key")).toHaveAttribute(
      "placeholder",
      zh("settings.onlineKey.replacePlaceholder")
    );
    fireEvent.click(byId("clear-online-key"));
    await waitFor(() => expect(api.state.settings.provider.online.apiKeySet).toBe(false));
    expect(lastUpdate(api)).toEqual({ provider: { online: { apiKey: "" } } });
    expect(document.getElementById("clear-online-key")).toBeNull();
  });
});
