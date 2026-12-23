import { invokeSafe, subscribeQuickEvent } from "@/lib/tauri";
import type { ChatImage } from "@/lib/chat/api";

export type { ChatImage };

export interface AgentAttachment {
  name: string;
  kind: string;
}

/** Message as persisted and returned by the backend. */
export interface AgentWireMessage {
  role: "user" | "assistant";
  content: string;
  images?: ChatImage[];
  attachments?: AgentAttachment[];
}

export interface AgentFileInput {
  name: string;
  content: string;
}

export interface AgentSessionSummary {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messageCount: number;
}

export interface AgentProviderInfo {
  mode: string;
  label: string;
  ready: boolean;
  localState: string;
  hint: string;
  onlineConfigured: boolean;
}

export interface AgentReadyResult {
  ok: boolean;
  error?: string;
  settings?: { opacity?: number; workspaceDir?: string; hotkey?: string };
  locale?: string;
  activeId?: string;
  sessions?: AgentSessionSummary[];
  messages?: AgentWireMessage[];
  provider?: AgentProviderInfo;
}

export type AgentStreamEvent =
  | { requestId: string; type: "chunk"; text: string }
  | {
      requestId: string;
      type: "tool";
      name: string;
      args?: string;
      status: "running" | "done";
      result?: string;
    }
  | { requestId: string; type: "done"; elapsedMs?: number }
  | { requestId: string; type: "error"; message: string; hint?: string };

export interface AgentCommandResult {
  ok: boolean;
  error?: string;
  hint?: string;
  activeId?: string;
  sessions?: AgentSessionSummary[];
  messages?: AgentWireMessage[];
  workspaceDir?: string;
}

export interface AgentApi {
  ready(): Promise<AgentReadyResult>;
  open(): Promise<AgentCommandResult>;
  hide(): Promise<AgentCommandResult>;
  newSession(): Promise<AgentCommandResult>;
  selectSession(id: string): Promise<AgentCommandResult>;
  deleteSession(id: string): Promise<AgentCommandResult>;
  renameSession(id: string, title: string): Promise<AgentCommandResult>;
  setWorkspace(path: string): Promise<AgentCommandResult>;
  pickWorkspace(): Promise<string | null>;
  send(
    requestId: string,
    sessionId: string,
    content: string,
    images: ChatImage[],
    files: AgentFileInput[]
  ): Promise<AgentCommandResult>;
  abort(requestId: string): Promise<AgentCommandResult>;
  onStreamEvent(callback: (payload: AgentStreamEvent) => void): () => void;
}

function call<T extends AgentCommandResult = AgentCommandResult>(
  command: string,
  args: Record<string, unknown> = {}
): Promise<T> {
  return invokeSafe<T & Record<string, unknown>>(command, args) as unknown as Promise<T>;
}

export const agentAPI: AgentApi = {
  ready: () => call<AgentReadyResult>("agent_ready"),
  open: () => call("agent_open"),
  hide: () => call("agent_hide"),
  newSession: () => call("agent_new_session"),
  selectSession: (id) => call("agent_select_session", { id: String(id ?? "") }),
  deleteSession: (id) => call("agent_delete_session", { id: String(id ?? "") }),
  renameSession: (id, title) =>
    call("agent_rename_session", { id: String(id ?? ""), title: String(title ?? "") }),
  setWorkspace: (path) => call("agent_set_workspace", { path: String(path ?? "") }),
  pickWorkspace: async () => {
    const core = window.__TAURI__?.core;
    if (typeof core?.invoke !== "function") return null;
    try {
      const result = await core.invoke<string | null>("agent_pick_workspace");
      return typeof result === "string" && result.trim() ? result : null;
    } catch {
      return null;
    }
  },
  send: (requestId, sessionId, content, images, files) =>
    call("agent_send", {
      requestId: String(requestId ?? ""),
      sessionId: String(sessionId ?? ""),
      content: String(content ?? ""),
      images: images.map((image) => ({ mime: image.mime, data: image.data })),
      files: files.map((file) => ({ name: file.name, content: file.content })),
    }),
  abort: (requestId) => call("agent_abort", { requestId: String(requestId ?? "") }),
  onStreamEvent: (callback) =>
    subscribeQuickEvent<AgentStreamEvent>(
      "agent-stream",
      (payload) => {
        if (!payload || typeof payload !== "object" || typeof payload.type !== "string") return;
        callback(payload);
      },
      "agent"
    ),
};
