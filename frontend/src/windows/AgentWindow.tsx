import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  FolderOpen,
  FileText,
  ImagePlus,
  MessageSquarePlus,
  Pencil,
  SendHorizontal,
  Square,
  Trash2,
  Wrench,
} from "lucide-react";

import { StreamingMarkdown } from "@/components/ui/StreamingMarkdown";
import {
  agentAPI,
  type AgentApi,
  type AgentAttachment,
  type AgentFileInput,
  type AgentSessionSummary,
  type AgentStreamEvent,
  type AgentWireMessage,
} from "@/lib/agent/api";
import { prepareChatImages } from "@/lib/chat/images";
import type { ChatImage } from "@/lib/chat/api";
import { useI18n, type Locale } from "@/lib/i18n";
import { cn } from "@/lib/utils";

interface ToolActivity {
  name: string;
  args: string;
  status: "running" | "done";
  result?: string;
}

interface AgentUiMessage extends AgentWireMessage {
  id: string;
  streaming?: boolean;
  error?: { message: string; hint?: string };
  tools?: ToolActivity[];
}

const MAX_FILE_BYTES = 256 * 1024;
const MAX_FILES = 8;

function makeId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

function fromWire(messages: AgentWireMessage[] | undefined): AgentUiMessage[] {
  return (messages ?? []).map((message) => ({
    ...message,
    images: Array.isArray(message.images) ? message.images : undefined,
    attachments: Array.isArray(message.attachments) ? message.attachments : undefined,
    id: makeId("msg"),
  }));
}

function imageUrl(image: ChatImage): string {
  return `data:${image.mime};base64,${image.data}`;
}

function baseName(path: string): string {
  const parts = path.replace(/\\/g, "/").split("/").filter(Boolean);
  return parts[parts.length - 1] ?? path;
}

export function AgentWindow({
  api = agentAPI,
  onLocale,
}: {
  api?: AgentApi;
  onLocale?: (locale: Locale) => void;
}) {
  const { t } = useI18n();
  const [sessions, setSessions] = useState<AgentSessionSummary[]>([]);
  const [activeId, setActiveId] = useState<string | undefined>();
  const [messages, setMessages] = useState<AgentUiMessage[]>([]);
  const [workspaceDir, setWorkspaceDir] = useState("");
  const [hotkey, setHotkey] = useState("");
  const [providerReady, setProviderReady] = useState(true);
  const [providerLabel, setProviderLabel] = useState("");
  const [draft, setDraft] = useState("");
  const [images, setImages] = useState<ChatImage[]>([]);
  const [files, setFiles] = useState<AgentFileInput[]>([]);
  const [attachError, setAttachError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [activeRequestId, setActiveRequestId] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");

  const messagesRef = useRef<AgentUiMessage[]>([]);
  messagesRef.current = messages;
  const activeRef = useRef<{ requestId: string; assistantId: string } | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const imageInputRef = useRef<HTMLInputElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const applyReady = useCallback(
    (result: Awaited<ReturnType<typeof api.ready>>) => {
      if (result.settings?.opacity !== undefined) {
        document
          .querySelector<HTMLElement>(".ag-shell")
          ?.style.setProperty("--chat-opacity", String(result.settings.opacity));
      }
      if (typeof result.settings?.workspaceDir === "string") {
        setWorkspaceDir(result.settings.workspaceDir);
      }
      if (typeof result.settings?.hotkey === "string") setHotkey(result.settings.hotkey);
      if (result.locale === "zh" || result.locale === "en") onLocale?.(result.locale);
      if (result.provider) {
        setProviderReady(result.provider.ready === true);
        setProviderLabel(result.provider.label);
      }
      setSessions(result.sessions ?? []);
      setActiveId(result.activeId);
      if (!activeRef.current && Array.isArray(result.messages)) {
        setMessages(fromWire(result.messages));
      }
    },
    [api, onLocale]
  );

  const refresh = useCallback(async () => {
    try {
      const result = await api.ready();
      if (result && result.ok !== false) applyReady(result);
    } catch (error) {
      console.warn("[agent] ready failed:", error);
    }
  }, [api, applyReady]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    return api.onStreamEvent((event: AgentStreamEvent) => {
      if (!activeRef.current || event.requestId !== activeRef.current.requestId) return;
      const assistantId = activeRef.current.assistantId;
      if (event.type === "chunk") {
        setMessages((previous) =>
          previous.map((message) =>
            message.id === assistantId
              ? { ...message, content: `${message.content}${event.text}`, streaming: true }
              : message
          )
        );
      } else if (event.type === "tool") {
        setMessages((previous) =>
          previous.map((message) => {
            if (message.id !== assistantId) return message;
            const tools = [...(message.tools ?? [])];
            const index = tools.findIndex(
              (tool) => tool.name === event.name && tool.status === "running"
            );
            if (event.status === "running") {
              tools.push({ name: event.name, args: event.args ?? "", status: "running" });
            } else if (index >= 0) {
              tools[index] = { ...tools[index], status: "done", result: event.result };
            } else {
              tools.push({
                name: event.name,
                args: event.args ?? "",
                status: "done",
                result: event.result,
              });
            }
            return { ...message, tools };
          })
        );
      } else if (event.type === "error") {
        activeRef.current = null;
        setBusy(false);
        setActiveRequestId(null);
        setMessages((previous) =>
          previous.map((message) =>
            message.id === assistantId
              ? {
                  ...message,
                  streaming: false,
                  error: { message: event.message, hint: event.hint },
                }
              : message
          )
        );
      } else if (event.type === "done") {
        activeRef.current = null;
        setBusy(false);
        setActiveRequestId(null);
        setMessages((previous) =>
          previous.map((message) =>
            message.id === assistantId ? { ...message, streaming: false } : message
          )
        );
        void refresh();
      }
    });
  }, [api, refresh]);

  useEffect(() => {
    const node = scrollRef.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [messages, busy]);

  const resizeTextarea = useCallback(() => {
    const node = textareaRef.current;
    if (!node) return;
    node.style.height = "auto";
    node.style.height = `${Math.min(180, Math.max(48, node.scrollHeight))}px`;
  }, []);

  useEffect(resizeTextarea, [draft, resizeTextarea]);

  const send = useCallback(async () => {
    const text = draft.trim();
    if (busy || (!text && images.length === 0 && files.length === 0)) return;
    const requestId = makeId("req");
    const assistantId = makeId("msg");
    const userMessage: AgentUiMessage = {
      id: makeId("msg"),
      role: "user",
      content: text,
      ...(images.length > 0 ? { images } : {}),
      ...(files.length > 0
        ? {
            attachments: files.map((file) => ({
              name: file.name,
              kind: "file",
            })) as AgentAttachment[],
          }
        : {}),
    };
    const assistantMessage: AgentUiMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      streaming: true,
      tools: [],
    };
    setMessages((previous) => [...previous, userMessage, assistantMessage]);
    setDraft("");
    setImages([]);
    setFiles([]);
    setAttachError(null);
    setBusy(true);
    activeRef.current = { requestId, assistantId };
    setActiveRequestId(requestId);
    try {
      const result = await api.send(requestId, activeId ?? "", text, images, files);
      if (result && result.ok === false) {
        // Backend rejected before spawning a task; no stream events follow.
        activeRef.current = null;
        setBusy(false);
        setActiveRequestId(null);
        setMessages((previous) =>
          previous.map((message) =>
            message.id === assistantId
              ? {
                  ...message,
                  streaming: false,
                  error: { message: result.error ?? t("common.unknownError") },
                }
              : message
          )
        );
      }
    } catch (error) {
      console.warn("[agent] send failed:", error);
      if (activeRef.current?.requestId === requestId) {
        activeRef.current = null;
        setBusy(false);
        setActiveRequestId(null);
        setMessages((previous) =>
          previous.map((message) =>
            message.id === assistantId
              ? { ...message, streaming: false, error: { message: String(error) } }
              : message
          )
        );
      }
    }
  }, [activeId, api, busy, draft, files, images, t]);

  const stop = useCallback(() => {
    if (activeRequestId) void api.abort(activeRequestId);
  }, [activeRequestId, api]);

  const newChat = useCallback(async () => {
    if (busy) return;
    const result = await api.newSession();
    if (result.ok !== false) {
      setSessions(result.sessions ?? []);
      setActiveId(result.activeId);
      setMessages([]);
    }
  }, [api, busy]);

  const selectSession = useCallback(
    async (id: string) => {
      if (busy || id === activeId) return;
      const result = await api.selectSession(id);
      if (result.ok !== false) {
        setSessions(result.sessions ?? []);
        setActiveId(result.activeId);
        setMessages(fromWire(result.messages));
      }
    },
    [activeId, api, busy]
  );

  const deleteSession = useCallback(
    async (id: string) => {
      if (busy) return;
      const result = await api.deleteSession(id);
      if (result.ok !== false) {
        setSessions(result.sessions ?? []);
        setActiveId(result.activeId);
        setMessages(fromWire(result.messages));
      }
    },
    [api, busy]
  );

  const chooseWorkspace = useCallback(async () => {
    const picked = await api.pickWorkspace();
    if (!picked) return;
    const result = await api.setWorkspace(picked);
    if (result.ok !== false && result.workspaceDir) setWorkspaceDir(result.workspaceDir);
  }, [api]);

  const addImageFiles = useCallback(
    async (incoming: FileList | File[]) => {
      const list = Array.from(incoming);
      const prepared = await prepareChatImages(list);
      if (prepared.length === 0) {
        setAttachError(t("agent.attachImage"));
        return;
      }
      setImages((previous) => [...previous, ...prepared].slice(0, 4));
    },
    [t]
  );

  const addTextFiles = useCallback(
    async (incoming: FileList | File[]) => {
      const next: AgentFileInput[] = [];
      for (const file of Array.from(incoming)) {
        if (file.type.startsWith("image/")) continue;
        if (file.size > MAX_FILE_BYTES) {
          setAttachError(`${file.name} > 256KB`);
          continue;
        }
        try {
          next.push({ name: file.name, content: await file.text() });
        } catch {
          setAttachError(file.name);
        }
      }
      if (next.length > 0) {
        setFiles((previous) => [...previous, ...next].slice(0, MAX_FILES));
      }
    },
    []
  );

  const onDrop = useCallback(
    (event: React.DragEvent) => {
      event.preventDefault();
      setDragging(false);
      const dropped = event.dataTransfer?.files;
      if (!dropped?.length) return;
      void addImageFiles(dropped);
      void addTextFiles(dropped);
    },
    [addImageFiles, addTextFiles]
  );

  const activeSession = useMemo(
    () => sessions.find((session) => session.id === activeId),
    [sessions, activeId]
  );

  return (
    <div className="ag-shell">
      <aside className="ag-sidebar">
        <div className="ag-sidebar-head">
          <span className="ag-brand">{t("agent.title")}</span>
          <button type="button" className="ag-icon-btn" onClick={() => void newChat()} disabled={busy}>
            <MessageSquarePlus size={17} aria-hidden="true" />
            <span>{t("agent.newChat")}</span>
          </button>
        </div>

        <div className="ag-workspace">
          <p className="ag-workspace-label">{t("agent.workspace")}</p>
          <button type="button" className="ag-workspace-pick" onClick={() => void chooseWorkspace()}>
            <FolderOpen size={15} aria-hidden="true" />
            <span title={workspaceDir || undefined}>
              {workspaceDir ? baseName(workspaceDir) : t("agent.noWorkspace")}
            </span>
          </button>
          {workspaceDir ? (
            <p className="ag-workspace-path" title={workspaceDir}>
              {workspaceDir}
            </p>
          ) : null}
          {hotkey ? <p className="ag-workspace-hotkey">{hotkey}</p> : null}
        </div>

        <p className="ag-section-title">{t("agent.sessions")}</p>
        <div className="ag-session-list">
          {sessions.length === 0 ? (
            <p className="ag-empty">{t("agent.emptyHint")}</p>
          ) : (
            sessions.map((session) => (
              <div
                key={session.id}
                className={cn("ag-session", session.id === activeId && "is-active")}
              >
                <button
                  type="button"
                  className="ag-session-main"
                  onClick={() => void selectSession(session.id)}
                  disabled={busy}
                >
                  <span className="ag-session-title">{session.title}</span>
                  <span className="ag-session-count">
                    {session.messageCount}
                  </span>
                </button>
                <button
                  type="button"
                  className="ag-icon-only"
                  aria-label={t("agent.renameSession")}
                  onClick={() => {
                    setRenamingId(session.id);
                    setRenameDraft(session.title);
                  }}
                >
                  <Pencil size={13} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className="ag-icon-only"
                  aria-label={t("agent.deleteSession")}
                  onClick={() => void deleteSession(session.id)}
                  disabled={busy}
                >
                  <Trash2 size={13} aria-hidden="true" />
                </button>
                {renamingId === session.id ? (
                  <input
                    className="ag-rename-input"
                    value={renameDraft}
                    autoFocus
                    onChange={(event) => setRenameDraft(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") {
                        void api.renameSession(session.id, renameDraft).then((result) => {
                          if (result.ok !== false) setSessions(result.sessions ?? []);
                          setRenamingId(null);
                        });
                      }
                      if (event.key === "Escape") setRenamingId(null);
                    }}
                    onBlur={() => setRenamingId(null)}
                  />
                ) : null}
              </div>
            ))
          )}
        </div>
      </aside>

      <main className="ag-main" onDrop={onDrop} onDragOver={(event) => event.preventDefault()}>
        <header className="ag-header">
          <h1 className="ag-header-title">
            {activeSession?.title ?? t("agent.newChat")}
          </h1>
          <span className="ag-provider">{providerLabel}</span>
        </header>

        {!providerReady ? (
          <p className="ag-banner" role="alert">
            {t("agent.providerNotReady")}
          </p>
        ) : null}
        {!workspaceDir ? (
          <p className="ag-banner" role="alert">
            {t("agent.noWorkspaceHint")}
          </p>
        ) : null}

        <div className="ag-messages" ref={scrollRef}>
          {messages.length === 0 ? (
            <div className="ag-welcome">
              <p className="ag-welcome-title">{t("agent.title")}</p>
              <p className="ag-welcome-hint">{t("agent.emptyHint")}</p>
            </div>
          ) : (
            messages.map((message) =>
              message.role === "user" ? (
                <div key={message.id} className="ag-row ag-row-user">
                  <div className="ag-bubble ag-bubble-user">
                    {message.images?.map((image, index) => (
                      <img key={index} src={imageUrl(image)} alt="" className="ag-attach-img" />
                    ))}
                    {message.attachments?.map((attachment) => (
                      <span key={attachment.name} className="ag-file-chip">
                        <FileText size={13} aria-hidden="true" />
                        {attachment.name}
                      </span>
                    ))}
                    {message.content ? <p className="ag-user-text">{message.content}</p> : null}
                  </div>
                </div>
              ) : (
                <div key={message.id} className="ag-row ag-row-assistant">
                  <div className="ag-assistant">
                    {message.tools?.map((tool, index) => (
                      <div key={`${tool.name}-${index}`} className="ag-tool">
                        <span className="ag-tool-icon">
                          <Wrench size={13} aria-hidden="true" />
                        </span>
                        <span className="ag-tool-name">{tool.name}</span>
                        <span
                          className={cn(
                            "ag-tool-status",
                            tool.status === "running" && "is-running"
                          )}
                        >
                          {tool.status === "running"
                            ? t("agent.toolRunning")
                            : t("agent.toolDone")}
                        </span>
                        {tool.args ? <code className="ag-tool-args">{tool.args}</code> : null}
                        {tool.status === "done" && tool.result ? (
                          <pre className="ag-tool-result">{tool.result}</pre>
                        ) : null}
                      </div>
                    ))}
                    {message.content ? (
                      <StreamingMarkdown
                        text={message.content}
                        streaming={message.streaming}
                        className="ag-answer"
                      />
                    ) : message.streaming ? (
                      <p className="ag-working">{t("agent.working")}</p>
                    ) : null}
                    {message.error ? (
                      <p className="ag-error" role="alert">
                        {message.error.message}
                        {message.error.hint ? ` — ${message.error.hint}` : ""}
                      </p>
                    ) : null}
                  </div>
                </div>
              )
            )
          )}
        </div>

        <div className="ag-composer-wrap">
          {dragging ? (
            <div className="ag-drop-overlay">{t("agent.dropHint")}</div>
          ) : null}
          <div
            className="ag-composer"
            onDragEnter={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragLeave={(event) => {
              event.preventDefault();
              setDragging(false);
            }}
            onDrop={onDrop}
          >
            {(images.length > 0 || files.length > 0) && (
              <div className="ag-attachments">
                {images.map((image, index) => (
                  <span key={`img-${index}`} className="ag-attach-chip">
                    <img src={imageUrl(image)} alt="" />
                    <button
                      type="button"
                      aria-label="remove"
                      onClick={() => setImages((previous) => previous.filter((_, i) => i !== index))}
                    >
                      ×
                    </button>
                  </span>
                ))}
                {files.map((file, index) => (
                  <span key={`file-${index}`} className="ag-file-chip">
                    <FileText size={13} aria-hidden="true" />
                    {file.name}
                    <button
                      type="button"
                      aria-label="remove"
                      onClick={() => setFiles((previous) => previous.filter((_, i) => i !== index))}
                    >
                      ×
                    </button>
                  </span>
                ))}
              </div>
            )}
            {attachError ? <p className="ag-attach-error">{attachError}</p> : null}
            <textarea
              ref={textareaRef}
              value={draft}
              rows={2}
              placeholder={t("agent.placeholder")}
              aria-label={t("agent.placeholder")}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault();
                  void send();
                }
              }}
            />
            <div className="ag-composer-actions">
              <button
                type="button"
                className="ag-tool-btn"
                onClick={() => imageInputRef.current?.click()}
                aria-label={t("agent.attachImage")}
              >
                <ImagePlus size={17} aria-hidden="true" />
              </button>
              <button
                type="button"
                className="ag-tool-btn"
                onClick={() => fileInputRef.current?.click()}
                aria-label={t("agent.attachFile")}
              >
                <FileText size={17} aria-hidden="true" />
              </button>
              <input
                ref={imageInputRef}
                type="file"
                accept="image/*"
                multiple
                hidden
                onChange={(event) => {
                  if (event.target.files) void addImageFiles(event.target.files);
                  event.target.value = "";
                }}
              />
              <input
                ref={fileInputRef}
                type="file"
                multiple
                hidden
                onChange={(event) => {
                  if (event.target.files) void addTextFiles(event.target.files);
                  event.target.value = "";
                }}
              />
              <span className="ag-composer-spacer" />
              {busy ? (
                <button type="button" className="ag-send is-stop" onClick={stop}>
                  <Square size={15} aria-hidden="true" />
                  {t("agent.stop")}
                </button>
              ) : (
                <button
                  type="button"
                  className="ag-send"
                  onClick={() => void send()}
                  disabled={!draft.trim() && images.length === 0 && files.length === 0}
                >
                  <SendHorizontal size={15} aria-hidden="true" />
                  {t("agent.send")}
                </button>
              )}
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
