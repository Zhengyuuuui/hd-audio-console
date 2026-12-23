//! Local-file agent window.
//!
//! A ChatGPT-style chat window backed by the online provider with native
//! function tools, so the model can inspect and change files inside a
//! user-chosen workspace directory (list / read / write / edit / search) and
//! run shell commands there, similar to OpenCode. File tools are confined to
//! the workspace root by canonicalising every resolved path; commands run
//! with the workspace as their working directory.
//!
//! Tool execution is automatic (no per-call approval), by design of this
//! build: the workspace root is the only guardrail, so pick a dedicated
//! project folder and avoid pointing it at home or system directories.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager};

use crate::engine::EngineError;
use crate::settings::{parse_shortcut, normalize_agent_shortcut, Settings, Shortcut};
use crate::state::AppState;

pub const AGENT_LABEL: &str = "agent";
pub const EVENT_STREAM: &str = "agent-stream";
pub const SESSIONS_FILE_NAME: &str = "agent-sessions.json";

const MAX_ROUNDS: usize = 10;
const MAX_READ_BYTES: usize = 200_000;
const MAX_WRITE_BYTES: usize = 512_000;
const MAX_TOOL_OUTPUT_CHARS: usize = 32_000;
const MAX_HISTORY_MESSAGES: usize = 30;
const MAX_HISTORY_CHARS: usize = 60_000;
const COMMAND_TIMEOUT: Duration = Duration::from_secs(60);
const SEARCH_MAX_FILES: usize = 3_000;
const SEARCH_MAX_RESULTS: usize = 60;

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

// ---------------------------------------------------------------------------
// Persisted messages / sessions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AgentImage {
    pub mime: String,
    /// Base64 payload without a `data:` URL prefix.
    pub data: String,
}

/// Metadata of an uploaded text file, persisted with the message. File
/// contents are sent with the request only and never stored.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AgentAttachment {
    pub name: String,
    /// `file` for text files.
    pub kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AgentMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<AgentImage>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<AgentAttachment>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AgentSession {
    id: String,
    title: String,
    created_at: u64,
    updated_at: u64,
    messages: Vec<AgentMessage>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentSessionSummary {
    pub id: String,
    pub title: String,
    pub created_at: u64,
    pub updated_at: u64,
    pub message_count: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentStoreView {
    pub active_id: Option<String>,
    pub sessions: Vec<AgentSessionSummary>,
    pub messages: Vec<AgentMessage>,
}

#[derive(Default)]
struct AgentInner {
    sessions: Vec<AgentSession>,
    active_id: Option<String>,
}

pub struct AgentStore {
    file: PathBuf,
    inner: Mutex<AgentInner>,
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_millis() as u64)
        .unwrap_or(0)
}

fn make_id() -> String {
    format!(
        "{}_{}",
        now_ms(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|value| value.subsec_nanos())
            .unwrap_or(0)
    )
}

impl AgentStore {
    pub fn load(file: PathBuf) -> Self {
        let mut store = Self {
            file,
            inner: Mutex::new(AgentInner::default()),
        };
        if let Ok(bytes) = std::fs::read(&store.file) {
            if let Ok(saved) = serde_json::from_slice::<AgentInner>(&bytes) {
                if !saved.sessions.is_empty() {
                    *lock(&store.inner) = saved;
                }
            }
        }
        store
    }

    fn persist(&self) {
        let Ok(inner) = self.inner.lock() else {
            return;
        };
        if let Some(parent) = self.file.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(bytes) = serde_json::to_vec(&*inner) {
            let tmp = self.file.with_extension("tmp");
            if std::fs::write(&tmp, bytes).is_ok() {
                let _ = std::fs::rename(&tmp, &self.file);
            }
        }
    }

    pub fn view(&self) -> AgentStoreView {
        let inner = lock(&self.inner);
        let messages = inner
            .active_id
            .as_ref()
            .and_then(|id| inner.sessions.iter().find(|session| &session.id == id))
            .map(|session| session.messages.clone())
            .unwrap_or_default();
        AgentStoreView {
            active_id: inner.active_id.clone(),
            sessions: inner
                .sessions
                .iter()
                .map(|session| AgentSessionSummary {
                    id: session.id.clone(),
                    title: session.title.clone(),
                    created_at: session.created_at,
                    updated_at: session.updated_at,
                    message_count: session.messages.len(),
                })
                .collect(),
            messages,
        }
    }

    pub fn new_session(&self) -> AgentStoreView {
        let mut inner = lock(&self.inner);
        let now = now_ms();
        let session = AgentSession {
            id: make_id(),
            title: "新对话".to_string(),
            created_at: now,
            updated_at: now,
            messages: Vec::new(),
        };
        inner.active_id = Some(session.id.clone());
        inner.sessions.insert(0, session);
        drop(inner);
        self.persist();
        self.view()
    }

    pub fn select(&self, id: &str) -> Option<AgentStoreView> {
        let mut inner = lock(&self.inner);
        if !inner.sessions.iter().any(|session| session.id == id) {
            return None;
        }
        inner.active_id = Some(id.to_string());
        drop(inner);
        self.persist();
        Some(self.view())
    }

    pub fn delete(&self, id: &str) -> AgentStoreView {
        let mut inner = lock(&self.inner);
        inner.sessions.retain(|session| session.id != id);
        if inner.active_id.as_deref() == Some(id) {
            inner.active_id = inner.sessions.first().map(|session| session.id.clone());
        }
        drop(inner);
        self.persist();
        self.view()
    }

    pub fn rename(&self, id: &str, title: &str) -> Option<AgentStoreView> {
        let title = title.trim();
        if title.is_empty() {
            return None;
        }
        let mut inner = lock(&self.inner);
        let session = inner.sessions.iter_mut().find(|session| session.id == id)?;
        session.title = title.chars().take(60).collect();
        session.updated_at = now_ms();
        drop(inner);
        self.persist();
        Some(self.view())
    }

    /// Appends the user and assistant messages of one completed turn.
    pub fn append_turn(&self, session_id: &str, user: AgentMessage, assistant: AgentMessage) {
        let mut inner = lock(&self.inner);
        let Some(session) = inner.sessions.iter_mut().find(|session| session.id == session_id)
        else {
            return;
        };
        if session.messages.first().map(|message| message.role.as_str()) == Some("user")
            && session.title == "新对话"
        {
            session.title = user
                .content
                .split_whitespace()
                .next()
                .unwrap_or("新对话")
                .chars()
                .take(24)
                .collect();
        }
        session.messages.push(user);
        session.messages.push(assistant);
        session.updated_at = now_ms();
        drop(inner);
        self.persist();
    }

    pub fn messages_for(&self, session_id: &str) -> Vec<AgentMessage> {
        lock(&self.inner)
            .sessions
            .iter()
            .find(|session| session.id == session_id)
            .map(|session| session.messages.clone())
            .unwrap_or_default()
    }
}

pub fn session_path(data_dir: &Path) -> PathBuf {
    data_dir.join(SESSIONS_FILE_NAME)
}

// ---------------------------------------------------------------------------
// Tool definitions and execution (confined to the workspace root)
// ---------------------------------------------------------------------------

pub fn tool_definitions() -> serde_json::Value {
    let path_param = serde_json::json!({
        "type": "string",
        "description": "Path relative to the workspace root (e.g. \"src/main.rs\"). Absolute paths inside the workspace are also accepted."
    });
    serde_json::json!([
        {
            "type": "function",
            "function": {
                "name": "list_dir",
                "description": "List the entries of a directory inside the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": { "path": path_param.clone() },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a text file inside the workspace and return its contents.",
                "parameters": {
                    "type": "object",
                    "properties": { "path": path_param.clone() },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a text file inside the workspace. Parent directories are created automatically.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": path_param.clone(),
                        "content": { "type": "string", "description": "Full new file content." }
                    },
                    "required": ["path", "content"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace text in an existing workspace file. Set replaceAll to replace every occurrence; otherwise only the first occurrence is replaced.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": path_param.clone(),
                        "find": { "type": "string", "description": "Exact text to find." },
                        "replace": { "type": "string", "description": "Replacement text." },
                        "replaceAll": { "type": "boolean", "default": false }
                    },
                    "required": ["path", "find", "replace"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "search_text",
                "description": "Case-insensitive substring search across workspace text files. Returns file paths, line numbers and matching lines.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Text to search for." },
                        "path": { "type": "string", "description": "Optional directory (relative to the workspace root) to search under." }
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Run a shell command in the workspace root (PowerShell on Windows). Captures combined stdout/stderr with a 60 second timeout.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string", "description": "Command line to run, e.g. \"npm test\" or \"Get-ChildItem\". Shell pipelines are allowed." }
                    },
                    "required": ["command"]
                }
            }
        }
    ])
}

fn tool_error(message: impl Into<String>) -> String {
    serde_json::json!({ "ok": false, "error": message.into() }).to_string()
}

fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_string()
    } else {
        let mut out: String = text.chars().take(max).collect();
        out.push_str("\n…（已截断）");
        out
    }
}

/// Resolves `raw` against the canonical workspace `root`, rejecting anything
/// that escapes the root (including `..` segments and symlinks).
fn resolve_in_workspace(root: &Path, raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("路径不能为空。".to_string());
    }
    let candidate = if Path::new(trimmed).is_absolute() {
        PathBuf::from(trimmed)
    } else {
        root.join(trimmed)
    };
    // Canonicalise the deepest existing ancestor, then re-append the rest so
    // non-existent targets (write_file) still get a checked absolute path.
    let mut probe = candidate.clone();
    let mut suffix: Vec<std::ffi::OsString> = Vec::new();
    while !probe.exists() {
        match probe.file_name() {
            Some(name) => {
                suffix.push(name.to_os_string());
                if !probe.pop() {
                    return Err(format!("无法解析路径：{raw}"));
                }
            }
            None => return Err(format!("路径超出工作区：{raw}")),
        }
    }
    let mut resolved = probe
        .canonicalize()
        .map_err(|error| format!("无法解析路径 {raw}：{error}"))?;
    for part in suffix.iter().rev() {
        resolved.push(part);
    }
    if resolved != root && !resolved.starts_with(root) {
        return Err(format!("路径超出工作区：{raw}"));
    }
    Ok(resolved)
}

fn get_str<'a>(args: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(|value| value.as_str())
}

fn relative_display(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .map(|value| value.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| path.to_string_lossy().into_owned())
}

fn list_dir(root: &Path, path: &Path) -> String {
    let Ok(entries) = std::fs::read_dir(path) else {
        return tool_error(format!("无法读取目录：{}", relative_display(root, path)));
    };
    let mut items: Vec<serde_json::Value> = entries
        .flatten()
        .filter_map(|entry| {
            let file_type = entry.file_type().ok()?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let kind = if file_type.is_dir() {
                "dir"
            } else if file_type.is_file() {
                "file"
            } else {
                "other"
            };
            Some(serde_json::json!({
                "name": name,
                "type": kind,
                "size": file_type.is_file().then(|| entry.metadata().ok().map(|meta| meta.len()).unwrap_or(0)),
            }))
        })
        .collect();
    items.sort_by(|a, b| {
        let a_name = a.get("name").and_then(|value| value.as_str()).unwrap_or("");
        let b_name = b.get("name").and_then(|value| value.as_str()).unwrap_or("");
        a_name.to_lowercase().cmp(&b_name.to_lowercase())
    });
    serde_json::json!({ "ok": true, "path": relative_display(root, path), "entries": items }).to_string()
}

fn read_file(root: &Path, path: &Path) -> String {
    let Ok(metadata) = std::fs::metadata(path) else {
        return tool_error(format!("文件不存在：{}", relative_display(root, path)));
    };
    if !metadata.is_file() {
        return tool_error(format!("不是文件：{}", relative_display(root, path)));
    }
    if metadata.len() > MAX_READ_BYTES as u64 {
        return tool_error(format!(
            "文件过大（{} 字节，上限 {}）：{}",
            metadata.len(),
            MAX_READ_BYTES,
            relative_display(root, path)
        ));
    }
    let Ok(bytes) = std::fs::read(path) else {
        return tool_error(format!("无法读取文件：{}", relative_display(root, path)));
    };
    if bytes.iter().take(8192).any(|byte| *byte == 0) {
        return tool_error(format!("二进制文件无法读取：{}", relative_display(root, path)));
    }
    serde_json::json!({
        "ok": true,
        "path": relative_display(root, path),
        "content": String::from_utf8_lossy(&bytes).into_owned(),
    })
    .to_string()
}

fn write_file(root: &Path, path: &Path, content: &str) -> String {
    if content.len() > MAX_WRITE_BYTES {
        return tool_error(format!("写入内容过大（上限 {} 字节）。", MAX_WRITE_BYTES));
    }
    if let Some(parent) = path.parent() {
        if let Err(error) = std::fs::create_dir_all(parent) {
            return tool_error(format!("无法创建目录：{error}"));
        }
    }
    match std::fs::write(path, content) {
        Ok(()) => serde_json::json!({
            "ok": true,
            "path": relative_display(root, path),
            "bytes": content.len(),
        })
        .to_string(),
        Err(error) => tool_error(format!("写入失败：{error}")),
    }
}

fn edit_file(root: &Path, path: &Path, find: &str, replace: &str, replace_all: bool) -> String {
    if find.is_empty() {
        return tool_error("find 不能为空。".to_string());
    }
    let parsed: serde_json::Value =
        serde_json::from_str(&read_file(root, path)).unwrap_or_default();
    let Some(raw) = parsed
        .get("content")
        .and_then(|value| value.as_str())
        .map(str::to_string)
    else {
        // read_file already produced the error payload.
        return read_file(root, path);
    };
    if !raw.contains(find) {
        return tool_error(format!("未找到要替换的文本：{}", relative_display(root, path)));
    }
    let updated = if replace_all {
        raw.replace(find, replace)
    } else {
        raw.replacen(find, replace, 1)
    };
    write_file(root, path, &updated)
}

fn is_skipped_dir(name: &str) -> bool {
    matches!(name, ".git" | "node_modules" | "target" | ".venv" | "__pycache__")
}

fn search_text(root: &Path, start: &Path, query: &str) -> String {
    let needle = query.trim().to_lowercase();
    if needle.is_empty() {
        return tool_error("搜索词不能为空。".to_string());
    }
    let mut results: Vec<serde_json::Value> = Vec::new();
    let mut visited = 0usize;
    let mut stack: Vec<(PathBuf, usize)> = vec![(start.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        if results.len() >= SEARCH_MAX_RESULTS || visited >= SEARCH_MAX_FILES {
            break;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if results.len() >= SEARCH_MAX_RESULTS || visited >= SEARCH_MAX_FILES {
                break;
            }
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            if file_type.is_dir() {
                if depth < 8 && !is_skipped_dir(&name) {
                    stack.push((entry.path(), depth + 1));
                }
            } else if file_type.is_file() {
                visited += 1;
                let path = entry.path();
                let Ok(metadata) = std::fs::metadata(&path) else {
                    continue;
                };
                if metadata.len() > 512_000 {
                    continue;
                }
                let Ok(bytes) = std::fs::read(&path) else {
                    continue;
                };
                if bytes.iter().take(8192).any(|byte| *byte == 0) {
                    continue;
                }
                for (index, line) in String::from_utf8_lossy(&bytes).lines().enumerate() {
                    if line.to_lowercase().contains(&needle) {
                        results.push(serde_json::json!({
                            "path": relative_display(root, &path),
                            "line": index + 1,
                            "text": truncate_chars(line.trim(), 240),
                        }));
                        if results.len() >= SEARCH_MAX_RESULTS {
                            break;
                        }
                    }
                }
            }
        }
    }
    serde_json::json!({ "ok": true, "query": query, "results": results }).to_string()
}

async fn run_command(root: &Path, command: &str) -> String {
    let command = command.trim();
    if command.is_empty() {
        return tool_error("命令不能为空。".to_string());
    }
    #[cfg(windows)]
    let mut process = tokio::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", command])
        .current_dir(root);
    #[cfg(not(windows))]
    let mut process = tokio::process::Command::new("sh")
        .args(["-c", command])
        .current_dir(root);
    process.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    let output = match tokio::time::timeout(COMMAND_TIMEOUT, process.output()).await {
        Ok(Ok(output)) => output,
        Ok(Err(error)) => return tool_error(format!("无法启动命令：{error}")),
        Err(_) => {
            return serde_json::json!({
                "ok": false,
                "error": format!("命令超时（{} 秒）", COMMAND_TIMEOUT.as_secs()),
                "command": command,
            })
            .to_string()
        }
    };
    let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !stderr.trim().is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str(&stderr);
    }
    serde_json::json!({
        "ok": output.status.success(),
        "exitCode": output.status.code(),
        "command": command,
        "output": truncate_chars(&combined, MAX_TOOL_OUTPUT_CHARS),
    })
    .to_string()
}

/// Executes one tool call. All file paths are resolved inside `root`.
pub async fn execute_tool(name: &str, args: &serde_json::Value, root: &Path) -> String {
    match name {
        "list_dir" => {
            let Some(raw) = get_str(args, "path") else {
                return tool_error("list_dir 缺少 path 参数。".to_string());
            };
            match resolve_in_workspace(root, raw) {
                Ok(path) => list_dir(root, &path),
                Err(error) => tool_error(error),
            }
        }
        "read_file" => {
            let Some(raw) = get_str(args, "path") else {
                return tool_error("read_file 缺少 path 参数。".to_string());
            };
            match resolve_in_workspace(root, raw) {
                Ok(path) => read_file(root, &path),
                Err(error) => tool_error(error),
            }
        }
        "write_file" => {
            let (Some(raw), Some(content)) = (get_str(args, "path"), get_str(args, "content"))
            else {
                return tool_error("write_file 需要 path 与 content 参数。".to_string());
            };
            match resolve_in_workspace(root, raw) {
                Ok(path) => write_file(root, &path, content),
                Err(error) => tool_error(error),
            }
        }
        "edit_file" => {
            let (Some(raw), Some(find), Some(replace)) =
                (get_str(args, "path"), get_str(args, "find"), get_str(args, "replace"))
            else {
                return tool_error("edit_file 需要 path、find 与 replace 参数。".to_string());
            };
            let replace_all = args.get("replaceAll").and_then(|value| value.as_bool()).unwrap_or(false);
            match resolve_in_workspace(root, raw) {
                Ok(path) => edit_file(root, &path, find, replace, replace_all),
                Err(error) => tool_error(error),
            }
        }
        "search_text" => {
            let Some(query) = get_str(args, "query") else {
                return tool_error("search_text 缺少 query 参数。".to_string());
            };
            let start = match get_str(args, "path") {
                Some(raw) => match resolve_in_workspace(root, raw) {
                    Ok(path) => path,
                    Err(error) => return tool_error(error),
                },
                None => root.to_path_buf(),
            };
            search_text(root, &start, query)
        }
        "run_command" => {
            let Some(command) = get_str(args, "command") else {
                return tool_error("run_command 缺少 command 参数。".to_string());
            };
            run_command(root, command).await
        }
        other => tool_error(format!("未知工具：{other}")),
    }
}

// ---------------------------------------------------------------------------
// Window helpers
// ---------------------------------------------------------------------------

pub fn is_visible(app: &AppHandle) -> bool {
    app.get_webview_window(AGENT_LABEL)
        .map(|window| window.is_visible().unwrap_or(false))
        .unwrap_or(false)
}

pub fn show(app: &AppHandle) {
    if let Some(window) = app.get_webview_window(AGENT_LABEL) {
        let _ = window.show();
        let _ = window.set_focus();
    }
}

pub fn hide(app: &AppHandle) {
    if let Some(window) = app.get_webview_window(AGENT_LABEL) {
        let _ = window.hide();
    }
}

pub fn toggle(app: &AppHandle) {
    if is_visible(app) {
        hide(app);
    } else {
        show(app);
    }
}

// ---------------------------------------------------------------------------
// Global hotkey thread (RegisterHotKey message loop)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum HotkeyCommand {
    Register(Shortcut),
    Unregister,
}

struct HotkeyRequest {
    command: HotkeyCommand,
    reply: mpsc::Sender<Result<(), String>>,
}

const HOTKEY_ID: i32 = 0x4147; // 'AG'
const HOTKEY_RELOAD_MESSAGE: u32 = 0x8003;
static HOTKEY_THREAD_ID: AtomicU32 = AtomicU32::new(0);
static CURRENT_HOTKEY: Mutex<Option<Shortcut>> = Mutex::new(None);
static PENDING_HOTKEY: Mutex<Option<HotkeyRequest>> = Mutex::new(None);

fn registered_shortcut() -> Option<Shortcut> {
    *lock(&CURRENT_HOTKEY)
}

fn request_command(command: HotkeyCommand) -> Result<(), String> {
    let thread_id = HOTKEY_THREAD_ID.load(Ordering::SeqCst);
    if thread_id == 0 {
        return Err("智能体快捷键线程尚未就绪。".to_string());
    }
    let (reply_tx, reply_rx) = mpsc::channel();
    *lock(&PENDING_HOTKEY) = Some(HotkeyRequest {
        command,
        reply: reply_tx,
    });
    let posted = unsafe {
        windows::Win32::UI::WindowsAndMessaging::PostThreadMessageW(
            thread_id,
            HOTKEY_RELOAD_MESSAGE,
            windows::Win32::Foundation::WPARAM(0),
            windows::Win32::Foundation::LPARAM(0),
        )
    };
    if posted.is_err() {
        *lock(&PENDING_HOTKEY) = None;
        return Err("无法通知快捷键线程。".to_string());
    }
    reply_rx
        .recv_timeout(Duration::from_secs(5))
        .map_err(|_| "等待快捷键线程响应超时。".to_string())?
}

pub fn set_hotkey(app: &AppHandle, raw: &str) -> Result<String, String> {
    let normalized = normalize_agent_shortcut(raw);
    let shortcut = parse_shortcut(&normalized)
        .ok_or_else(|| format!("快捷键格式无效：{raw}"))?;
    if registered_shortcut() == Some(shortcut) {
        return persist_hotkey(app, &normalized);
    }
    request_command(HotkeyCommand::Register(shortcut))?;
    persist_hotkey(app, &normalized)
}

fn persist_hotkey(app: &AppHandle, shortcut: &str) -> Result<String, String> {
    let Some(state) = app.try_state::<Arc<AppState>>() else {
        return Ok(shortcut.to_string());
    };
    let updated = state
        .settings
        .update_json(serde_json::json!({ "agent": { "hotkey": shortcut } }))
        .map_err(|error| format!("保存快捷键失败：{error}"))?;
    Ok(updated.agent.hotkey)
}

pub fn sync_hotkey(app: &AppHandle, settings: &Settings) {
    let desired = parse_shortcut(&settings.agent.hotkey)
        .or_else(|| parse_shortcut("Ctrl+Alt+A"));
    if desired == registered_shortcut() {
        return;
    }
    let Some(shortcut) = desired else {
        return;
    };
    if let Err(error) = request_command(HotkeyCommand::Register(shortcut)) {
        if let Some(state) = app.try_state::<Arc<AppState>>() {
            state.log.warn(&format!(
                "agent hotkey {} sync failed: {error}",
                shortcut.label()
            ));
        }
    }
}

pub fn start_hotkey_listener(app: AppHandle) {
    let thread_app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("lexora-agent-hotkey".to_string())
        .spawn(move || {
            use windows::Win32::System::Threading::GetCurrentThreadId;
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                RegisterHotKey, UnregisterHotKey, HOT_KEY_MODIFIERS,
            };
            use windows::Win32::UI::WindowsAndMessaging::{
                GetMessageW, PeekMessageW, MSG, PM_NOREMOVE, WM_HOTKEY,
            };

            fn register(shortcut: Shortcut) -> windows::core::Result<()> {
                let (modifiers, virtual_key) = crate::capture::native_hotkey(shortcut);
                unsafe {
                    RegisterHotKey(None, HOTKEY_ID, HOT_KEY_MODIFIERS(modifiers), virtual_key)
                }
            }

            let thread_id = unsafe { GetCurrentThreadId() };
            let mut queue_message = MSG::default();
            unsafe {
                let _ = PeekMessageW(&mut queue_message, None, 0, 0, PM_NOREMOVE);
            }
            HOTKEY_THREAD_ID.store(thread_id, Ordering::SeqCst);

            if let Some(state) = thread_app.try_state::<Arc<AppState>>() {
                let settings = state.settings.get();
                if let Some(shortcut) = parse_shortcut(&settings.agent.hotkey) {
                    match register(shortcut) {
                        Ok(()) => {
                            *lock(&CURRENT_HOTKEY) = Some(shortcut);
                            state.log.info(&format!(
                                "agent hotkey registered: {}",
                                shortcut.label()
                            ));
                        }
                        Err(error) => {
                            state.log.warn(&format!(
                                "agent hotkey {} registration failed: {error:?}",
                                shortcut.label()
                            ));
                        }
                    }
                }
            }

            loop {
                let mut message = MSG::default();
                let result = unsafe { GetMessageW(&mut message, None, 0, 0) };
                if result.0 <= 0 {
                    break;
                }
                if message.message == HOTKEY_RELOAD_MESSAGE {
                    let Some(request) = lock(&PENDING_HOTKEY).take() else {
                        continue;
                    };
                    match request.command {
                        HotkeyCommand::Register(shortcut) => {
                            unsafe {
                                let _ = UnregisterHotKey(None, HOTKEY_ID);
                            }
                            match register(shortcut) {
                                Ok(()) => {
                                    *lock(&CURRENT_HOTKEY) = Some(shortcut);
                                    let _ = request.reply.send(Ok(()));
                                }
                                Err(error) => {
                                    *lock(&CURRENT_HOTKEY) = None;
                                    let _ = request.reply
                                        .send(Err(format!("快捷键注册失败：{error:?}")));
                                }
                            }
                        }
                        HotkeyCommand::Unregister => {
                            unsafe {
                                let _ = UnregisterHotKey(None, HOTKEY_ID);
                            }
                            *lock(&CURRENT_HOTKEY) = None;
                            let _ = request.reply.send(Ok(()));
                        }
                    }
                    continue;
                }
                if message.message != WM_HOTKEY || message.wParam.0 as i32 != HOTKEY_ID {
                    continue;
                }
                let app = thread_app.clone();
                tauri::async_runtime::spawn(async move {
                    toggle(&app);
                });
            }
        });
    if let Err(error) = spawned {
        if let Some(state) = app.try_state::<Arc<AppState>>() {
            state
                .log
                .warn(&format!("could not start agent hotkey thread: {error}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_resolution_blocks_escape() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        assert!(resolve_in_workspace(&root, "src/main.rs").is_ok());
        assert!(resolve_in_workspace(&root, "../escape.txt").is_err());
        assert!(resolve_in_workspace(&root, "/etc/passwd").is_err());
        assert!(resolve_in_workspace(&root, "").is_err());
    }

    #[test]
    fn tool_definitions_cover_file_tools() {
        let definitions = tool_definitions();
        let names: Vec<String> = definitions
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|definition| {
                definition
                    .get("function")
                    .and_then(|function| function.get("name"))
                    .and_then(|name| name.as_str())
                    .map(str::to_string)
            })
            .collect();
        assert_eq!(
            names,
            vec![
                "list_dir",
                "read_file",
                "write_file",
                "edit_file",
                "search_text",
                "run_command"
            ]
        );
    }

    #[test]
    fn write_then_read_and_edit_round_trip() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().canonicalize().unwrap();
            let written = execute_tool(
                "write_file",
                &serde_json::json!({ "path": "a/b.txt", "content": "hello world" }),
                &root,
            )
            .await;
            assert!(written.contains("\"ok\":true"), "write failed: {written}");
            let edited = execute_tool(
                "edit_file",
                &serde_json::json!({ "path": "a/b.txt", "find": "world", "replace": "agent" }),
                &root,
            )
            .await;
            assert!(edited.contains("hello agent"), "edit failed: {edited}");
            let read =
                execute_tool("read_file", &serde_json::json!({ "path": "a/b.txt" }), &root).await;
            assert!(read.contains("hello agent"), "read failed: {read}");
            let escaped = execute_tool(
                "read_file",
                &serde_json::json!({ "path": "../secret.txt" }),
                &root,
            )
            .await;
            assert!(escaped.contains("\"ok\":false"), "escape allowed: {escaped}");
        });
    }
}
