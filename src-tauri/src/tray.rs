//! System tray integration.
//!
//! Menu layout (contract §6.3), most-used first. Chat + screenshot build:
//! the tray keeps only the entries the app still has:
//!
//! * 快捷面板 — opens the chat window when that feature is enabled;
//! * 打开控制面板 — opens/focuses the settings window;
//! * 退出 — quits the app (local engines are stopped from `main.rs` on exit).
//!
//! Double-clicking the tray icon (Windows only event) opens the chat window:
//! that is the app's main entry, the settings window stays one menu click away.

use std::sync::Arc;

use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, Wry};

use crate::state::AppState;

pub const TRAY_ID: &str = "lexora-tray";

const MENU_SHOW_SETTINGS: &str = "lexora:show-settings";
const MENU_QUICK_CHAT: &str = "lexora:quick-chat";
const MENU_AGENT: &str = "lexora:agent";
const MENU_QUIT: &str = "lexora:quit";

#[derive(Debug, Clone, Copy)]
struct TrayLabels {
    tooltip: &'static str,
    show_settings: &'static str,
    quick_chat: &'static str,
    agent: &'static str,
    quit: &'static str,
}

fn labels_for(english: bool) -> TrayLabels {
    if english {
        TrayLabels {
            tooltip: "HD Audio Console — Audio devices & effects",
            show_settings: "Open control panel",
            quick_chat: "Quick panel",
            agent: "Agent",
            quit: "Quit HD Audio Console",
        }
    } else {
        TrayLabels {
            tooltip: "HD Audio 控制面板 — 音频设备与音效",
            show_settings: "打开控制面板",
            quick_chat: "快捷面板",
            agent: "智能体",
            quit: "退出 HD Audio 控制面板",
        }
    }
}

fn tray_english(app: &AppHandle) -> bool {
    app.try_state::<Arc<AppState>>()
        .map(|state| {
            state
                .settings
                .get()
                .app
                .language
                .trim()
                .to_ascii_lowercase()
                .starts_with("en")
        })
        .unwrap_or(false)
}

/// Creates the tray icon. Called once from the Tauri `setup` hook.
pub fn setup(app: &tauri::App) -> tauri::Result<()> {
    let menu = build_menu(app.handle())?;
    let icon = match app.default_window_icon() {
        Some(icon) => icon.clone(),
        None => generated_icon(),
    };

    let labels = labels_for(tray_english(app.handle()));
    TrayIconBuilder::with_id(TRAY_ID)
        .icon(icon)
        .tooltip(labels.tooltip)
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| {
            handle_menu_event(app, event.id().0.as_str());
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::DoubleClick {
                button: MouseButton::Left,
                ..
            } = event
            {
                crate::chat::show(tray.app_handle());
            }
        })
        .build(app)?;

    if let Some(state) = app.try_state::<Arc<AppState>>() {
        state.log.info("tray icon created");
    }
    Ok(())
}

/// Rebuilds the tray menu so checked/enabled state follows settings and engine.
pub fn refresh(app: &AppHandle) {
    let Some(tray) = app.tray_by_id(TRAY_ID) else {
        return;
    };
    match build_menu(app) {
        Ok(menu) => {
            if let Err(error) = tray.set_menu(Some(menu)) {
                log_warn(app, &format!("tray menu refresh failed: {error}"));
            }
        }
        Err(error) => log_warn(app, &format!("tray menu build failed: {error}")),
    }
}

fn build_menu(app: &AppHandle) -> tauri::Result<Menu<Wry>> {
    let state = app.try_state::<Arc<AppState>>();
    let chat_enabled = match state.as_ref() {
        Some(state) => state.settings.get().chat.enabled,
        None => false,
    };
    let labels = labels_for(tray_english(app));

    let quick_chat = MenuItem::with_id(app, MENU_QUICK_CHAT, labels.quick_chat, chat_enabled, None::<&str>)?;
    let agent = MenuItem::with_id(app, MENU_AGENT, labels.agent, true, None::<&str>)?;
    let show_settings = MenuItem::with_id(app, MENU_SHOW_SETTINGS, labels.show_settings, true, None::<&str>)?;
    let separator = PredefinedMenuItem::separator(app)?;
    let quit = MenuItem::with_id(app, MENU_QUIT, labels.quit, true, None::<&str>)?;

    Menu::with_items(app, &[&quick_chat, &agent, &show_settings, &separator, &quit])
}

fn handle_menu_event(app: &AppHandle, id: &str) {
    match id {
        MENU_SHOW_SETTINGS => crate::windows::show_settings(app),
        MENU_QUICK_CHAT => crate::chat::show(app),
        MENU_AGENT => crate::agent::toggle(app),
        MENU_QUIT => {
            if let Some(state) = app.try_state::<Arc<AppState>>() {
                state.log.info("quit requested from tray");
                state.set_quitting();
            }
            app.exit(0);
        }
        other => log_warn(app, &format!("unknown tray menu id: {other}")),
    }
}

fn log_warn(app: &AppHandle, message: &str) {
    if let Some(state) = app.try_state::<Arc<AppState>>() {
        state.log.warn(message);
    }
}

/// Fallback tray icon when no window icon is configured (solid square).
fn generated_icon() -> tauri::image::Image<'static> {
    let size: u32 = 32;
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let index = ((y * size + x) * 4) as usize;
            let border = x < 2 || y < 2 || x >= size - 2 || y >= size - 2;
            let (r, g, b) = if border {
                (67, 56, 202)
            } else {
                (99, 102, 241)
            };
            rgba[index] = r;
            rgba[index + 1] = g;
            rgba[index + 2] = b;
            rgba[index + 3] = 255;
        }
    }
    tauri::image::Image::new_owned(rgba, size, size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tray_labels_follow_language_and_omit_manual_local_model_start() {
        let zh = labels_for(false);
        let en = labels_for(true);
        assert_eq!(zh.show_settings, "打开控制面板");
        assert_eq!(zh.quick_chat, "快捷面板");
        assert_eq!(zh.quit, "退出 HD Audio 控制面板");
        assert_eq!(en.show_settings, "Open control panel");
        assert_eq!(en.quick_chat, "Quick panel");
        for label in [zh.tooltip, zh.show_settings, zh.quick_chat, zh.quit, en.tooltip, en.show_settings, en.quick_chat, en.quit] {
            assert!(!label.contains("本地模型") && !label.contains("local model"));
        }
    }
}
