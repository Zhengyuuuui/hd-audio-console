//! Picker result-panel state shared by the screenshot flow.
//!
//! The global selection trigger (input hooks + UI Automation word capture)
//! was removed; screenshots now open the picker panel directly through
//! `capture.rs`. This module only carries the panel payload, its runtime
//! configuration, and the small visibility/pin flags the windows layer
//! mirrors so capture and recording guards can decide whether a panel is
//! currently on screen.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use serde::Serialize;

use crate::settings::Settings;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub struct PickerPayload {
    pub text: String,
    pub program_name: String,
    /// Physical pixels: mouse position at release (or selection end).
    pub anchor_x: i32,
    pub anchor_y: i32,
    /// DPI scale of the monitor containing the anchor.
    pub scale_factor: f64,
    /// Centre the result panel on the anchor (screenshot image skills) instead
    /// of anchoring it below the pointer like a text-selection toolbar.
    #[serde(default)]
    pub centered: bool,
    pub config: serde_json::Value,
}


/// Visibility/pin flags for the picker panel, stored in `AppState`.
pub struct PickerState {
    picker_visible: AtomicBool,
    toolbar_visible: AtomicBool,
    panel_pinned: AtomicBool,
    panel_open: AtomicBool,
    capture_active: AtomicBool,
    record_active: AtomicBool,
    last_selection: Mutex<Option<PickerPayload>>,
}

impl PickerState {
    pub fn new() -> Self {
        Self {
            picker_visible: AtomicBool::new(false),
            toolbar_visible: AtomicBool::new(false),
            panel_pinned: AtomicBool::new(false),
            panel_open: AtomicBool::new(false),
            capture_active: AtomicBool::new(false),
            record_active: AtomicBool::new(false),
            last_selection: Mutex::new(None),
        }
    }

    /// State pushed by the picker window so outside clicks can be detected.
    pub fn set_picker_visible(&self, visible: bool) {
        self.picker_visible.store(visible, Ordering::Release);
        if !visible {
            self.toolbar_visible.store(false, Ordering::Release);
            self.panel_pinned.store(false, Ordering::Release);
            self.panel_open.store(false, Ordering::Release);
        }
    }

    /// Mirror of the transient toolbar's visibility.
    pub fn set_toolbar_visible(&self, visible: bool) {
        self.toolbar_visible.store(visible, Ordering::Release);
    }

    pub fn set_panel_pinned(&self, pinned: bool) {
        self.panel_pinned.store(pinned, Ordering::Release);
    }

    pub fn set_panel_open(&self, open: bool) {
        self.panel_open.store(open, Ordering::Release);
    }

    pub fn is_panel_open(&self) -> bool {
        self.panel_open.load(Ordering::Acquire)
    }

    /// Marks whether a screenshot overlay is currently active.
    pub fn set_capture_active(&self, active: bool) {
        self.capture_active.store(active, Ordering::Release);
    }

    pub fn is_capture_active(&self) -> bool {
        self.capture_active.load(Ordering::Acquire)
    }

    /// Suspends selection-popup triggers while screen recording is active.
    pub fn set_record_active(&self, active: bool) {
        self.record_active.store(active, Ordering::Release);
    }

    pub fn is_record_active(&self) -> bool {
        self.record_active.load(Ordering::Acquire)
    }

    pub fn last_selection(&self) -> Option<PickerPayload> {
        lock(&self.last_selection).as_ref().cloned()
    }

    pub fn is_panel_pinned(&self) -> bool {
        self.panel_pinned.load(Ordering::Acquire)
    }
}

impl Default for PickerState {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) fn picker_config(settings: &Settings) -> serde_json::Value {
    serde_json::json!({
        "skills": &settings.picker.skills,
        // Screenshot-toolbar ids: the image result panel uses these for quick
        // switching between OCR / translate / explain / custom image skills.
        "captureSkills": &settings.picker.capture_skills,
        "compact": settings.picker.compact,
        "suggestionsAvailable": if settings.is_local_mode() { false } else { settings.online_configured() },
        "defaultTargetLang": &settings.picker.default_target_lang,
        // Search engine used by the built-in `search` skill.
        "searchEngine": &settings.picker.search_engine,
        // Remembered pin preference: the picker restores it when a panel opens.
        "panelPinned": settings.picker.panel_pinned,
        // Panel sizing mode: "auto" grows with content, "scroll" keeps a
        // fixed window and scrolls the panel body.
        "panelMode": &settings.picker.panel_mode,
        // UI language of the picker window: initialises shared/i18n.js.
        "locale": settings.effective_language(),
        // Only enabled custom skills are sent to the picker; the full
        // definition (including the prompt) stays in settings.
        "customSkills": enabled_custom_skill_metadata(settings),
    })
}

pub(crate) fn picker_config_with_engine(
    settings: &Settings,
    engine: &crate::engine::EngineService,
) -> serde_json::Value {
    let mut config = picker_config(settings);
    config["suggestionsAvailable"] = serde_json::json!(engine.suggestions_available());
    config
}

fn enabled_custom_skill_metadata(settings: &Settings) -> Vec<serde_json::Value> {
    settings
        .picker
        .custom_skills
        .iter()
        .filter(|skill| {
            let enabled = if skill.kind == "image" {
                &settings.picker.capture_skills
            } else {
                &settings.picker.skills
            };
            enabled.iter().any(|id| id == &skill.id)
        })
        .map(|skill| {
            serde_json::json!({
                "id": skill.id,
                "label": skill.label,
                "icon": skill.icon,
                "kind": skill.kind,
            })
        })
        .collect()
}

