fn main() {
    // Tauri embeds the Windows resource icon at build-script time; make sure
    // replacing icons/* re-runs the script instead of reusing an old cache.
    println!("cargo:rerun-if-changed=icons");
    println!("cargo:rerun-if-changed=icons/icon.ico");
    println!("cargo:rerun-if-changed=icons/icon.png");
    println!("cargo:rerun-if-changed=icons/32x32.png");
    println!("cargo:rerun-if-changed=icons/128x128.png");

    // The name Task Manager's Processes tab shows for a running app is the
    // exe's FileDescription, and tauri-build derives both FileDescription
    // and ProductName from `productName`. The product name itself (window
    // titles, runtime app name, installer) stays "HD Audio 控制面板", so
    // override productName only in the configuration handed to tauri-build
    // through TAURI_CONFIG: the Windows version resource then reads
    // "声卡驱动" while tauri.conf.json is untouched. A TAURI_CONFIG already
    // set by the caller (e.g. `tauri build --config`) is merged, not replaced.
    match std::env::var("TAURI_CONFIG") {
        Ok(existing) => {
            if let Ok(mut value) = serde_json::from_str::<serde_json::Value>(&existing) {
                if let Some(object) = value.as_object_mut() {
                    object.insert(
                        "productName".to_string(),
                        serde_json::Value::String("声卡驱动".to_string()),
                    );
                    if let Ok(merged) = serde_json::to_string(&value) {
                        std::env::set_var("TAURI_CONFIG", merged);
                    }
                }
            }
        }
        Err(_) => std::env::set_var("TAURI_CONFIG", r#"{"productName":"声卡驱动"}"#),
    }

    tauri_build::build()
}
