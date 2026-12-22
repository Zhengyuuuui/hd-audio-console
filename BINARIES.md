# 二进制文件补齐说明

以下 20 个二进制文件已提交到仓库，克隆后可直接构建。这里记录它们的来源，万一丢失可按此补齐：

## 图标（7 个，脚本生成）

```
pip install pillow
python scripts/make_audio_icons.py
```

生成：`src-tauri/icons/{icon.png,128x128.png,32x32.png,icon.ico}`、`assets/{icon.png,icon.ico,tray.png}`

## 字体与图片（13 个，从上游仓库取）

上游：https://github.com/monk233/lexora （对应路径原样复制）

- `frontend/src/assets/fonts/familjen-grotesk/latin.woff2`
- `frontend/src/assets/fonts/figtree/latin.woff2`
- `frontend/src/assets/fonts/instrument-sans/latin.woff2`
- `frontend/src/assets/fonts/public-sans/latin.woff2`
- `frontend/src/assets/brands/google-translate.png`
- `frontend/src/assets/brands/voicerss.png`
- `docs/images/logo.png`
- `docs/images/model-service.png`
- `docs/images/picker-skill-switch.png`
- `docs/images/picker.png`
- `docs/images/quicktranslate.png`
- `docs/images/settings.png`
- `docs/images/theme-gallery.png`

补齐后 `git add -A && git commit` 提交一次即可。
