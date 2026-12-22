#!/usr/bin/env node
/**
 * Smoke test for a built HDAudioConsole.exe (Windows only, Node 22+).
 *
 *   node tests/smoke-windows.mjs [path-to-exe]     default: release/HDAudioConsole.exe
 *
 * Starts the real exe with an empty temporary data dir and a local
 * OpenAI-compatible stub, enters Base URL + key on the settings page the way a
 * user would, then checks icon, process name, tray tooltip, both hotkeys, the
 * quick panel, screenshot Q&A and the visible wording.
 *
 * It presses real keys and moves the mouse: leave the machine alone meanwhile.
 * Run it from a normal, non-administrator terminal: WebView2 ignores the
 * debugging port variable in elevated processes (CI sets a machine policy).
 * Screenshots are written to .tmp-ui/smoke/.
 */
import { spawn, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import http from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { CdpClient, delay, listTargets } from "./r2/lib/cdp.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const exe = path.resolve(process.argv[2] || path.join(root, "release", "HDAudioConsole.exe"));
const icon = path.join(root, "src-tauri", "icons", "icon.ico");
const shots = path.join(root, ".tmp-ui", "smoke");
const dataDir = mkdtempSync(path.join(tmpdir(), "hdaudio-smoke-"));
const CDP_PORT = 9349;
const APP_NAME = "HD Audio 控制面板";
const API_KEY = "smoke-key";
const MODEL = "smoke-model";
const hasBannedWord = (text) => /lexora/i.test(text) || /翻译|聊|\bAI\b/.test(text);
const KEY = { alt: 0x12, space: 0x20, win: 0x5b, shift: 0x10, x: 0x58 };

const results = [];
const requests = [];
let app;

function assert(ok, message) {
  if (!ok) throw new Error(message);
}

async function check(name, fn) {
  let line;
  try {
    const detail = await fn();
    line = `${detail?.skip ? "SKIP" : "PASS"}  ${name}${detail ? `：${detail.skip || detail}` : ""}`;
  } catch (error) {
    line = `FAIL  ${name}：${error.message}`;
  }
  results.push(line);
  console.log(line);
}

async function until(what, fn, timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  let last;
  while (Date.now() < deadline) {
    assert(app.exitCode === null, `程序已退出（${app.exitCode}）\n${logTail()}`);
    try {
      last = await fn();
      if (last) return last;
    } catch (error) {
      last = error.message;
    }
    await delay(150);
  }
  throw new Error(`等待超时：${what}（${JSON.stringify(last)}）\n${logTail()}`);
}

function readLog() {
  try {
    return readFileSync(path.join(dataDir, "logs", "main.log"), "utf8");
  } catch {
    return "";
  }
}
const logTail = () => readLog().trim().split(/\r?\n/).slice(-12).join("\n");

/* ---- Windows helpers (PowerShell) ---------------------------------------- */
const quote = (value) => `'${String(value).replace(/'/g, "''")}'`;
const encode = (script) => Buffer.from(script, "utf16le").toString("base64");

function ps(script) {
  const source = `$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
[Console]::OutputEncoding=[Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms,System.Drawing
Add-Type -Namespace Native -Name Input -MemberDefinition '
[DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
[DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
[DllImport("user32.dll")] public static extern void keybd_event(byte vk, byte scan, uint flags, UIntPtr extra);
[DllImport("user32.dll")] public static extern void mouse_event(uint flags, int x, int y, uint data, UIntPtr extra);'
[void][Native.Input]::SetProcessDPIAware()
${script}`;
  const result = spawnSync("powershell.exe", ["-NoProfile", "-EncodedCommand", encode(source)], {
    encoding: "utf8",
    timeout: 60000,
    windowsHide: true,
  });
  assert(result.status === 0, `PowerShell 失败：${(result.stderr || String(result.error)).slice(0, 500)}`);
  return result.stdout.trim();
}

function pressKeys(...keys) {
  const send = (list, flags) =>
    `foreach($k in ${list.join(",")}){[Native.Input]::keybd_event($k,0,${flags},[UIntPtr]::Zero);Start-Sleep -m 50}`;
  ps(`${send(keys, 0)}\n${send([...keys].reverse(), 2)}`);
}

function dragMouse(from, to) {
  ps(`[void][Native.Input]::SetCursorPos(${from.x},${from.y});Start-Sleep -m 200
[Native.Input]::mouse_event(2,0,0,0,[UIntPtr]::Zero);Start-Sleep -m 100
foreach($i in 1..12){[void][Native.Input]::SetCursorPos(${from.x}+${to.x - from.x}*$i/12,${from.y}+${to.y - from.y}*$i/12);Start-Sleep -m 30}
[Native.Input]::mouse_event(4,0,0,0,[UIntPtr]::Zero)`);
}

function screenshot(name) {
  const file = path.join(shots, name);
  ps(`$b=[Windows.Forms.SystemInformation]::VirtualScreen
$bmp=New-Object Drawing.Bitmap $b.Width,$b.Height
[Drawing.Graphics]::FromImage($bmp).CopyFromScreen($b.X,$b.Y,0,0,$b.Size)
$bmp.Save(${quote(file)},[Drawing.Imaging.ImageFormat]::Png)`);
  return file;
}

/** Average lightness (0-1) of a screenshot region. */
function lightness(file, rect) {
  return Number(
    ps(`$b=New-Object Drawing.Bitmap ${quote(file)};$sum=0;$n=0
for($x=${rect.x + 24};$x -lt [math]::Min(${rect.x + rect.width - 24},$b.Width);$x+=11){
for($y=${rect.y + 24};$y -lt [math]::Min(${rect.y + rect.height - 24},$b.Height);$y+=11){
$sum+=$b.GetPixel($x,$y).GetBrightness();$n++}}
[math]::Round($sum/$n,3).ToString([Globalization.CultureInfo]::InvariantCulture)`)
  );
}

/** Full-screen window in one colour, shown behind the always-on-top panel. */
function backdrop(color) {
  const script = `Add-Type -AssemblyName System.Windows.Forms,System.Drawing
$f=New-Object Windows.Forms.Form;$f.FormBorderStyle='None';$f.WindowState='Maximized';$f.ShowInTaskbar=$false
$f.BackColor=${quote(color)};[Windows.Forms.Application]::Run($f)`;
  return spawn("powershell.exe", ["-NoProfile", "-EncodedCommand", encode(script)], { stdio: "ignore" });
}

/* ---- pages (WebView2 DevTools) ------------------------------------------- */
async function connect(name, matches) {
  const target = await until(
    `页面 ${name}`,
    async () =>
      (await listTargets(CDP_PORT)).find((item) => {
        const url = URL.canParse(item.url) ? new URL(item.url) : null;
        return url?.hostname === "tauri.localhost" && matches(url);
      }),
    60000
  );
  const page = new CdpClient(target.webSocketDebuggerUrl);
  await page.ready;
  await until(`${name} 加载完成`, () => page.evaluate(`document.readyState === "complete" && document.body.innerText.length > 0`));
  return page;
}

const isVisible = (page) => page.evaluate(`window.__TAURI__.window.getCurrentWindow().isVisible()`);
const exists = (page, selector) => page.evaluate(`!!document.querySelector(${JSON.stringify(selector)})`);

async function click(page, selector) {
  await until(selector, () => exists(page, selector));
  await page.evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);
  await delay(120);
}

async function fill(page, selector, value) {
  await until(selector, () => exists(page, selector));
  await page.evaluate(`(() => {
    const el = document.querySelector(${JSON.stringify(selector)});
    el.focus();
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), "value").set.call(el, ${JSON.stringify(value)});
    el.dispatchEvent(new Event("input", { bubbles: true }));
  })()`);
  await delay(120);
}

async function choose(page, id, value) {
  await click(page, `#${id}`);
  await click(page, `[data-testid="${id}-option"][data-value="${value}"]`);
}

/** Every text a page can show: text nodes, field values and tooltips/labels. */
const VISIBLE_TEXT = `(() => {
  const texts = [document.title];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) texts.push(walker.currentNode.data);
  for (const el of document.body.querySelectorAll("*")) {
    for (const name of ["title", "placeholder", "aria-label", "data-tip", "alt"]) texts.push(el.getAttribute(name) || "");
    if (el.matches("input, textarea")) texts.push(el.value);
  }
  return texts.map((text) => text.trim()).filter(Boolean);
})()`;

let textsRead = 0;
async function bannedTexts(where, page) {
  const texts = await page.evaluate(VISIBLE_TEXT);
  textsRead += texts.length;
  return texts.filter(hasBannedWord).map((text) => `${where}「${text.slice(0, 60)}」`);
}

/* ---- OpenAI-compatible stub ---------------------------------------------- */
const stub = http.createServer((request, response) => {
  let raw = "";
  request.on("data", (chunk) => (raw += chunk));
  request.on("end", () => {
    const send = (type, body) => response.writeHead(200, { "content-type": type }).end(body);
    if (request.url.endsWith("/models")) {
      return send("application/json", JSON.stringify({ object: "list", data: [{ id: MODEL, object: "model" }] }));
    }
    const body = JSON.parse(raw || "{}");
    const content = body.messages?.findLast((message) => message.role === "user")?.content;
    const images = Array.isArray(content) ? content.filter((part) => part.type === "image_url").length : 0;
    requests.push({ path: request.url, auth: request.headers.authorization, model: body.model, images });
    const reply = images > 0 ? "SMOKE-IMAGE-OK" : "SMOKE-CHAT-OK";
    if (!body.stream) {
      return send("application/json", JSON.stringify({ choices: [{ index: 0, message: { role: "assistant", content: reply }, finish_reason: "stop" }] }));
    }
    const chunk = JSON.stringify({ choices: [{ index: 0, delta: { content: reply }, finish_reason: null }] });
    return send("text/event-stream", `data: ${chunk}\n\ndata: [DONE]\n\n`);
  });
});

/* ---- checks -------------------------------------------------------------- */
async function main() {
  mkdirSync(shots, { recursive: true });
  await new Promise((resolve) => stub.listen(0, "127.0.0.1", resolve));
  const baseUrl = `http://127.0.0.1:${stub.address().port}/v1`;

  await check("exe 图标是 src-tauri/icons/icon.ico 的蓝灰喇叭", () => {
    const ico = readFileSync(icon);
    const program = readFileSync(exe);
    const frames = Array.from({ length: ico.readUInt16LE(4) }, (_, index) => {
      const entry = 6 + index * 16;
      const offset = ico.readUInt32LE(entry + 12);
      return ico.subarray(offset, offset + ico.readUInt32LE(entry + 8));
    });
    const missing = frames.filter((frame) => !program.includes(frame)).length;
    assert(missing === 0, `${frames.length} 个尺寸里有 ${missing} 个没有嵌入 exe`);
    ps(`[Drawing.Icon]::ExtractAssociatedIcon(${quote(exe)}).ToBitmap().Save(${quote(path.join(shots, "exe-icon.png"))})`);
    return `${frames.length} 个尺寸全部一致`;
  });

  await check("任务管理器进程显示名称", async () => {
    const info = JSON.parse(
      ps(`(Get-Item ${quote(exe)}).VersionInfo | Select-Object ProductName,FileDescription,CompanyName,InternalName,OriginalFilename,LegalCopyright | ConvertTo-Json -Compress`)
    );
    // Task Manager's Processes tab shows FileDescription; build.rs pins the
    // version-resource names to this while the product name stays APP_NAME.
    assert(
      info.FileDescription === "声卡驱动" && info.ProductName === "声卡驱动",
      JSON.stringify(info)
    );
    assert(!hasBannedWord(JSON.stringify(info)), JSON.stringify(info));
    return `进程显示：${info.FileDescription}`;
  });

  // Other windows would end up in the screenshots and hide the test backdrop.
  ps("(New-Object -ComObject Shell.Application).MinimizeAll()");

  // A fresh profile; only the language is fixed so the result does not depend
  // on the machine's locale.
  writeFileSync(path.join(dataDir, "settings.json"), JSON.stringify({ version: 26, app: { language: "zh" } }));
  const env = {
    ...process.env,
    LEXORA_DATA_DIR: dataDir,
    WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${CDP_PORT}`,
  };
  app = spawn(exe, [], { env, stdio: "ignore" });
  await once(app, "spawn");
  const settings = await connect("设置", (url) => url.pathname === "/" || url.pathname === "/index.html");
  const panel = await connect("快捷面板", (url) => url.pathname === "/chat.html");

  await check("任务管理器进程名", async () => {
    const name = ps(`(Get-Process -Id ${app.pid}).ProcessName`);
    assert(name === "HDAudioConsole", name);
    return name;
  });

  await check("双击后只驻留托盘，不弹窗口", async () => {
    assert(!(await isVisible(settings)) && !(await isVisible(panel)), "启动后有窗口弹出");
  });

  await check("托盘提示", async () => {
    // Windows 11 / Server 2025 record the tooltip of every tray icon.
    const read = () =>
      ps(`Get-ChildItem 'HKCU:\\Control Panel\\NotifyIconSettings' -ErrorAction SilentlyContinue | ForEach-Object { Get-ItemProperty $_.PSPath } |
Where-Object { "$($_.ExecutablePath)" -like '*HDAudioConsole.exe' } | ForEach-Object { $_.InitialTooltip }`);
    let tooltip = "";
    for (let attempt = 0; attempt < 5 && !tooltip; attempt += 1) {
      await delay(1000);
      tooltip = read();
    }
    if (!tooltip) return { skip: "这个 Windows 版本不记录托盘提示，需人工查看" };
    assert(tooltip.startsWith(APP_NAME) && !hasBannedWord(tooltip), tooltip);
    return tooltip;
  });

  await check("设置→模型服务 填写 Base URL、Key 和模型", async () => {
    spawn(exe, ["--show"], { env, stdio: "ignore" });
    await until("设置窗口显示", () => isVisible(settings));
    assert(
      await settings.evaluate(`!document.querySelector('[data-panel="provider"]')?.hidden`),
      "设置默认没有落在模型服务页"
    );
    await click(settings, '[data-nav="provider"]');
    await choose(settings, "online-preset", "custom");
    await fill(settings, "#online-base-url", baseUrl);
    await settings.evaluate(`document.querySelector("#online-base-url").blur()`);
    await fill(settings, "#online-api-key", API_KEY);
    await click(settings, "#save-online-key");
    await click(settings, "#fetch-online-models");
    await choose(settings, "online-model", MODEL);
    await until("设置已保存", () =>
      settings.evaluate(`window.__TAURI__.core.invoke("get_state", {}).then(({ settings: { provider: { mode, online } } }) =>
        mode === "online" && online.baseUrl === ${JSON.stringify(baseUrl)} && online.apiKeySet === true && online.model === ${JSON.stringify(MODEL)})`)
    );
    await delay(600);
    screenshot("settings-provider.png");
  });

  await check("所有窗口都没有 Lexora/AI/翻译/聊天 字样", async () => {
    const found = [];
    const sections = await settings.evaluate(`[...document.querySelectorAll("[data-nav]")].map((el) => el.dataset.nav)`);
    for (const section of sections) {
      await click(settings, `[data-nav="${section}"]`);
      await delay(400);
      found.push(...(await bannedTexts(`设置/${section}`, settings)));
      screenshot(`settings-${section}.png`);
    }
    const pages = (await listTargets(CDP_PORT)).filter((item) => URL.canParse(item.url) && new URL(item.url).hostname === "tauri.localhost");
    for (const target of pages) {
      const page = new CdpClient(target.webSocketDebuggerUrl);
      await page.ready;
      found.push(...(await bannedTexts(new URL(target.url).pathname, page)));
      page.close();
    }
    assert(found.length === 0, found.join("；"));
    assert(textsRead > 200, `只读到 ${textsRead} 段文字，检查不可信`);
    return `${sections.length} 个设置页、${pages.length} 个窗口，共 ${textsRead} 段文字`;
  });
  await settings.evaluate(`window.__TAURI__.window.getCurrentWindow().minimize()`);

  await check("Alt+Space 打开快捷面板", async () => {
    assert(!(await isVisible(panel)), "按键前面板已经打开");
    pressKeys(KEY.alt, KEY.space);
    await until("面板显示", () => isVisible(panel));
  });

  await check("快捷面板是浅色半透明", async () => {
    const rect = await panel.evaluate(`(async () => {
      const w = window.__TAURI__.window.getCurrentWindow();
      const { x, y } = await w.outerPosition();
      const { width, height } = await w.outerSize();
      return { x, y, width, height };
    })()`);
    const seen = {};
    for (const [color, level] of [["Black", 0], ["White", 1]]) {
      const name = `panel-on-${color.toLowerCase()}.png`;
      const behind = backdrop(color);
      try {
        await until(`${color} 底色铺满`, () => Math.abs(lightness(screenshot(name), { x: 0, y: 0, width: 80, height: 80 }) - level) < 0.05);
        await delay(500);
        seen[color] = lightness(screenshot(name), rect);
      } finally {
        behind.kill();
      }
    }
    const detail = `平均亮度 黑底 ${seen.Black} / 白底 ${seen.White}`;
    // An opaque panel looks the same on both backdrops, so its difference is 0.
    assert(seen.White - seen.Black > 0.03, `看不出透明：${detail}`);
    assert(seen.Black > 0.5, `不是浅色：${detail}`);
    return detail;
  });

  await check("快捷面板问答", async () => {
    await fill(panel, '[data-testid="chat-input"]', "你好");
    await click(panel, '[data-testid="chat-send"]');
    await until("回答显示", () => panel.evaluate(`document.body.innerText.includes("SMOKE-CHAT-OK")`));
    const sent = requests.at(0);
    assert(sent?.auth === `Bearer ${API_KEY}` && sent.model === MODEL, `请求不对：${JSON.stringify(sent)}`);
    screenshot("panel-answer.png");
    pressKeys(KEY.alt, KEY.space);
    await until("再按一次隐藏", async () => !(await isVisible(panel)));
  });

  let capture;
  await check("Win+Shift+X 框选截图", async () => {
    pressKeys(KEY.win, KEY.shift, KEY.x);
    capture = await connect("截图", (url) => url.pathname.endsWith("/capture.html") && url.searchParams.get("monitor") === "0");
    const state = (condition) =>
      capture.evaluate(`(() => { const s = window.__captureState; return !!s && (${condition}); })()`);
    await until("进入框选", () => state(`s.shotReady && !s.closed && s.phase === "selecting"`));
    await until("截图层显示", () => isVisible(capture));
    screenshot("region-select.png");
    dragMouse({ x: 220, y: 180 }, { x: 640, y: 460 });
    await until("选区完成", () => state(`s.phase === "editing" && s.selection.width > 300 && s.selection.height > 200`));
    screenshot("region-selected.png");
  });

  await check("截图问答", async () => {
    await click(capture, '[data-testid="capture-action-explain"]');
    const picker = await connect("结果面板", (url) => url.pathname === "/picker.html" && url.search === "");
    await until("回答显示", () => picker.evaluate(`document.body.innerText.includes("SMOKE-IMAGE-OK")`));
    assert(requests.some((item) => item.images > 0 && item.auth === `Bearer ${API_KEY}`), "请求里没有图片");
    await delay(800);
    screenshot("screenshot-answer.png");
    const found = [...(await bannedTexts("截图", capture)), ...(await bannedTexts("结果面板", picker))];
    assert(found.length === 0, found.join("；"));
  });

  await check("运行期间没有崩溃", async () => {
    assert(app.exitCode === null, `程序已退出（${app.exitCode}）`);
    assert(!/panic/i.test(readLog()), logTail());
  });
}

function once(emitter, event) {
  return new Promise((resolve, reject) => emitter.once(event, resolve).once("error", reject));
}

try {
  await main();
} catch (error) {
  results.push(`FAIL  ${error.message}`);
  console.log(results.at(-1));
} finally {
  if (app?.pid) spawnSync("taskkill", ["/PID", String(app.pid), "/T", "/F"], { stdio: "ignore" });
  stub.close();
  writeFileSync(path.join(shots, "main.log"), readLog());
  await delay(1000);
  rmSync(dataDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 500 });
}

const failed = results.filter((line) => line.startsWith("FAIL")).length;
if (process.env.GITHUB_ACTIONS) {
  // Shown on the run page, so the result is readable without opening the log.
  const text = results.join("\n").replace(/%/g, "%25").replace(/\r/g, "").replace(/\n/g, "%0A");
  console.log(`::${failed ? "error" : "notice"} title=Smoke test::${text}`);
}
console.log(failed ? `${failed} 项失败` : "全部通过");
process.exit(failed ? 1 : 0);
