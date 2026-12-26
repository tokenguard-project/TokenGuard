import { BrowserWindow, screen, app } from "electron";
import * as path from "path";
import * as fs from "fs";

let floatWindow: BrowserWindow | null = null;
let panelMode: "orb" | "left-panel" | "right-menu" = "orb";

// 尺寸来源：V6 悬浮球设计稿的尺寸推导（size-derivation §4）。
// 悬浮球布局盒 = 球 72 + 胶囊 165 − 重叠 11 = 226×72。
// 余量不再是拍脑袋的 8px：V6 的球与胶囊都有柔光，在 floating-orb-v6-board.html 上用
// 白底/黑底反推 alpha 量得墨迹外扩 左15.3 / 右13.8 / 上15.4 / 下19.6（α≥1），取整为
// 左右上 16、下 20。透明窗口一旦裁到 α>0 的像素就会露出硬边，所以按 α≥1 而非目视取值。
const COLLAPSED_WIDTH = 258; // 16 + 226 + 16
const COLLAPSED_HEIGHT = 108; // 16 + 72 + 20
// 复合窗口 = orb-stage.left 436 + 悬浮球 226 + 右墨迹 16 = 678；
// 其中 436 = 面板 400 + 可见间隙 20 + 左墨迹 16。高度 = 面板 648 + 阴影余量 24 = 672 不变
// （悬浮球占 y 16~108，远在 648 内）。
const LEFT_PANEL_WIDTH = 678;
const LEFT_PANEL_HEIGHT = 672;
const RIGHT_MENU_WIDTH = 176;
const RIGHT_MENU_HEIGHT = 184;
// 墨迹余量已经进到窗口内部，这里只需补足到目标视觉间距：2 + 16 = 18px（与改造前一致）。
const EDGE_MARGIN = 2;
const STATE_FILE = "floating-window-state.json";
const FLOATING_ALWAYS_ON_TOP_LEVEL = "screen-saver";

export function floatHtmlPath(): string {
  return path.join(__dirname, "..", "src", "float", "index.html");
}

function statePath(): string {
  return path.join(app.getPath("userData"), STATE_FILE);
}

function defaultCollapsedBounds(): Electron.Rectangle {
  const { workArea } = screen.getPrimaryDisplay();
  return {
    x: workArea.x + workArea.width - COLLAPSED_WIDTH - EDGE_MARGIN,
    y: workArea.y + workArea.height - COLLAPSED_HEIGHT - EDGE_MARGIN,
    width: COLLAPSED_WIDTH,
    height: COLLAPSED_HEIGHT,
  };
}

function getSavedCollapsedBounds(): Electron.Rectangle {
  const fallback = defaultCollapsedBounds();
  try {
    const raw = JSON.parse(fs.readFileSync(statePath(), "utf8")) as { x?: number; y?: number };
    if (typeof raw.x !== "number" || typeof raw.y !== "number") return fallback;
    const point = screen.getDisplayNearestPoint({ x: raw.x, y: raw.y });
    const { workArea } = point;
    return {
      x: Math.min(Math.max(raw.x, workArea.x), workArea.x + workArea.width - COLLAPSED_WIDTH),
      y: Math.min(Math.max(raw.y, workArea.y), workArea.y + workArea.height - COLLAPSED_HEIGHT),
      width: COLLAPSED_WIDTH,
      height: COLLAPSED_HEIGHT,
    };
  } catch {
    return fallback;
  }
}

function saveCollapsedPosition(bounds: Electron.Rectangle): void {
  try {
    fs.writeFileSync(
      statePath(),
      JSON.stringify({ x: bounds.x, y: bounds.y, updatedAt: new Date().toISOString() }, null, 2),
    );
  } catch {
    // Position memory is a convenience feature; ignore persistence failures.
  }
}

function restoreFloatingWindowStacking(): void {
  if (!floatWindow) return;
  floatWindow.setAlwaysOnTop(true, FLOATING_ALWAYS_ON_TOP_LEVEL);
  floatWindow.setVisibleOnAllWorkspaces(true);
  if (floatWindow.isVisible()) {
    floatWindow.moveTop();
  }
}

export function createFloatingWindow(preloadPath: string): BrowserWindow {
  const initialBounds = getSavedCollapsedBounds();

  floatWindow = new BrowserWindow({
    ...initialBounds,
    frame: false,
    transparent: true,
    resizable: false,
    maximizable: false,
    minimizable: false,
    skipTaskbar: true,
    alwaysOnTop: true,
    hasShadow: false,
    show: false,
    backgroundColor: "#00000000",
    webPreferences: {
      preload: preloadPath,
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  restoreFloatingWindowStacking();
  floatWindow.loadFile(floatHtmlPath());

  return floatWindow;
}

export function showFloatingWindow(): void {
  if (!floatWindow) return;
  floatWindow.showInactive();
  restoreFloatingWindowStacking();
  // Force a compositor repaint so the transparent window's first frame
  // is not a stale dark/gray snapshot from before GPU layers stabilized.
  floatWindow.webContents.invalidate();
}

export function isFloatingWindowReady(): boolean {
  return floatWindow !== null && floatWindow.webContents !== undefined;
}

// 锚定语义：把 bounds 的右下角钉在原地，仅向左上方向长出新的 width/height——
// 展开/收起前后窗口的右下角坐标恒定不变（new_x + width === bounds.x + bounds.width）。
// 这保证了"窗口"本身不跳位；悬浮球在窗口内的具体像素位置由 .orb-stage 的
// top/left（见 styles.css）决定，与窗口左上角一起变化，这是紧凑改造前就存在的行为，
// 不是本轮引入的回归。若实机验收发现悬浮球视觉跳动明显，可改为按悬浮球中心锚定：
// 把这里的 width/height 差量换算成 orb-stage 中心点偏移后再套用，而不是右下角对齐。
function clampPanelBounds(bounds: Electron.Rectangle, width: number, height: number): Electron.Rectangle {
  const display = screen.getDisplayNearestPoint({ x: bounds.x + bounds.width / 2, y: bounds.y + bounds.height / 2 });
  const { workArea } = display;
  return {
    x: Math.min(Math.max(bounds.x + bounds.width - width, workArea.x), workArea.x + workArea.width - width),
    y: Math.min(Math.max(bounds.y + bounds.height - height, workArea.y), workArea.y + workArea.height - height),
    width,
    height,
  };
}

export function setFloatingPanelMode(mode: "orb" | "left-panel" | "right-menu"): void {
  if (!floatWindow || panelMode === mode) return;
  const bounds = floatWindow.getBounds();

  if (mode === "orb") {
    const collapsedBounds = {
      x: bounds.x + (bounds.width - COLLAPSED_WIDTH),
      y: bounds.y + (bounds.height - COLLAPSED_HEIGHT),
      width: COLLAPSED_WIDTH,
      height: COLLAPSED_HEIGHT,
    };
    panelMode = mode;
    floatWindow.setBounds(collapsedBounds);
    saveCollapsedPosition(collapsedBounds);
    restoreFloatingWindowStacking();
    return;
  }

  const target = mode === "left-panel"
    ? clampPanelBounds(bounds, LEFT_PANEL_WIDTH, LEFT_PANEL_HEIGHT)
    : clampPanelBounds(bounds, RIGHT_MENU_WIDTH, RIGHT_MENU_HEIGHT);
  panelMode = mode;
  floatWindow.setBounds(target);
  restoreFloatingWindowStacking();
}

export function expandFloatingWindow(): void {
  setFloatingPanelMode("left-panel");
}

export function collapseFloatingWindow(): void {
  setFloatingPanelMode("orb");
}

export function moveFloatingWindowBy(deltaX: number, deltaY: number): void {
  if (!floatWindow) return;
  const bounds = floatWindow.getBounds();
  const display = screen.getDisplayNearestPoint({ x: bounds.x + bounds.width / 2, y: bounds.y + bounds.height / 2 });
  const { workArea } = display;
  const dragWidth = bounds.width;
  const dragHeight = bounds.height;
  const nextBounds = {
    x: Math.min(Math.max(Math.round(bounds.x + deltaX), workArea.x), workArea.x + workArea.width - dragWidth),
    y: Math.min(Math.max(Math.round(bounds.y + deltaY), workArea.y), workArea.y + workArea.height - dragHeight),
    width: dragWidth,
    height: dragHeight,
  };
  floatWindow.setBounds(nextBounds);
  restoreFloatingWindowStacking();
  if (panelMode === "orb") saveCollapsedPosition(nextBounds);
}

export function setFloatingWindowOpacity(opacity: number): void {
  if (!floatWindow) return;
  floatWindow.setOpacity(Math.min(Math.max(opacity, 0.35), 1));
}

export function hideFloatingWindow(): void {
  if (!floatWindow) return;
  floatWindow.hide();
}

export function getFloatingWindow(): BrowserWindow | null {
  return floatWindow;
}

export function destroyFloatingWindow(): void {
  if (floatWindow) {
    floatWindow.destroy();
    floatWindow = null;
    panelMode = "orb";
  }
}
