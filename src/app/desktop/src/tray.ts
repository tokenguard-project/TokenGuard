import { Tray, Menu, app, nativeImage } from "electron";
import * as path from "path";
import * as fs from "fs";

let tray: Tray | null = null;

export function getTrayIconCandidatePaths(
  isPackaged: boolean,
  resourcesPath: string,
  sourceAssetsPath = path.resolve(__dirname, "..", "assets"),
): string[] {
  const sourceCandidates = [
    path.join(sourceAssetsPath, "tray-icon.png"),
    path.join(sourceAssetsPath, "icon.png"),
    path.join(sourceAssetsPath, "icon.ico"),
  ];
  const packagedCandidate = path.join(resourcesPath, "tray-icon.png");

  return isPackaged
    ? [packagedCandidate, ...sourceCandidates]
    : [...sourceCandidates, packagedCandidate];
}

export function loadTrayIcon(
  candidatePaths: readonly string[],
  imageFactory: (iconPath: string) => Electron.NativeImage,
  fallbackFactory: () => Electron.NativeImage,
): Electron.NativeImage {
  for (const iconPath of candidatePaths) {
    if (!fs.existsSync(iconPath)) continue;
    const image = imageFactory(iconPath);
    if (!image.isEmpty()) {
      return image.resize({ width: 16, height: 16 });
    }
  }

  return fallbackFactory();
}

function createFallbackTrayIcon(): Electron.NativeImage {
  // Generate a minimal purple orb-like tray icon when packaged resources are unavailable.
  const size = 16;
  const buf = Buffer.alloc(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = x - 7.5;
      const dy = y - 7.5;
      const distance = Math.sqrt(dx * dx + dy * dy);
      const offset = (y * size + x) * 4;
      if (distance > 7.2) {
        buf[offset + 3] = 0;
        continue;
      }
      const t = Math.max(0, 1 - distance / 7.2);
      buf[offset] = Math.round(58 + 138 * t);
      buf[offset + 1] = Math.round(28 + 64 * t);
      buf[offset + 2] = Math.round(135 + 111 * t);
      buf[offset + 3] = 255;
    }
  }
  return nativeImage.createFromBuffer(buf, { width: size, height: size });
}

function createTrayIcon(): Electron.NativeImage {
  const candidatePaths = getTrayIconCandidatePaths(
    app.isPackaged,
    process.resourcesPath,
  );

  return loadTrayIcon(
    candidatePaths,
    (iconPath) => nativeImage.createFromPath(iconPath),
    createFallbackTrayIcon,
  );
}

interface TrayWindowActions {
  showFloatingWindow: () => void;
  hideFloatingWindow: () => void;
}

export function createTray(actions: TrayWindowActions): Tray {
  const icon = createTrayIcon();

  tray = new Tray(icon);
  tray.setToolTip("省资源球");

  const contextMenu = Menu.buildFromTemplate([
    {
      label: "打开省资源球",
      click: () => {
        actions.showFloatingWindow();
      },
    },
    {
      label: "隐藏窗口",
      click: () => {
        actions.hideFloatingWindow();
      },
    },
    { type: "separator" },
    {
      label: "退出",
      click: () => {
        app.emit("tokreduce:quit-from-tray" as any);
      },
    },
  ]);

  tray.setContextMenu(contextMenu);

  tray.on("double-click", () => {
    actions.showFloatingWindow();
  });

  return tray;
}

export function getTray(): Tray | null {
  return tray;
}

export function destroyTray(): void {
  if (tray) {
    tray.destroy();
    tray = null;
  }
}
