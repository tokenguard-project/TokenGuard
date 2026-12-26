const { app, BrowserWindow } = require('electron');
const fs = require('fs');
const path = require('path');

app.whenReady().then(async () => {
  const desktopRoot = path.resolve(__dirname, '..');
  const assetsDir = path.join(desktopRoot, 'assets');
  const renderHtml = path.join(assetsDir, 'icon-render.html');

  const win = new BrowserWindow({
    width: 256,
    height: 256,
    show: false,
    frame: false,
    transparent: true,
    webPreferences: { offscreen: true },
  });

  try {
    await win.loadFile(renderHtml);
    await new Promise((resolve) => setTimeout(resolve, 150));
    const image = await win.webContents.capturePage();
    fs.writeFileSync(path.join(assetsDir, 'icon.png'), image.resize({ width: 256, height: 256 }).toPNG());
    fs.writeFileSync(path.join(assetsDir, 'tray-icon.png'), image.resize({ width: 32, height: 32 }).toPNG());
  } finally {
    app.quit();
  }
});
