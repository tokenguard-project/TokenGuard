import { contextBridge, ipcRenderer } from "electron";

contextBridge.exposeInMainWorld("tokenToolFloating", {
  getDetail: () => ipcRenderer.invoke("desktop:floating:get-detail"),
  performAction: (action: unknown) => ipcRenderer.invoke("desktop:floating:perform-action", action),
  setExpanded: (expanded: boolean) => ipcRenderer.invoke("desktop:floating:set-expanded", expanded),
  setPanelMode: (mode: string) => ipcRenderer.invoke("desktop:floating:set-panel-mode", mode),
  setOpacity: (opacity: number) => ipcRenderer.invoke("desktop:floating:set-opacity", opacity),
  minimizeToTray: () => ipcRenderer.invoke("desktop:floating:minimize-to-tray"),
  moveBy: (deltaX: number, deltaY: number) => ipcRenderer.invoke("desktop:floating:move-by", deltaX, deltaY),
  readyToShow: () => ipcRenderer.invoke("desktop:floating:ready-to-show"),
});
