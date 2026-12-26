import { contextBridge, ipcRenderer } from "electron";

contextBridge.exposeInMainWorld("tokenToolDesktop", {
  getConfig: () => ipcRenderer.invoke("desktop:get-config"),
  getMode: () => ipcRenderer.invoke("desktop:get-mode"),
  checkHealth: () => ipcRenderer.invoke("desktop:check-health"),
  getProcessStatus: () => ipcRenderer.invoke("desktop:get-process-status"),
  startBackend: () => ipcRenderer.invoke("desktop:start-backend"),
  stopBackend: () => ipcRenderer.invoke("desktop:stop-backend"),
  startFrontend: () => ipcRenderer.invoke("desktop:start-frontend"),
  stopFrontend: () => ipcRenderer.invoke("desktop:stop-frontend"),
  openWebUi: () => ipcRenderer.invoke("desktop:open-web-ui"),
  openBackendDocs: () => ipcRenderer.invoke("desktop:open-backend-docs"),
  openExternal: (url: string) => ipcRenderer.invoke("desktop:open-external", url),
  reloadProduction: () => ipcRenderer.invoke("desktop:reload-production"),
  loadDiagnostics: () => ipcRenderer.invoke("desktop:load-diagnostics"),
  applyOtelConfig: (level: string) => ipcRenderer.invoke("desktop:apply-otel-config", level),
  quit: () => ipcRenderer.invoke("desktop:quit"),
});
