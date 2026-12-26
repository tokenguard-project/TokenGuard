# TokReduce legacy analysis web UI

This Next.js application is retained as a standalone, browser-only development
tool for historical-session analysis. It is not started, embedded, or packaged
by the Electron desktop application. The supported desktop client is the live
v2 floating orb and panel.

## Local development

Start the backend separately on port 8000, then run:

```powershell
cd src/app/frontend
$env:NEXT_PUBLIC_API_BASE_URL = "http://127.0.0.1:8000"
npm run dev
```

Open <http://localhost:3000> in a browser. Saving web settings only calls the
backend API; this application has no Electron preload or desktop IPC contract.

## Checks

```powershell
npm test -- --runInBand
npm run build
```
