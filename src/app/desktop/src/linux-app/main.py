#!/usr/bin/env python3
"""TokReduce Linux desktop application.

GTK3 + WebKit2 native desktop shell — floating orb, main window, system tray,
backend process management. Replaces Electron for Linux/RISC-V (Bianbu).

Dependencies (apt):
    python3-gi gir1.2-webkit2-4.1 gir1.2-gtk-3.0 python3-gi-cairo
    python3-pip python3-venv nodejs

Usage:
    python main.py
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError

import gi
gi.require_version("Gtk", "3.0")
gi.require_version("WebKit2", "4.1")
from gi.repository import Gtk, WebKit2, Gdk, GLib

# ── Paths ──────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR.parent.parent / "assets"
FLOAT_DIR = BASE_DIR.parent / "float"
FRONTEND_DIR = BASE_DIR.parent.parent.parent / "frontend"
BACKEND_DIR = BASE_DIR.parent.parent.parent / "backend"
SRC_DIR = BASE_DIR.parent.parent.parent.parent          # <repo>/src（engine 包所在，供 uvicorn --app-dir）

APP_DATA = Path(os.environ.get("TOKEN_TOOL_DATA_DIR", Path.home() / ".tokreduce"))
APP_DATA.mkdir(parents=True, exist_ok=True)

BACKEND_PORT = int(os.environ.get("TOKEN_TOOL_BACKEND_PORT", "8000"))
FRONTEND_PORT = int(os.environ.get("TOKEN_TOOL_FRONTEND_PORT", "3000"))
BACKEND_URL = os.environ.get("BACKEND_URL", f"http://127.0.0.1:{BACKEND_PORT}")
FRONTEND_URL = os.environ.get("FRONTEND_URL", f"http://127.0.0.1:{FRONTEND_PORT}")

# ── Orb geometry ──────────────────────────────────────────────────────────

COLLAPSED_W = 72
COLLAPSED_H = 72
EXPANDED_W = 300
EXPANDED_H = 460
EDGE_MARGIN = 24
MAIN_WIN_W = 1200
MAIN_WIN_H = 800

# ── Bridge JS (replaces Electron preload) ─────────────────────────────────

_BRIDGE_JS = r"""
(function () {
  var _reqId = 0;
  var _pending = {};
  function _send(msg) {
    window.webkit.messageHandlers.orb.postMessage(JSON.stringify(msg));
  }
  window.__orbHandleResponse = function (resp) {
    var id = resp.requestId;
    if (id !== undefined && _pending[id]) {
      var cb = _pending[id]; delete _pending[id]; cb(resp);
    }
  };
  window.tokenToolFloating = {
    getSummary: function () {
      return new Promise(function (resolve) {
        var id = ++_reqId; _pending[id] = resolve;
        _send({ action: "getSummary", requestId: id });
      });
    },
    openMain: function () { _send({ action: "openMain" }); return Promise.resolve(); },
    navigate: function (path) { _send({ action: "navigate", path: path }); return Promise.resolve(); },
    setExpanded: function (v) { _send({ action: "setExpanded", value: v }); return Promise.resolve(); },
    moveBy: function (dx, dy) { _send({ action: "moveBy", dx: dx, dy: dy }); return Promise.resolve(); },
    readyToShow: function () { _send({ action: "readyToShow" }); return Promise.resolve(); },
  };
})();
"""

# ── Process management ────────────────────────────────────────────────────

_backend_proc = None
_frontend_proc = None


def _start_backend():
    global _backend_proc
    cmd = [
        sys.executable, "-m", "uvicorn", "engine.main:app",
        "--app-dir", str(SRC_DIR),
        "--host", "127.0.0.1", "--port", str(BACKEND_PORT),
    ]
    _backend_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _backend_proc


def _start_frontend():
    global _frontend_proc
    env = os.environ.copy()
    env.setdefault("NODE_ENV", "production")
    cmd = ["npx", "next", "start", "-p", str(FRONTEND_PORT)]
    _frontend_proc = subprocess.Popen(
        cmd, cwd=str(FRONTEND_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
    )
    return _frontend_proc


def _stop_processes():
    for p in (_backend_proc, _frontend_proc):
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


def _wait_for_port(port: int, timeout: float = 30) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            req = Request(f"http://127.0.0.1:{port}/health")
            with urlopen(req, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


# ── Fetch summary (for orb) ──────────────────────────────────────────────

def _fetch_summary():
    try:
        req = Request(f"{BACKEND_URL}/api/sessions?limit=20&offset=0")
        req.add_header("Accept", "application/json")
        with urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
        items = data.get("items", [])
        if items:
            first = items[0]
            return {
                "mode": "running" if first.get("status") == "running" else "latest",
                "session_id": first.get("id"),
                "title": first.get("display_title") or first.get("source_label") or (first.get("id") or "")[:8] or "",
                "estimated_cost": first.get("estimated_cost"),
                "finding_count": first.get("finding_count"),
                "status": first.get("status"),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "error_message": None,
            }
        return {"mode": "empty", "session_id": None, "title": "", "estimated_cost": None,
                "finding_count": None, "status": None, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "error_message": None}
    except Exception as exc:
        return {"mode": "error", "session_id": None, "title": "", "estimated_cost": None,
                "finding_count": None, "status": None, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "error_message": str(exc)}


# ── WebView helpers ───────────────────────────────────────────────────────

def _make_transparent_webview():
    wv = WebKit2.WebView()
    wv.set_background_color(Gdk.RGBA(0, 0, 0, 0))
    s = wv.get_settings()
    s.set_enable_javascript(True)
    s.set_enable_write_console_messages_to_stdout(False)
    return wv


def _load_html(wv: WebKit2.WebView, html_path: Path, base_dir: Path, inject_js: str = ""):
    html = html_path.read_text(encoding="utf-8")
    assets_uri = ASSETS_DIR.as_uri()
    html = html.replace("../../assets/", f"{assets_uri}/")
    html = html.replace(
        '<script src="renderer.js"></script>',
        f"<script>{inject_js}</script><script src=\"renderer.js\"></script>",
    )
    wv.load_html(html, (base_dir / "index.html").as_uri())


# ── Floating Orb Window ──────────────────────────────────────────────────

class FloatingOrb:
    def __init__(self):
        self.expanded = False
        self.win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
        self.win.set_decorated(False)
        self.win.set_resizable(False)
        self.win.set_skip_taskbar_hint(True)
        self.win.set_keep_above(True)
        self.win.set_focus_on_map(False)
        self.win.set_accept_focus(True)
        self.win.set_app_paintable(True)
        self.win.set_title("TokReduce Orb")
        screen = self.win.get_screen()
        visual = screen.get_rgba_visual()
        if visual:
            self.win.set_visual(visual)
        self.win.connect("draw", self._on_draw)
        self.win.connect("destroy", self._on_destroy)

        self.wv = _make_transparent_webview()
        mgr = self.wv.get_user_content_manager()
        mgr.register_script_message_handler("orb")
        mgr.connect("script-message-received::orb", self._on_message)
        self.win.add(self.wv)

        self.win.set_default_size(COLLAPSED_W, COLLAPSED_H)
        self._pos_bottom_right()
        _load_html(self.wv, FLOAT_DIR / "index.html", FLOAT_DIR, _BRIDGE_JS)
        self.win.show_all()
        self.win.hide()

    def _on_draw(self, _w, cr):
        cr.set_source_rgba(0, 0, 0, 0)
        cr.set_operator(Gdk.CairoOperator.CLEAR)
        cr.paint()
        cr.set_operator(Gdk.CairoOperator.OVER)
        return False

    def _on_destroy(self, _w):
        Gtk.main_quit()

    def _pos_bottom_right(self):
        display = Gdk.Display.get_default()
        if display:
            mon = display.get_primary_monitor()
            if mon:
                g = mon.get_geometry()
                self.win.move(g.x + g.width - COLLAPSED_W - EDGE_MARGIN,
                              g.y + g.height - COLLAPSED_H - EDGE_MARGIN)

    def _clamp(self, x, y, w, h):
        display = Gdk.Display.get_default()
        if display:
            mon = display.get_primary_monitor()
            if mon:
                g = mon.get_geometry()
                return (min(max(x, g.x), g.x + g.width - w),
                        min(max(y, g.y), g.y + g.height - h))
        return x, y

    def _on_message(self, _mgr, js_result):
        try:
            msg = json.loads(js_result.get_js_value().to_string())
        except Exception:
            return
        a = msg.get("action", "")
        if a == "getSummary":
            GLib.idle_add(self._handle_get_summary, msg.get("requestId", 0))
        elif a == "openMain":
            GLib.idle_add(_show_main_window)
        elif a == "navigate":
            GLib.idle_add(_show_main_window, msg.get("path", "/"))
        elif a == "setExpanded":
            GLib.idle_add(self._set_expanded, msg.get("value", False))
        elif a == "moveBy":
            GLib.idle_add(self._move_by, msg.get("dx", 0), msg.get("dy", 0))
        elif a == "readyToShow":
            GLib.idle_add(self._ready_to_show)

    def _handle_get_summary(self, request_id: int):
        summary = _fetch_summary()
        payload = json.dumps({**summary, "requestId": request_id})
        escaped = payload.replace("\\", "\\\\").replace("'", "\\'")
        self.wv.run_javascript(f"window.__orbHandleResponse(JSON.parse('{escaped}'));")

    def _set_expanded(self, expanded: bool):
        x, y = self.win.get_position()
        if expanded:
            self.win.set_size_request(EXPANDED_W, EXPANDED_H)
            self.win.resize(EXPANDED_W, EXPANDED_H)
            nx, ny = self._clamp(x - (EXPANDED_W - COLLAPSED_W),
                                 y - (EXPANDED_H - COLLAPSED_H), EXPANDED_W, EXPANDED_H)
        else:
            self.win.set_size_request(COLLAPSED_W, COLLAPSED_H)
            self.win.resize(COLLAPSED_W, COLLAPSED_H)
            nx, ny = self._clamp(x + (EXPANDED_W - COLLAPSED_W),
                                 y + (EXPANDED_H - COLLAPSED_H), COLLAPSED_W, COLLAPSED_H)
        self.win.move(nx, ny)
        self.expanded = expanded

    def _move_by(self, dx: int, dy: int):
        x, y = self.win.get_position()
        nx, ny = self._clamp(x + int(dx), y + int(dy), COLLAPSED_W, COLLAPSED_H)
        self.win.move(nx, ny)

    def _ready_to_show(self):
        self.win.show()
        self.win.present()


# ── Main Window ───────────────────────────────────────────────────────────

_main_window = None
_main_webview = None


def _show_main_window(path: str = "/"):
    global _main_window, _main_webview
    if _main_window is None:
        _main_window = Gtk.Window(title="TokReduce")
        _main_window.set_default_size(MAIN_WIN_W, MAIN_WIN_H)
        _main_window.connect("delete-event", _on_main_delete)

        _main_webview = _make_transparent_webview()
        _main_webview.set_background_color(Gdk.RGBA(1, 1, 1, 1))
        _main_window.add(_main_webview)
        _main_window.show_all()

    url = f"http://127.0.0.1:{FRONTEND_PORT}{path}"
    _main_webview.load_uri(url)
    _main_window.present()


def _on_main_delete(widget, _event):
    widget.hide()
    return True


# ── Tray Icon ─────────────────────────────────────────────────────────────

def _create_tray():
    try:
        gi.require_version("AppIndicator3", "0.1")
        from gi.repository import AppIndicator3 as AppIndicator
        indicator = AppIndicator.Indicator.new(
            "tokreduce", str(ASSETS_DIR / "tray-icon.png"),
            AppIndicator.IndicatorCategory.APPLICATION_STATUS,
        )
        indicator.set_status(AppIndicator.IndicatorStatus.ACTIVE)
        return indicator
    except (ValueError, ImportError):
        return None


def _setup_tray_menu(indicator):
    menu = Gtk.Menu()
    item_show = Gtk.MenuItem(label="显示主窗口")
    item_show.connect("activate", lambda _: _show_main_window())
    menu.append(item_show)
    item_quit = Gtk.MenuItem(label="退出")
    item_quit.connect("activate", lambda _: Gtk.main_quit())
    menu.append(item_quit)
    menu.show_all()
    indicator.set_secondary_activate_target(item_quit)
    indicator.set_menu(menu)


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    print(f"[tokreduce] Data dir: {APP_DATA}")
    print(f"[tokreduce] Backend:  http://127.0.0.1:{BACKEND_PORT}")
    print(f"[tokreduce] Frontend: http://127.0.0.1:{FRONTEND_PORT}")

    # Start services
    print("[tokreduce] Starting backend...")
    _start_backend()
    if not _wait_for_port(BACKEND_PORT, timeout=30):
        print("[tokreduce] ERROR: Backend failed to start", file=sys.stderr)
        _stop_processes()
        sys.exit(1)
    print("[tokreduce] Backend ready.")

    print("[tokreduce] Starting frontend...")
    _start_frontend()
    if not _wait_for_port(FRONTEND_PORT, timeout=30):
        print("[tokreduce] ERROR: Frontend failed to start", file=sys.stderr)
        _stop_processes()
        sys.exit(1)
    print("[tokreduce] Frontend ready.")

    # Floating orb
    orb = FloatingOrb()

    # Tray
    indicator = _create_tray()
    if indicator:
        _setup_tray_menu(indicator)

    # Open main window on start
    _show_main_window()

    # Cleanup on exit
    signal.signal(signal.SIGTERM, lambda *_: Gtk.main_quit())
    signal.signal(signal.SIGINT, lambda *_: Gtk.main_quit())

    try:
        Gtk.main()
    finally:
        _stop_processes()
        print("[tokreduce] Shutdown complete.")


if __name__ == "__main__":
    main()
