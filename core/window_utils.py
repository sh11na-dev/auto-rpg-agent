"""Reversible Win32 Borderless Windowed Fullscreen controller for legacy RPG windows.

Allows games that only offer exclusive fullscreen or classic title-bar windowed mode
(such as Rance 10 / AliceSoft System 4.3) to run in true borderless fullscreen so
translucent HWND_TOPMOST overlay HUDs sit cleanly on top with zero flicker.

Safe no-op on non-Windows platforms. Always stores the original style, menu bar
(`HMENU`), and bounding rectangle so the window can be restored cleanly at any time.
"""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

DEFAULT_TITLE_HINTS: Tuple[str, ...] = ("兰斯１０", "兰斯10", "Rance10")
_IGNORED_PROCESSES: Tuple[str, ...] = (
    "antigravity.exe",
    "code.exe",
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "explorer.exe",
    "python.exe",
    "pythonw.exe",
    "windowsterminal.exe",
    "powershell.exe",
    "cmd.exe",
)


def _get_win32_user32():
    """Return a WinDLL('user32') instance with 64-bit-safe HWND argtypes configured."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.IsZoomed.argtypes = [wintypes.HWND]
    user32.IsZoomed.restype = wintypes.BOOL
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongW.restype = ctypes.c_long
    user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
    user32.SetWindowLongW.restype = ctypes.c_long
    user32.GetMenu.argtypes = [wintypes.HWND]
    user32.GetMenu.restype = wintypes.HMENU
    user32.SetMenu.argtypes = [wintypes.HWND, wintypes.HMENU]
    user32.SetMenu.restype = wintypes.BOOL
    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = wintypes.HMONITOR
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    user32.SetWindowPos.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetWindow.restype = wintypes.HWND
    return user32


def _get_process_basename(user32: Any, hwnd: int) -> str:
    import ctypes
    from ctypes import wintypes

    try:
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        if not pid.value:
            return ""
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not hproc:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(512)
            size = wintypes.DWORD(512)
            if kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
                full = buf.value.replace("/", "\\")
                return full.rsplit("\\", 1)[-1].lower()
        finally:
            kernel32.CloseHandle(hproc)
    except Exception:
        return ""
    return ""


def raise_window_topmost(hwnd: int) -> bool:
    """Safely re-assert HWND_TOPMOST (64-bit safe) without activating/stealing focus."""
    if not hwnd or platform.system() != "Windows":
        return False
    try:
        from ctypes import wintypes

        user32 = _get_win32_user32()
        return bool(
            user32.SetWindowPos(
                wintypes.HWND(hwnd),
                wintypes.HWND(-1),  # HWND_TOPMOST (64-bit safe!)
                0,
                0,
                0,
                0,
                0x0002 | 0x0001 | 0x0010 | 0x0040,
            )
        )
    except Exception:
        return False


@dataclass
class _SavedWindowState:
    hwnd: int
    title: str
    style: int
    ex_style: int
    hmenu: int
    rect: Tuple[int, int, int, int]


class BorderlessWindowController:
    """Manages reversible borderless-fullscreen state for a target game window."""

    def __init__(self, title_hints: Sequence[str] = DEFAULT_TITLE_HINTS) -> None:
        self.title_hints: Tuple[str, ...] = tuple(h for h in title_hints if h) or DEFAULT_TITLE_HINTS
        self._saved: Optional[_SavedWindowState] = None
        self._enabled: bool = False

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @staticmethod
    def _is_windows() -> bool:
        return platform.system() == "Windows"

    def find_window(self, title_hints: Optional[Iterable[str]] = None) -> Tuple[Optional[int], str]:
        """Locate the first visible top-level window matching any title substring."""
        if not self._is_windows():
            return None, ""

        import ctypes
        from ctypes import wintypes

        hints = [h.lower() for h in (title_hints if title_hints is not None else self.title_hints) if h]
        if not hints:
            return None, ""

        user32 = _get_win32_user32()
        found: list[Tuple[int, int, str]] = []
        GW_OWNER = 4

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(wintypes.HWND(hwnd)):
                return True
            length = user32.GetWindowTextLengthW(wintypes.HWND(hwnd))
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(wintypes.HWND(hwnd), buf, length + 1)
            title = buf.value.strip()
            low = title.lower()
            if title and any(h in low for h in hints):
                # Ignore our own overlay, IDEs, browsers, terminals, and Explorer windows
                if "autorpg" in low:
                    return True
                proc_name = _get_process_basename(user32, hwnd)
                if proc_name in _IGNORED_PROCESSES:
                    return True
                # Never hijack modal exit/confirm/error dialogs (#32770) or owned child popups
                cls_buf = ctypes.create_unicode_buffer(128)
                if user32.GetClassNameW(wintypes.HWND(hwnd), cls_buf, 128) > 0:
                    if cls_buf.value == "#32770":
                        return True
                if user32.GetWindow(wintypes.HWND(hwnd), GW_OWNER):
                    return True
                area = 0
                if not user32.IsIconic(wintypes.HWND(hwnd)):
                    rect = wintypes.RECT()
                    if user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
                        w = max(0, rect.right - rect.left)
                        h = max(0, rect.bottom - rect.top)
                        # Ignore tiny helper/dialog popups that aren't the main game canvas
                        if w < 480 or h < 320:
                            return True
                        area = w * h
                found.append((area, int(hwnd), title))
            return True

        user32.EnumWindows(_enum_cb, 0)
        if not found:
            return None, ""
        # Prefer the largest matching top-level main game window
        found.sort(key=lambda item: item[0], reverse=True)
        _, best_hwnd, best_title = found[0]
        return best_hwnd, best_title

    @staticmethod
    def _enter_per_monitor_dpi_context() -> Optional[int]:
        """Temporarily switch ONLY the current thread to Per-Monitor-V2 DPI awareness.

        Unlike SetProcessDPIAware() (which silently fails once Tkinter creates a window),
        SetThreadDpiAwarenessContext(-4) works at any time so GetMonitorInfoW/SetWindowPos
        operate in exact physical pixels (e.g. 1920x1080 instead of 125%-virtualized 1536x864)
        without shrinking Tkinter's own UI.
        """
        try:
            import ctypes

            user32 = ctypes.windll.user32
            fn = getattr(user32, "SetThreadDpiAwarenessContext", None)
            if fn is None:
                return None
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_void_p
            DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
            prev = fn(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
            return int(prev) if prev else None
        except Exception:
            return None

    @staticmethod
    def _leave_dpi_context(prev_ctx: Optional[int]) -> None:
        if not prev_ctx:
            return
        try:
            import ctypes

            user32 = ctypes.windll.user32
            fn = getattr(user32, "SetThreadDpiAwarenessContext", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_void_p]
                fn.restype = ctypes.c_void_p
                fn(ctypes.c_void_p(prev_ctx))
        except Exception:
            pass

    def enable(self, title_hints: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """Switch the matched game window to true edge-to-edge borderless windowed fullscreen."""
        if not self._is_windows():
            return {"ok": False, "borderless": False, "error": "Borderless mode is only supported on Windows."}

        import ctypes
        from ctypes import wintypes

        prev_dpi = self._enter_per_monitor_dpi_context()
        try:
            return self._enable_win32(ctypes, wintypes, title_hints=title_hints)
        finally:
            self._leave_dpi_context(prev_dpi)

    def _enable_win32(self, ctypes: Any, wintypes: Any, title_hints: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        user32 = _get_win32_user32()
        hwnd: Optional[int] = None
        title = ""
        if self._saved is not None and user32.IsWindow(wintypes.HWND(self._saved.hwnd)):
            hwnd = self._saved.hwnd
            title = self._saved.title
        else:
            self._saved = None
            self._enabled = False
            hwnd, title = self.find_window(title_hints=title_hints)

        if not hwnd:
            return {
                "ok": False,
                "borderless": False,
                "error": f"No visible game window matched hints: {list(title_hints or self.title_hints)}",
            }

        h_win = wintypes.HWND(hwnd)
        GWL_STYLE = -16
        GWL_EXSTYLE = -20
        WS_POPUP = 0x80000000
        WS_CAPTION = 0x00C00000
        WS_THICKFRAME = 0x00040000
        WS_MINIMIZEBOX = 0x00020000
        WS_MAXIMIZEBOX = 0x00010000
        WS_SYSMENU = 0x00080000
        WS_BORDER = 0x00800000
        WS_EX_DLGMODALFRAME = 0x00000001
        WS_EX_WINDOWEDGE = 0x00000100
        WS_EX_CLIENTEDGE = 0x00000200
        WS_EX_STATICEDGE = 0x00020000
        SW_RESTORE = 9
        MONITOR_DEFAULTTONEAREST = 2
        HWND_NOTOPMOST = wintypes.HWND(-2)
        SWP_FRAMECHANGED = 0x0020
        SWP_SHOWWINDOW = 0x0040
        SWP_NOOWNERZORDER = 0x0200

        # Ensure window is not minimized/maximized before capturing rect/style
        if user32.IsIconic(h_win) or user32.IsZoomed(h_win):
            user32.ShowWindow(h_win, SW_RESTORE)

        class _MONITORINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
            ]

        hmon = user32.MonitorFromWindow(h_win, MONITOR_DEFAULTTONEAREST)
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            mon_left, mon_top = 0, 0
            mon_w = int(user32.GetSystemMetrics(0))
            mon_h = int(user32.GetSystemMetrics(1))
        else:
            mon_left = int(mi.rcMonitor.left)
            mon_top = int(mi.rcMonitor.top)
            mon_w = int(mi.rcMonitor.right - mi.rcMonitor.left)
            mon_h = int(mi.rcMonitor.bottom - mi.rcMonitor.top)

        # If the game launched in native Exclusive Fullscreen (no caption/menu and covering monitor),
        # send Alt+Enter first so the game engine cleanly exits D3D exclusive fullscreen into Windowed mode!
        exited_exclusive = False
        if self._saved is None:
            pre_rect = wintypes.RECT()
            user32.GetWindowRect(h_win, ctypes.byref(pre_rect))
            pre_style = int(user32.GetWindowLongW(h_win, GWL_STYLE))
            pre_menu = int(user32.GetMenu(h_win) or 0)
            pre_w = int(pre_rect.right - pre_rect.left)
            pre_h = int(pre_rect.bottom - pre_rect.top)
            if (pre_style & WS_CAPTION) == 0 and pre_menu == 0 and pre_w >= mon_w and pre_h >= mon_h:
                exited_exclusive = self._exit_exclusive_fullscreen(user32, hwnd, GWL_STYLE, WS_CAPTION)

        if self._saved is None:
            rect = wintypes.RECT()
            user32.GetWindowRect(h_win, ctypes.byref(rect))
            orig_style = int(user32.GetWindowLongW(h_win, GWL_STYLE))
            orig_ex = int(user32.GetWindowLongW(h_win, GWL_EXSTYLE))
            orig_menu = int(user32.GetMenu(h_win) or 0)
            self._saved = _SavedWindowState(
                hwnd=hwnd,
                title=title,
                style=orig_style,
                ex_style=orig_ex,
                hmenu=orig_menu,
                rect=(int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)),
            )

        strip_style = WS_CAPTION | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU | WS_BORDER
        strip_ex = WS_EX_DLGMODALFRAME | WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE | WS_EX_STATICEDGE
        new_style = (self._saved.style & ~strip_style) | WS_POPUP
        new_ex = self._saved.ex_style & ~strip_ex

        # Hide classic Win32 menu bar ("系统(S) / 帮助(H)") without destroying the handle
        if self._saved.hmenu:
            user32.SetMenu(h_win, wintypes.HMENU(0))
        user32.SetWindowLongW(h_win, GWL_STYLE, ctypes.c_long(new_style).value)
        user32.SetWindowLongW(h_win, GWL_EXSTYLE, ctypes.c_long(new_ex).value)
        flags = SWP_FRAMECHANGED | SWP_SHOWWINDOW | SWP_NOOWNERZORDER
        ok_pos = bool(user32.SetWindowPos(h_win, HWND_NOTOPMOST, mon_left, mon_top, mon_w, mon_h, flags))
        # Re-apply exact monitor rect once frame/menu recalculation completes
        ok_pos = bool(user32.SetWindowPos(h_win, HWND_NOTOPMOST, mon_left, mon_top, mon_w, mon_h, flags)) or ok_pos
        final_rect = wintypes.RECT()
        user32.GetWindowRect(h_win, ctypes.byref(final_rect))
        self._enabled = True
        return {
            "ok": ok_pos,
            "borderless": ok_pos,
            "exited_exclusive_fullscreen": exited_exclusive,
            "hwnd": hwnd,
            "title": title,
            "geometry": [
                int(final_rect.left),
                int(final_rect.top),
                int(final_rect.right - final_rect.left),
                int(final_rect.bottom - final_rect.top),
            ],
            "target_geometry": [mon_left, mon_top, mon_w, mon_h],
        }

    @staticmethod
    def _exit_exclusive_fullscreen(user32: Any, hwnd: int, gwl_style: int, ws_caption: int) -> bool:
        """Send Alt+Enter to exit native DirectX exclusive fullscreen into Windowed mode."""
        from ctypes import wintypes

        h_win = wintypes.HWND(hwnd)
        VK_MENU = 0x12
        VK_RETURN = 0x0D
        KEYEVENTF_KEYUP = 0x0002
        try:
            user32.SetForegroundWindow(h_win)
            time.sleep(0.12)
            user32.keybd_event(VK_MENU, 0, 0, 0)
            time.sleep(0.03)
            user32.keybd_event(VK_RETURN, 0, 0, 0)
            time.sleep(0.05)
            user32.keybd_event(VK_RETURN, 0, KEYEVENTF_KEYUP, 0)
            time.sleep(0.03)
            user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                if not user32.IsWindow(h_win):
                    return False
                st = int(user32.GetWindowLongW(h_win, gwl_style))
                if (st & ws_caption) != 0:
                    time.sleep(0.15)
                    return True
                time.sleep(0.1)
        except Exception:
            return False
        return False

    def restore(self) -> Dict[str, Any]:
        """Restore the game window's exact original frame, menu bar, and size."""
        if not self._is_windows():
            return {"ok": False, "borderless": False, "error": "Windows only."}

        if self._saved is None:
            self._enabled = False
            return {"ok": True, "borderless": False, "restored": False}

        import ctypes
        from ctypes import wintypes

        prev_dpi = self._enter_per_monitor_dpi_context()
        try:
            user32 = _get_win32_user32()
            saved = self._saved
            self._saved = None
            self._enabled = False
            h_win = wintypes.HWND(saved.hwnd)

            if not user32.IsWindow(h_win):
                return {"ok": True, "borderless": False, "restored": False, "note": "Window already closed."}

            GWL_STYLE = -16
            GWL_EXSTYLE = -20
            HWND_NOTOPMOST = wintypes.HWND(-2)
            SWP_FRAMECHANGED = 0x0020
            SWP_SHOWWINDOW = 0x0040
            SWP_NOOWNERZORDER = 0x0200

            user32.SetWindowLongW(h_win, GWL_STYLE, ctypes.c_long(saved.style).value)
            user32.SetWindowLongW(h_win, GWL_EXSTYLE, ctypes.c_long(saved.ex_style).value)
            if saved.hmenu:
                user32.SetMenu(h_win, wintypes.HMENU(saved.hmenu))
            left, top, right, bottom = saved.rect
            user32.SetWindowPos(
                h_win,
                HWND_NOTOPMOST,
                left,
                top,
                max(320, right - left),
                max(240, bottom - top),
                SWP_FRAMECHANGED | SWP_SHOWWINDOW | SWP_NOOWNERZORDER,
            )
            return {
                "ok": True,
                "borderless": False,
                "restored": True,
                "hwnd": saved.hwnd,
                "title": saved.title,
            }
        finally:
            self._leave_dpi_context(prev_dpi)

    def toggle(self, title_hints: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """Toggle between borderless fullscreen and original windowed mode."""
        if self._enabled:
            return self.restore()
        return self.enable(title_hints=title_hints)
