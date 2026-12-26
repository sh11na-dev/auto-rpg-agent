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

DEFAULT_TITLE_HINTS: Tuple[str, ...] = ("兰斯１０", "兰斯10", "Rance10", "Rance 10")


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

        user32 = ctypes.windll.user32
        found: list[Tuple[int, str]] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            low = title.lower()
            if title and any(h in low for h in hints):
                # Ignore our own overlay / console windows
                if "autorpg" in low:
                    return True
                found.append((int(hwnd), title))
                return False
            return True

        user32.EnumWindows(_enum_cb, 0)
        if not found:
            return None, ""
        return found[0]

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
        user32 = ctypes.windll.user32
        hwnd: Optional[int] = None
        title = ""
        if self._saved is not None and user32.IsWindow(self._saved.hwnd):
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
        HWND_NOTOPMOST = -2
        SWP_FRAMECHANGED = 0x0020
        SWP_SHOWWINDOW = 0x0040
        SWP_NOOWNERZORDER = 0x0200

        # Ensure window is not minimized/maximized before capturing rect/style
        if user32.IsIconic(hwnd) or user32.IsZoomed(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)

        class _MONITORINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
            ]

        hmon = user32.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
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
            user32.GetWindowRect(hwnd, ctypes.byref(pre_rect))
            pre_style = int(user32.GetWindowLongW(hwnd, GWL_STYLE))
            pre_menu = int(user32.GetMenu(hwnd) or 0)
            pre_w = int(pre_rect.right - pre_rect.left)
            pre_h = int(pre_rect.bottom - pre_rect.top)
            if (pre_style & WS_CAPTION) == 0 and pre_menu == 0 and pre_w >= mon_w and pre_h >= mon_h:
                exited_exclusive = self._exit_exclusive_fullscreen(user32, hwnd, GWL_STYLE, WS_CAPTION)

        if self._saved is None:
            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            orig_style = int(user32.GetWindowLongW(hwnd, GWL_STYLE))
            orig_ex = int(user32.GetWindowLongW(hwnd, GWL_EXSTYLE))
            orig_menu = int(user32.GetMenu(hwnd) or 0)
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
            user32.SetMenu(hwnd, 0)
        user32.SetWindowLongW(hwnd, GWL_STYLE, ctypes.c_long(new_style).value)
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ctypes.c_long(new_ex).value)
        flags = SWP_FRAMECHANGED | SWP_SHOWWINDOW | SWP_NOOWNERZORDER
        user32.SetWindowPos(hwnd, HWND_NOTOPMOST, mon_left, mon_top, mon_w, mon_h, flags)
        # Re-apply exact monitor rect once frame/menu recalculation completes
        user32.SetWindowPos(hwnd, HWND_NOTOPMOST, mon_left, mon_top, mon_w, mon_h, flags)
        self._enabled = True
        return {
            "ok": True,
            "borderless": True,
            "exited_exclusive_fullscreen": exited_exclusive,
            "hwnd": hwnd,
            "title": title,
            "geometry": [mon_left, mon_top, mon_w, mon_h],
        }

    @staticmethod
    def _exit_exclusive_fullscreen(user32: Any, hwnd: int, gwl_style: int, ws_caption: int) -> bool:
        """Send Alt+Enter to exit native DirectX exclusive fullscreen into Windowed mode."""
        VK_MENU = 0x12
        VK_RETURN = 0x0D
        KEYEVENTF_KEYUP = 0x0002
        try:
            user32.SetForegroundWindow(hwnd)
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
                if not user32.IsWindow(hwnd):
                    return False
                st = int(user32.GetWindowLongW(hwnd, gwl_style))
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

        prev_dpi = self._enter_per_monitor_dpi_context()
        try:
            user32 = ctypes.windll.user32
            saved = self._saved
            self._saved = None
            self._enabled = False

            if not user32.IsWindow(saved.hwnd):
                return {"ok": True, "borderless": False, "restored": False, "note": "Window already closed."}

            GWL_STYLE = -16
            GWL_EXSTYLE = -20
            HWND_NOTOPMOST = -2
            SWP_FRAMECHANGED = 0x0020
            SWP_SHOWWINDOW = 0x0040
            SWP_NOOWNERZORDER = 0x0200

            user32.SetWindowLongW(saved.hwnd, GWL_STYLE, ctypes.c_long(saved.style).value)
            user32.SetWindowLongW(saved.hwnd, GWL_EXSTYLE, ctypes.c_long(saved.ex_style).value)
            if saved.hmenu:
                user32.SetMenu(saved.hwnd, saved.hmenu)
            left, top, right, bottom = saved.rect
            user32.SetWindowPos(
                saved.hwnd,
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
