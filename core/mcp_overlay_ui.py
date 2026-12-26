"""Standalone always-on-top translucent Overlay HUD for MCP bidirectional messaging.

Displays live commentary, battle reflections, and clickable fork route buttons pushed
by an MCP Agent (e.g., Antigravity / Claude Code), and lets the player send directives,
choose map forks, pause/resume, or toggle Win32 Borderless Fullscreen on the game
window without ever Alt-Tabbing out of the game.

Usage:
    python -m core.mcp_overlay_ui --bridge-dir "D:\\Game\\...\\.autorpg_bridge" --title-hint "兰斯"
"""

from __future__ import annotations

import argparse
import platform
import tkinter as tk
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.mcp_hud_bridge import MCPHudBridge
from core.window_utils import BorderlessWindowController, DEFAULT_TITLE_HINTS


class MCPOverlayHUD:
    """Translucent Win32 HWND_TOPMOST overlay window backed by MCPHudBridge."""

    BG = "#0f1520"
    HEADER_BG = "#162033"
    CARD_BG = "#141d2c"
    BORDER = "#2a3b57"
    TEXT = "#e6eef9"
    MUTED = "#94a6c2"
    ACCENT = "#4f9cff"
    OK = "#34d399"
    WARN = "#fbbf24"
    USER_COLOR = "#c084fc"
    INPUT_BG = "#0b1019"

    def __init__(
        self,
        bridge: MCPHudBridge,
        *,
        title_hints: Optional[List[str]] = None,
        alpha: float = 0.86,
        width: int = 380,
        height: int = 340,
        poll_ms: int = 250,
        start_borderless: bool = False,
        auto_borderless: bool = False,
    ) -> None:
        self.bridge = bridge
        self.alpha = max(0.35, min(1.0, alpha))
        self._ghost_alpha = max(0.35, self.alpha - 0.30)
        self._is_ghost = False
        self._collapsed = False
        self._expanded_width = width
        self._expanded_height = height
        self._collapsed_height = 36
        self._poll_ms = max(120, poll_ms)
        self._auto_borderless = bool(auto_borderless or start_borderless)
        self._auto_borderless_hwnd: Optional[int] = None

        self._window_ctl = BorderlessWindowController(
            title_hints=tuple(title_hints) if title_hints else DEFAULT_TITLE_HINTS
        )
        self._drag_x = 0
        self._drag_y = 0
        self._last_msg_id = 0
        self._rendered_fork_key: str = ""
        self._paused = self.bridge.is_paused()

        self.root = tk.Tk()
        self.root.title("AutoRPG MCP HUD")
        self.root.configure(bg=self.BORDER)
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        try:
            self.root.attributes("-alpha", self.alpha)
        except tk.TclError:
            pass

        screen_w = self.root.winfo_screenwidth()
        x_pos = max(16, screen_w - width - 20)
        y_pos = 24
        self.root.geometry(f"{width}x{height}+{x_pos}+{y_pos}")

        font_family = "Microsoft YaHei UI" if platform.system() == "Windows" else "DejaVu Sans"
        self._font_title = (font_family, 9, "bold")
        self._font_small = (font_family, 8)
        self._font_body = (font_family, 9)
        self._font_header = (font_family, 9, "bold")

        self._build_ui()
        self._win32_hwnd: Optional[int] = None
        if platform.system() == "Windows":
            self._init_win32_topmost()
        self._closed = False
        self._topmost_tick = 0
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        if start_borderless:
            self._try_apply_borderless(silent=True)

    def _init_win32_topmost(self) -> None:
        try:
            import ctypes

            self.root.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            self._win32_hwnd = int(hwnd)
            GWL_EXSTYLE = -20
            WS_EX_TOPMOST = 0x00000008
            ex_style = ctypes.windll.user32.GetWindowLongW(self._win32_hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(self._win32_hwnd, GWL_EXSTYLE, ex_style | WS_EX_TOPMOST)
            self._raise_win32_topmost()
        except Exception:
            self._win32_hwnd = None

    def _raise_win32_topmost(self) -> None:
        if not self._win32_hwnd:
            return
        try:
            import ctypes

            ctypes.windll.user32.SetWindowPos(
                self._win32_hwnd,
                -1,  # HWND_TOPMOST
                0,
                0,
                0,
                0,
                0x0002 | 0x0001 | 0x0010 | 0x0040,
            )
        except Exception:
            pass

    def _build_ui(self) -> None:
        self._outer = tk.Frame(self._outer_parent(), bg=self.BG, highlightthickness=1, highlightbackground=self.BORDER)
        self._outer.pack(fill=tk.BOTH, expand=True)

        # ---- Header bar ----
        self._header = tk.Frame(self._outer, bg=self.HEADER_BG, height=34)
        self._header.pack(fill=tk.X)
        self._header.pack_propagate(False)

        self._dot_label = tk.Label(self._header, text="●", bg=self.HEADER_BG, fg=self.OK, font=self._font_title)
        self._dot_label.pack(side=tk.LEFT, padx=(8, 4))

        self._title_label = tk.Label(
            self._header,
            text="AutoRPG · MCP 浮窗",
            bg=self.HEADER_BG,
            fg=self.TEXT,
            font=self._font_title,
        )
        self._title_label.pack(side=tk.LEFT)

        for widget in (self._header, self._dot_label, self._title_label):
            widget.bind("<ButtonPress-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._on_drag)

        btn_cfg = {
            "bg": "#22304a",
            "fg": self.TEXT,
            "activebackground": "#2e4163",
            "activeforeground": self.TEXT,
            "relief": tk.FLAT,
            "bd": 0,
            "font": self._font_small,
            "padx": 6,
            "pady": 2,
            "cursor": "hand2",
        }

        tk.Button(self._header, text="×", command=self.close, **{**btn_cfg, "bg": "#3b2330"}).pack(
            side=tk.RIGHT, padx=(2, 6), pady=5
        )
        self._collapse_btn = tk.Button(self._header, text="—", command=self.toggle_collapse, **btn_cfg)
        self._collapse_btn.pack(side=tk.RIGHT, padx=2, pady=5)

        self._alpha_btn = tk.Button(self._header, text="透", command=self.toggle_ghost_alpha, **btn_cfg)
        self._alpha_btn.pack(side=tk.RIGHT, padx=2, pady=5)

        self._borderless_btn = tk.Button(
            self._header, text="无边框", command=self._on_toggle_borderless, **btn_cfg
        )
        self._borderless_btn.pack(side=tk.RIGHT, padx=2, pady=5)

        self._pause_btn = tk.Button(
            self._header,
            text="继续" if self._paused else "暂停",
            command=self._on_toggle_pause,
            **{**btn_cfg, "bg": "#1e3a5f"},
        )
        self._pause_btn.pack(side=tk.RIGHT, padx=2, pady=5)

        # ---- Collapsible body ----
        self._body = tk.Frame(self._outer, bg=self.BG)
        self._body.pack(fill=tk.BOTH, expand=True)

        meta_bar = tk.Frame(self._body, bg=self.CARD_BG, pady=4, padx=8)
        meta_bar.pack(fill=tk.X, padx=6, pady=(6, 4))

        self._meta_label = tk.Label(
            meta_bar,
            text="已就绪 · 等待 MCP Agent 同步",
            bg=self.CARD_BG,
            fg=self.MUTED,
            font=self._font_small,
            anchor="w",
        )
        self._meta_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Dynamic clickable fork buttons bar (packed only when fork_options non-empty)
        self._fork_frame = tk.Frame(self._body, bg="#261f12", pady=4, padx=6)

        # Live commentary / chat feed
        feed_frame = tk.Frame(self._body, bg=self.BG)
        feed_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=2)

        self._feed = tk.Text(
            feed_frame,
            bg=self.CARD_BG,
            fg=self.TEXT,
            insertbackground=self.TEXT,
            relief=tk.FLAT,
            wrap=tk.WORD,
            font=self._font_body,
            padx=8,
            pady=6,
            state=tk.DISABLED,
            cursor="arrow",
        )
        self._feed.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._feed.tag_configure("hdr_commentary", foreground=self.ACCENT, font=self._font_header)
        self._feed.tag_configure("hdr_review", foreground=self.OK, font=self._font_header)
        self._feed.tag_configure("hdr_fork", foreground=self.WARN, font=self._font_header)
        self._feed.tag_configure("hdr_alert", foreground=self.WARN, font=self._font_header)
        self._feed.tag_configure("hdr_user", foreground=self.USER_COLOR, font=self._font_header)
        self._feed.tag_configure("body", foreground=self.TEXT, font=self._font_body)
        self._feed.tag_configure("muted", foreground=self.MUTED, font=self._font_small)

        # ---- Bottom input bar (HUD -> MCP Agent) ----
        input_bar = tk.Frame(self._body, bg=self.BG)
        input_bar.pack(fill=tk.X, padx=6, pady=(4, 6))

        self._entry = tk.Entry(
            input_bar,
            bg=self.INPUT_BG,
            fg=self.TEXT,
            insertbackground=self.TEXT,
            relief=tk.FLAT,
            font=self._font_body,
            highlightthickness=1,
            highlightbackground=self.BORDER,
            highlightcolor=self.ACCENT,
        )
        self._entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 6))
        self._entry.bind("<Return>", lambda _e: self._on_send_message())

        tk.Button(
            input_bar,
            text="发送",
            command=self._on_send_message,
            bg=self.ACCENT,
            fg="#06111f",
            activebackground="#76b3ff",
            activeforeground="#06111f",
            relief=tk.FLAT,
            bd=0,
            font=self._font_title,
            padx=10,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        self._append_system_line("浮窗已连接 MCP 信箱。直接在此发指令或点选岔路，无需切屏。")

    def _outer_parent(self) -> tk.Tk:
        return self.root

    def _start_drag(self, event: tk.Event) -> None:
        self._drag_x = event.x_root - self.root.winfo_x()
        self._drag_y = event.y_root - self.root.winfo_y()

    def _on_drag(self, event: tk.Event) -> None:
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self.root.geometry(f"+{x}+{y}")

    def toggle_collapse(self) -> None:
        self._collapsed = not self._collapsed
        x = self.root.winfo_x()
        y = self.root.winfo_y()
        if self._collapsed:
            self._body.pack_forget()
            self.root.geometry(f"{self._expanded_width}x{self._collapsed_height}+{x}+{y}")
            self._collapse_btn.configure(text="+")
        else:
            self._body.pack(fill=tk.BOTH, expand=True)
            self.root.geometry(f"{self._expanded_width}x{self._expanded_height}+{x}+{y}")
            self._collapse_btn.configure(text="—")

    def toggle_ghost_alpha(self) -> None:
        self._is_ghost = not self._is_ghost
        target = self._ghost_alpha if self._is_ghost else self.alpha
        try:
            self.root.attributes("-alpha", target)
        except tk.TclError:
            pass

    def _try_apply_borderless(self, *, silent: bool = False) -> None:
        res = self._window_ctl.enable()
        if res.get("ok"):
            self._auto_borderless_hwnd = int(res.get("hwnd") or 0) or None
            self._borderless_btn.configure(text="还原窗口", bg="#1f4d3a")
            extra = "（已自动退出独占全屏）" if res.get("exited_exclusive_fullscreen") else ""
            self._append_system_line(f"已切换无边框全屏{extra}：{res.get('title', '游戏窗口')}")
            self._raise_win32_topmost()
        elif not silent:
            self._append_system_line(f"无边框切换失败：{res.get('error', '未找到游戏窗口')}")

    def _on_toggle_borderless(self) -> None:
        if self._window_ctl.is_enabled:
            self._auto_borderless = False
            self._auto_borderless_hwnd = None
            res = self._window_ctl.restore()
            if res.get("ok"):
                self._borderless_btn.configure(text="无边框", bg="#22304a")
                self._append_system_line("已还原游戏窗口边框与菜单栏（自动无边框已暂停）。")
        else:
            self._auto_borderless = True
            self._try_apply_borderless(silent=False)

    def _on_toggle_pause(self) -> None:
        self._paused = not self._paused
        self.bridge.set_paused(self._paused)
        self._dot_label.configure(fg=self.WARN if self._paused else self.OK)
        self._pause_btn.configure(text="继续" if self._paused else "暂停")
        self._append_system_line("已请求暂停（MCP 会在当前动作后停下）。" if self._paused else "已恢复继续推进。")

    def _on_send_message(self) -> None:
        text = self._entry.get().strip()
        if not text:
            return
        self._entry.delete(0, tk.END)
        self.bridge.send_user_message(text, kind="directive")
        self.refresh_once()

    def _on_click_fork_option(self, label: str, branch_type: int) -> None:
        self.bridge.send_user_message(f"选路：{label}", kind="fork_choice", branch_type=branch_type)
        self.refresh_once()

    def _append_system_line(self, text: str) -> None:
        self._feed.configure(state=tk.NORMAL)
        self._feed.insert(tk.END, f"· {text}\n", "muted")
        self._feed.see(tk.END)
        self._feed.configure(state=tk.DISABLED)

    def _render_fork_buttons(self, options: List[Dict[str, Any]]) -> None:
        key = "|".join(f"{o.get('branch_type')}:{o.get('label')}" for o in options)
        if key == self._rendered_fork_key:
            return
        self._rendered_fork_key = key

        for child in self._fork_frame.winfo_children():
            child.destroy()

        if not options:
            self._fork_frame.pack_forget()
            return

        tk.Label(
            self._fork_frame,
            text="岔路选择（点一下直接发给 MCP 继续推）：",
            bg="#261f12",
            fg=self.WARN,
            font=self._font_small,
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 3))

        for idx, opt in enumerate(options):
            lbl = str(opt.get("label") or f"路线 {idx + 1}")
            bt = int(opt.get("branch_type", idx))
            tk.Button(
                self._fork_frame,
                text=f"{idx + 1}. {lbl}",
                command=lambda l=lbl, b=bt: self._on_click_fork_option(l, b),
                bg="#3a2f18",
                fg=self.TEXT,
                activebackground="#554524",
                activeforeground=self.TEXT,
                relief=tk.FLAT,
                bd=0,
                anchor="w",
                font=self._font_small,
                padx=8,
                pady=3,
                cursor="hand2",
            ).pack(fill=tk.X, pady=1)

        # Insert above feed
        self._fork_frame.pack(fill=tk.X, padx=6, pady=(0, 4), before=self._feed.master)

    def refresh_once(self) -> None:
        st = self.bridge.read_state()
        adapter_name = st.get("adapter") or "MCP"
        self._title_label.configure(text=f"AutoRPG MCP · {adapter_name}")
        status_line = st.get("status_line") or f"阶段：{st.get('phase', 'idle')}"
        self._meta_label.configure(text=status_line)

        self._render_fork_buttons(list(st.get("fork_options") or []))

        msgs = list(st.get("messages") or [])
        new_msgs = [m for m in msgs if int(m.get("id", 0)) > self._last_msg_id]
        if new_msgs:
            self._feed.configure(state=tk.NORMAL)
            for m in new_msgs:
                kind = str(m.get("kind", "commentary"))
                title = str(m.get("title") or "").strip()
                ts = str(m.get("ts") or "")
                prefix_map = {
                    "commentary": "实况",
                    "review": "战后感想",
                    "fork": "岔路提醒",
                    "alert": "提示",
                    "user": "你",
                }
                hdr_tag = f"hdr_{kind}" if kind in prefix_map else "hdr_commentary"
                hdr_label = title or prefix_map.get(kind, "播报")
                hdr_text = f"[{ts}] {hdr_label}" if ts else hdr_label
                self._feed.insert(tk.END, f"{hdr_text}\n", hdr_tag)
                self._feed.insert(tk.END, f"{m.get('text', '')}\n\n", "body")
                self._last_msg_id = max(self._last_msg_id, int(m.get("id", 0)))
            self._feed.see(tk.END)
            self._feed.configure(state=tk.DISABLED)

    def _schedule_poll(self) -> None:
        if self._closed:
            return
        try:
            self.refresh_once()
            self._topmost_tick += 1
            if self._auto_borderless and (self._topmost_tick % 4 == 0):
                hwnd, _ = self._window_ctl.find_window()
                if hwnd and hwnd != self._auto_borderless_hwnd:
                    self._try_apply_borderless(silent=True)
                elif not hwnd and self._auto_borderless_hwnd is not None:
                    self._auto_borderless_hwnd = None
                    self._window_ctl._enabled = False
                    self._window_ctl._saved = None
                    self._borderless_btn.configure(text="无边框", bg="#22304a")
            if self._win32_hwnd and (self._topmost_tick % 3 == 0):
                self._raise_win32_topmost()
        except Exception:
            pass
        if not self._closed:
            self.root.after(self._poll_ms, self._schedule_poll)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._window_ctl.is_enabled:
            try:
                self._window_ctl.restore()
            except Exception:
                pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def run(self) -> None:
        self._schedule_poll()
        self.root.mainloop()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AutoRPG-Agent MCP Bidirectional Overlay HUD")
    parser.add_argument(
        "--bridge-dir",
        default=".autorpg_bridge",
        help="Bridge directory shared with the MCP server (contains mcp_hud_state.json / mcp_hud_inbox.json)",
    )
    parser.add_argument(
        "--title-hint",
        action="append",
        default=None,
        help="Game window title substring for the Borderless toggle (repeatable)",
    )
    parser.add_argument("--alpha", type=float, default=0.86, help="Window opacity (0.35-1.0)")
    parser.add_argument("--borderless", action="store_true", help="Auto-enable borderless fullscreen as soon as the game window appears")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    bridge = MCPHudBridge(Path(args.bridge_dir))
    hud = MCPOverlayHUD(
        bridge=bridge,
        title_hints=args.title_hint,
        alpha=args.alpha,
        start_borderless=bool(args.borderless),
        auto_borderless=bool(args.borderless),
    )
    hud.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
