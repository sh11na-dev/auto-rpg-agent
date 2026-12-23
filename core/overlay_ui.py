"""Always-on-top translucent desktop corner overlay for single-monitor RPG play.

Built with Python's standard-library `tkinter` (zero extra pip packages needed on Windows).
Features:
- Always-on-top (`-topmost`), translucent (`-alpha`), frameless & draggable corner HUD
- 1-click collapse into a compact floating pill during story/CG scenes
- Live AI action + battle commentary/reaction feed and optional post-battle review card
- Inline tactical directive box (Enter = one-turn order, or check '常驻' for standing rule)
- Pause/Resume (synced with F8) and Single-Step debugging button
"""

from __future__ import annotations

import platform
import tkinter as tk
from typing import Any, Callable, Dict, Optional

from core.engine import BattleEngine


def format_overlay_feed_item(step: Dict[str, Any]) -> TupleHeaderAndBody:
    """Format one BattleEngine step dict into clean header + commentary lines."""
    turn = step.get("turn", "?")
    action_name = step.get("action_name") or step.get("action_id") or "?"
    target_id = step.get("target_id")
    target_str = f" → {target_id}" if target_id else ""
    tag = " [PLAN]" if step.get("from_plan_queue") else ""
    header = f"T{turn} · {action_name}{target_str}{tag}"
    body = str(step.get("reasoning") or "").strip()
    return header, body


TupleHeaderAndBody = tuple[str, str]


class TacticalOverlayWindow:
    """Translucent always-on-top corner HUD attached to a live BattleEngine."""

    BG = "#101521"
    HEADER_BG = "#182133"
    CARD_BG = "#141c2c"
    INPUT_BG = "#0c101a"
    BORDER = "#2a3954"
    TEXT = "#e8eef8"
    MUTED = "#8fa3c2"
    ACCENT = "#38bdf8"
    OK = "#34d399"
    WARN = "#fbbf24"
    REVIEW = "#e879f9"
    DANGER = "#f87171"

    def __init__(
        self,
        engine: BattleEngine,
        alpha: float = 0.86,
        width: int = 368,
        height: int = 410,
        poll_ms: int = 350,
        on_close: Optional[Callable[[], None]] = None,
    ) -> None:
        self.engine = engine
        self.alpha = max(0.35, min(1.0, alpha))
        self._ghost_mode = False
        self._collapsed = False
        self._expanded_width = width
        self._expanded_height = height
        self._collapsed_height = 36
        self._poll_ms = max(100, poll_ms)
        self._on_close = on_close

        self._drag_x = 0
        self._drag_y = 0
        self._rendered_step_count = -1
        self._rendered_review_id: Optional[str] = None
        self._rendered_card_seq: Optional[int] = None
        self._rendered_map_seq: Optional[int] = None
        self._rendered_party_key: Optional[str] = None

        self.root = tk.Tk()
        self.root.title("AutoRPG-Agent Overlay")
        self.root.configure(bg=self.BORDER)
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        try:
            self.root.attributes("-alpha", self.alpha)
        except tk.TclError:
            pass

        # Anchor to top-right corner with a small margin
        screen_w = self.root.winfo_screenwidth()
        x_pos = max(16, screen_w - width - 20)
        y_pos = 24
        self.root.geometry(f"{width}x{height}+{x_pos}+{y_pos}")

        font_family = "Microsoft YaHei UI" if platform.system() == "Windows" else "DejaVu Sans"
        self._font_title = (font_family, 9, "bold")
        self._font_small = (font_family, 8)
        self._font_body = (font_family, 9)
        self._font_header = (font_family, 9, "bold")

        self._persistent_var = tk.BooleanVar(value=False)
        self._review_var = tk.BooleanVar(value=bool(engine.config.enable_post_battle_review))
        self._auto_pick_var = tk.BooleanVar(value=bool(engine.config.enable_auto_pick_card))
        self._auto_map_var = tk.BooleanVar(value=bool(engine.config.enable_auto_map_advance))
        self._auto_party_var = tk.BooleanVar(value=bool(engine.config.enable_auto_party))
        self._auto_skip_var = tk.BooleanVar(value=bool(engine.config.enable_auto_skip_summary))

        self._build_ui()
        self._win32_hwnd: Optional[int] = None
        if platform.system() == "Windows":
            self._init_win32_topmost()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Escape>", lambda _e: self.toggle_collapse())

    def _init_win32_topmost(self) -> None:
        """Promote overlay to Win32 HWND_TOPMOST + WS_EX_TOOLWINDOW without stealing game focus."""
        try:
            import ctypes

            self.root.update_idletasks()
            hwnd = int(self.root.winfo_id())
            user32 = ctypes.windll.user32
            # For overrideredirect tkinter windows, GetParent may return the outer frame hwnd
            parent = user32.GetParent(hwnd)
            if parent:
                hwnd = int(parent)
            self._win32_hwnd = hwnd

            GWL_EXSTYLE = -20
            WS_EX_TOPMOST = 0x00000008
            WS_EX_TOOLWINDOW = 0x00000080
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_TOPMOST | WS_EX_TOOLWINDOW)
            self._raise_win32_topmost()
        except Exception:
            self._win32_hwnd = None

    def _raise_win32_topmost(self) -> None:
        """Re-assert HWND_TOPMOST without activating/minimizing fullscreen games."""
        if not self._win32_hwnd:
            return
        try:
            import ctypes

            HWND_TOPMOST = -1
            SWP_NOMOVE = 0x0002
            SWP_NOSIZE = 0x0001
            SWP_NOACTIVATE = 0x0010
            SWP_SHOWWINDOW = 0x0040
            ctypes.windll.user32.SetWindowPos(
                self._win32_hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
        except Exception:
            pass

    def _build_ui(self) -> None:
        # Outer 1px border frame
        self._outer = tk.Frame(self.root, bg=self.BG, highlightthickness=1, highlightbackground=self.BORDER)
        self._outer.pack(fill=tk.BOTH, expand=True)

        # ---- Header bar (draggable) ----
        self._header = tk.Frame(self._outer, bg=self.HEADER_BG, height=34)
        self._header.pack(fill=tk.X)
        self._header.pack_propagate(False)

        self._dot_label = tk.Label(self._header, text="●", bg=self.HEADER_BG, fg=self.OK, font=self._font_title)
        self._dot_label.pack(side=tk.LEFT, padx=(8, 4))

        self._title_label = tk.Label(
            self._header,
            text=f"AutoRPG · {self.engine.adapter.name}",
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

        self._step_btn = tk.Button(self._header, text="单步", command=self._on_step_once, **btn_cfg)
        self._step_btn.pack(side=tk.RIGHT, padx=2, pady=5)

        self._pause_btn = tk.Button(
            self._header, text="暂停", command=self._on_toggle_pause, **{**btn_cfg, "bg": "#1e3a5f"}
        )
        self._pause_btn.pack(side=tk.RIGHT, padx=2, pady=5)

        # ---- Collapsible body ----
        self._body = tk.Frame(self._outer, bg=self.BG)
        self._body.pack(fill=tk.BOTH, expand=True)

        # Telemetry + post-battle review toggle
        meta_bar = tk.Frame(self._body, bg=self.CARD_BG, pady=4, padx=8)
        meta_bar.pack(fill=tk.X, padx=6, pady=(6, 4))

        self._meta_label = tk.Label(
            meta_bar,
            text="待机中 · 等待进入战斗",
            bg=self.CARD_BG,
            fg=self.MUTED,
            font=self._font_small,
            anchor="w",
        )
        self._meta_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        review_chk = tk.Checkbutton(
            meta_bar,
            text="复盘",
            variable=self._review_var,
            command=self._on_toggle_review,
            bg=self.CARD_BG,
            fg=self.TEXT,
            selectcolor=self.INPUT_BG,
            activebackground=self.CARD_BG,
            activeforeground=self.TEXT,
            font=self._font_small,
            bd=0,
            highlightthickness=0,
        )
        review_chk.pack(side=tk.RIGHT)

        # Second compact toolbar row for opt-in automation switches
        opt_bar = tk.Frame(self._body, bg=self.CARD_BG, pady=2, padx=8)
        opt_bar.pack(fill=tk.X, padx=6, pady=(0, 4))

        auto_pick_chk = tk.Checkbutton(
            opt_bar,
            text="自动选卡",
            variable=self._auto_pick_var,
            command=self._on_toggle_auto_pick,
            bg=self.CARD_BG,
            fg=self.WARN,
            selectcolor=self.INPUT_BG,
            activebackground=self.CARD_BG,
            activeforeground=self.WARN,
            font=self._font_small,
            bd=0,
            highlightthickness=0,
        )
        auto_pick_chk.pack(side=tk.LEFT, padx=(0, 8))

        auto_map_chk = tk.Checkbutton(
            opt_bar,
            text="自动推图",
            variable=self._auto_map_var,
            command=self._on_toggle_auto_map,
            bg=self.CARD_BG,
            fg=self.ACCENT,
            selectcolor=self.INPUT_BG,
            activebackground=self.CARD_BG,
            activeforeground=self.ACCENT,
            font=self._font_small,
            bd=0,
            highlightthickness=0,
        )
        auto_map_chk.pack(side=tk.LEFT, padx=(0, 8))

        auto_party_chk = tk.Checkbutton(
            opt_bar,
            text="自动配队/加成",
            variable=self._auto_party_var,
            command=self._on_toggle_auto_party,
            bg=self.CARD_BG,
            fg=self.OK,
            selectcolor=self.INPUT_BG,
            activebackground=self.CARD_BG,
            activeforeground=self.OK,
            font=self._font_small,
            bd=0,
            highlightthickness=0,
        )
        auto_party_chk.pack(side=tk.LEFT, padx=(0, 8))

        auto_skip_chk = tk.Checkbutton(
            opt_bar,
            text="跳已看剧情",
            variable=self._auto_skip_var,
            command=self._on_toggle_auto_skip,
            bg=self.CARD_BG,
            fg=self.MUTED,
            selectcolor=self.INPUT_BG,
            activebackground=self.CARD_BG,
            activeforeground=self.TEXT,
            font=self._font_small,
            bd=0,
            highlightthickness=0,
        )
        auto_skip_chk.pack(side=tk.LEFT)

        # Live AI commentary & review text feed
        feed_frame = tk.Frame(self._body, bg=self.BG)
        feed_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=2)

        self._feed = tk.Text(
            feed_frame,
            bg=self.CARD_BG,
            fg=self.TEXT,
            font=self._font_body,
            wrap=tk.WORD,
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=6,
            spacing1=2,
            spacing3=4,
            state=tk.DISABLED,
            highlightthickness=1,
            highlightbackground="#1e2a40",
        )
        self._feed.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._feed.tag_configure("action", foreground=self.ACCENT, font=self._font_header)
        self._feed.tag_configure("body", foreground=self.TEXT, font=self._font_body)
        self._feed.tag_configure("muted", foreground=self.MUTED, font=self._font_small)
        self._feed.tag_configure("review_title", foreground=self.REVIEW, font=self._font_header)
        self._feed.tag_configure("card_title", foreground=self.WARN, font=self._font_header)
        self._feed.tag_configure("halt", foreground=self.DANGER, font=self._font_header)

        # Active directive banner
        self._dir_label = tk.Label(
            self._body,
            text="",
            bg=self.BG,
            fg=self.WARN,
            font=self._font_small,
            anchor="w",
            justify=tk.LEFT,
            wraplength=self._expanded_width - 20,
        )
        self._dir_label.pack(fill=tk.X, padx=8, pady=(2, 0))

        # Bottom directive input bar
        input_bar = tk.Frame(self._body, bg=self.BG, pady=6, padx=6)
        input_bar.pack(fill=tk.X)

        self._entry = tk.Entry(
            input_bar,
            bg=self.INPUT_BG,
            fg=self.TEXT,
            insertbackground=self.TEXT,
            relief=tk.FLAT,
            font=self._font_body,
            highlightthickness=1,
            highlightbackground=self.BORDER,
        )
        self._entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 4))
        self._entry.bind("<Return>", lambda _e: self._on_send_directive())

        persist_chk = tk.Checkbutton(
            input_bar,
            text="常驻",
            variable=self._persistent_var,
            bg=self.BG,
            fg=self.MUTED,
            selectcolor=self.INPUT_BG,
            activebackground=self.BG,
            activeforeground=self.TEXT,
            font=self._font_small,
            bd=0,
            highlightthickness=0,
        )
        persist_chk.pack(side=tk.LEFT, padx=(0, 4))

        send_btn = tk.Button(
            input_bar,
            text="指令",
            command=self._on_send_directive,
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=0,
            font=self._font_small,
            padx=8,
            pady=4,
            cursor="hand2",
        )
        send_btn.pack(side=tk.RIGHT)

    def _start_drag(self, event: tk.Event) -> None:
        self._drag_x = event.x_root - self.root.winfo_x()
        self._drag_y = event.y_root - self.root.winfo_y()

    def _on_drag(self, event: tk.Event) -> None:
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self.root.geometry(f"+{x}+{y}")

    def toggle_collapse(self) -> None:
        self._collapsed = not self._collapsed
        x, y = self.root.winfo_x(), self.root.winfo_y()
        if self._collapsed:
            self._body.pack_forget()
            self._collapse_btn.configure(text="+")
            self.root.geometry(f"{self._expanded_width}x{self._collapsed_height}+{x}+{y}")
        else:
            self._body.pack(fill=tk.BOTH, expand=True)
            self._collapse_btn.configure(text="—")
            self.root.geometry(f"{self._expanded_width}x{self._expanded_height}+{x}+{y}")

    def toggle_ghost_alpha(self) -> None:
        self._ghost_mode = not self._ghost_mode
        target_alpha = 0.58 if self._ghost_mode else self.alpha
        try:
            self.root.attributes("-alpha", target_alpha)
        except tk.TclError:
            pass

    def _on_toggle_pause(self) -> None:
        self.engine.toggle_pause()
        self.refresh_once()

    def _on_step_once(self) -> None:
        self.engine.request_single_step()

    def _on_toggle_review(self) -> None:
        self.engine.set_post_battle_review_enabled(bool(self._review_var.get()))

    def _on_toggle_auto_pick(self) -> None:
        self.engine.set_auto_pick_card_enabled(bool(self._auto_pick_var.get()))

    def _on_toggle_auto_map(self) -> None:
        self.engine.set_auto_map_advance_enabled(bool(self._auto_map_var.get()))

    def _on_toggle_auto_party(self) -> None:
        self.engine.set_auto_party_enabled(bool(self._auto_party_var.get()))

    def _on_toggle_auto_skip(self) -> None:
        self.engine.set_auto_skip_summary_enabled(bool(self._auto_skip_var.get()))

    def _on_send_directive(self) -> None:
        text = self._entry.get().strip()
        if not text:
            if self._persistent_var.get():
                self.engine.set_persistent_directive("")
                self.refresh_once()
            return
        if self._persistent_var.get():
            self.engine.set_persistent_directive(text)
        else:
            self.engine.enqueue_one_turn_directive(text)
        self._entry.delete(0, tk.END)
        self.refresh_once()

    def refresh_once(self) -> None:
        """Pull latest BattleEngine snapshot and update HUD widgets safely."""
        snap = self.engine.get_live_snapshot()
        paused = bool(snap.get("paused"))
        self._dot_label.configure(fg=self.WARN if paused else self.OK)
        self._pause_btn.configure(text="继续" if paused else "暂停")
        self._review_var.set(bool(snap.get("enable_post_battle_review")))
        self._auto_pick_var.set(bool(snap.get("enable_auto_pick_card")))
        self._auto_map_var.set(bool(snap.get("enable_auto_map_advance")))
        self._auto_party_var.set(bool(snap.get("enable_auto_party")))
        self._auto_skip_var.set(bool(snap.get("enable_auto_skip_summary")))

        st = snap.get("state")
        if st:
            res = st.get("resources") or {}
            res_str = " ".join(f"{k}:{v}" for k, v in list(res.items())[:3])
            boss_tag = " [BOSS]" if st.get("is_boss_battle") else ""
            self._meta_label.configure(text=f"T{st.get('turn', 1)}{boss_tag} · {res_str}")
        else:
            self._meta_label.configure(text="待机中 · 等待进入战斗（按 F8 托管）")

        dirs = snap.get("directives") or {}
        dir_parts = []
        if dirs.get("persistent"):
            dir_parts.append(f"常驻: {dirs['persistent']}")
        if dirs.get("one_turn_queue"):
            dir_parts.append(f"下步: {' / '.join(dirs['one_turn_queue'])}")
        self._dir_label.configure(text=" | ".join(dir_parts))

        steps = snap.get("recent_steps") or []
        last_rev = snap.get("last_review")
        rev_key = f"{last_rev['battle_id']}:{last_rev['steps']}" if last_rev else None
        card_adv = snap.get("last_card_advice")
        card_key = int(card_adv["seq"]) if card_adv else None
        map_alert = snap.get("last_map_alert")
        map_key = int(map_alert["seq"]) if map_alert else None
        party_adv = snap.get("last_party_advice")
        party_key = (
            f"{party_adv.get('seq')}:{party_adv.get('applied')}:{len(party_adv.get('bonus_changes') or [])}:{len(party_adv.get('party_changes') or [])}"
            if party_adv
            else None
        )
        halt_reason = snap.get("halt_reason")

        if (
            len(steps) != self._rendered_step_count
            or rev_key != self._rendered_review_id
            or card_key != self._rendered_card_seq
            or map_key != self._rendered_map_seq
            or party_key != self._rendered_party_key
            or halt_reason
        ):
            self._rendered_step_count = len(steps)
            self._rendered_review_id = rev_key
            self._rendered_card_seq = card_key
            self._rendered_map_seq = map_key
            self._rendered_party_key = party_key
            self._feed.configure(state=tk.NORMAL)
            self._feed.delete("1.0", tk.END)

            if not steps and not last_rev and not card_adv and not map_alert and not party_adv:
                self._feed.insert(
                    tk.END,
                    "进入战斗后这里会实时滚动 AI 的出牌与吐槽。\n下方输入框可随时下达临时/常驻战术指令。\n",
                    "muted",
                )
            else:
                for step in steps[-12:]:
                    header, body = format_overlay_feed_item(step)
                    self._feed.insert(tk.END, f"▸ {header}\n", "action")
                    if body:
                        self._feed.insert(tk.END, f"  {body}\n", "body")

            if map_alert and map_alert.get("kind") == "fork":
                opts = " | ".join(
                    f"[{i + 1}] {lbl}" for i, lbl in enumerate(map_alert.get("options") or [])
                )
                loc = " · ".join(
                    x for x in (map_alert.get("quest_name"), map_alert.get("place_name")) if x
                )
                self._feed.insert(
                    tk.END,
                    f"\n🧭 遇到岔路，请求玩家选路！（{loc or '副本探索'}）\n",
                    "card_title",
                )
                if opts:
                    self._feed.insert(tk.END, f"  可选路线: {opts}\n", "body")

            if party_adv and (party_adv.get("bonus_changes") or party_adv.get("party_changes")):
                mode_p = "已自动应用" if party_adv.get("applied") else "仅建议(勾选自动配队/加成生效)"
                changes = " ; ".join(
                    [*(party_adv.get("bonus_changes") or []), *(party_adv.get("party_changes") or [])]
                )
                self._feed.insert(
                    tk.END,
                    f"\n📋 部队加成/编队 · {mode_p}\n",
                    "action",
                )
                self._feed.insert(tk.END, f"  调整: {changes}\n", "body")
                if party_adv.get("reasoning"):
                    self._feed.insert(tk.END, f"  理由: {party_adv['reasoning']}\n", "muted")

            if last_rev:
                res_info = last_rev.get("battle_result") or {}
                res_tail = ""
                if res_info:
                    box_s = "掉箱✓" if res_info.get("got_treasure") else "未掉箱"
                    res_tail = f" · 超杀{res_info.get('overkill_pct', 0)}% · 宝箱率{res_info.get('treasure_pct', 0)}%({box_s})"
                self._feed.insert(
                    tk.END,
                    f"\n★ 战后复盘 ({last_rev['turns']}回合/{last_rev['steps']}步{res_tail})\n",
                    "review_title",
                )
                self._feed.insert(tk.END, f"{last_rev['summary_text']}\n", "body")
                if last_rev.get("learned_lesson"):
                    self._feed.insert(
                        tk.END,
                        f"  🧠 写入经验本: {last_rev['learned_lesson']}\n",
                        "card_title",
                    )

            if card_adv:
                mode_lbl = "已自动选卡" if card_adv.get("auto_picked") else "选卡建议(请手动点选)"
                cands = card_adv.get("candidates") or []
                cand_line = " | ".join(
                    f"[{c['index'] + 1}]{c['name']}({c['get_state']})" for c in cands
                )
                self._feed.insert(
                    tk.END,
                    f"\n◆ 战后宝箱 · {mode_lbl} → [{int(card_adv['recommended_index']) + 1}] {card_adv['recommended_name']}\n",
                    "card_title",
                )
                if cand_line:
                    self._feed.insert(tk.END, f"  候选: {cand_line}\n", "muted")
                if card_adv.get("reasoning"):
                    self._feed.insert(tk.END, f"  {card_adv['reasoning']}\n", "body")

            if halt_reason:
                self._feed.insert(tk.END, f"\n⚠ 熔断暂停: {halt_reason}\n", "halt")

            self._feed.see(tk.END)
            self._feed.configure(state=tk.DISABLED)

    def _schedule_poll(self) -> None:
        if not self.root.winfo_exists():
            return
        self._raise_win32_topmost()
        self.refresh_once()
        self.root.after(self._poll_ms, self._schedule_poll)

    def close(self) -> None:
        self.engine.stop()
        if self._on_close is not None:
            self._on_close()
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def run(self) -> None:
        """Start periodic refresh and enter tkinter mainloop (must run on main thread)."""
        self.refresh_once()
        self.root.after(self._poll_ms, self._schedule_poll)
        self.root.mainloop()
