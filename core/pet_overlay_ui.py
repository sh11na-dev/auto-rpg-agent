"""High-craft PySide6 Desktop Pet Overlay HUD for AutoRPG-Agent (MCP & API compatible).

Renders an anti-aliased per-pixel transparent chibi desktop pet perched unobtrusively
over borderless-fullscreen RPGs (such as Rance 10), paired with:
  - Auto-fading glassmorphic rounded speech bubbles for live commentary & battle reviews
  - Reactive pet expressions (`idle`, `thinking`, `happy`, `alert`) + subtle floating motion
  - Clickable map-fork choice buttons inside the bubble (zero Alt-Tab!)
  - Click-pet pop-up mini directive input bar (Enter to send straight to MCP inbox)
  - Hover micro-toolbar: 1-click reversible Win32 Borderless Fullscreen, Pause/Resume,
    History drawer, and Close (auto-restores game window frame on exit)

Usage:
    python -m core.pet_overlay_ui --bridge-dir "D:\\Game\\...\\.autorpg_bridge" --borderless
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.mcp_hud_bridge import MCPHudBridge
from core.window_utils import BorderlessWindowController, DEFAULT_TITLE_HINTS, raise_window_topmost

DEFAULT_SKIN_DIR = Path(__file__).resolve().parent.parent / "assets" / "pet_gemini"


def choose_pet_mood(phase: str, latest_msg: Optional[Dict[str, Any]] = None) -> str:
    """Map current game phase & latest HUD message to one of (`idle`, `thinking`, `happy`, `alert`)."""
    if phase == "quest_map_fork":
        return "alert"
    if latest_msg:
        kind = str(latest_msg.get("kind") or "")
        text = str(latest_msg.get("text") or "")
        if kind in ("fork", "alert"):
            return "alert"
        if kind == "review" or any(k in text for k in ("秒杀", "超杀", "掉箱", "胜利", "开心", "拿下", "无伤")):
            return "happy"
        if kind == "commentary":
            return "thinking"
    if phase in ("battle", "battle_info", "card_select"):
        return "thinking"
    if phase == "battle_result":
        return "happy"
    return "idle"


def run_pet_overlay(
    bridge_dir: str | Path = ".autorpg_bridge",
    *,
    skin_dir: Optional[str | Path] = None,
    title_hints: Optional[List[str]] = None,
    start_borderless: bool = False,
    pet_size: int = 230,
    bubble_auto_hide_ms: int = 9000,
) -> int:
    """Launch the PySide6 desktop pet overlay event loop."""
    from PySide6.QtCore import QEasingCurve, QPoint, QPropertyAnimation, QSize, Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QIcon, QMovie, QPainter, QPixmap
    from PySide6.QtWidgets import (
        QApplication,
        QFrame,
        QGraphicsDropShadowEffect,
        QGraphicsOpacityEffect,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QPushButton,
        QScrollArea,
        QVBoxLayout,
        QWidget,
    )

    bridge = MCPHudBridge(Path(bridge_dir))
    resolved_skin = Path(skin_dir) if skin_dir else DEFAULT_SKIN_DIR
    hints = tuple(title_hints) if title_hints else DEFAULT_TITLE_HINTS

    class _PetAvatarWidget(QLabel):
        """Draggable, clickable transparent chibi avatar with gentle bobbing & mood switching."""

        def __init__(self, skin_path: Path, size: int, parent: QWidget) -> None:
            super().__init__(parent)
            self._size = size
            self._skin_path = skin_path
            self._pixmaps: Dict[str, QPixmap] = {}
            self._movies: Dict[str, QMovie] = {}
            self._mood = "idle"
            self._drag_origin: Optional[QPoint] = None
            self._dragging = False
            self._bob_phase = 0.0
            self._hop_frames = 0
            self.on_click = None
            self.on_drag_delta = None
            self.on_hover_changed = None

            self.setFixedSize(int(size * 0.84), size + 14)
            self.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self._load_sprites()
            self.set_mood("idle")

        def _load_sprites(self) -> None:
            for mood in ("idle", "thinking", "happy", "alert"):
                gif_p = self._skin_path / f"{mood}.gif"
                png_p = self._skin_path / f"{mood}.png"
                if gif_p.exists():
                    mv = QMovie(str(gif_p))
                    mv.setScaledSize(QSize(self._size, self._size))
                    self._movies[mood] = mv
                elif png_p.exists():
                    pm = QPixmap(str(png_p))
                    if not pm.isNull():
                        self._pixmaps[mood] = pm.scaled(
                            int(self._size * 0.84),
                            self._size,
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
            # Fallback painted Gemini sparkle emblem if no sprite files found
            if not self._pixmaps and not self._movies:
                pm = QPixmap(self._size, self._size)
                pm.fill(Qt.GlobalColor.transparent)
                p = QPainter(pm)
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                p.setBrush(QColor("#6878E8"))
                p.setPen(QColor("#E68AE8"))
                p.drawEllipse(16, 16, self._size - 32, self._size - 32)
                p.setPen(QColor("#FFFFFF"))
                p.setFont(QFont("Microsoft YaHei UI", 16, QFont.Weight.Bold))
                p.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, "✦\nGemini")
                p.end()
                self._pixmaps["idle"] = pm

        def set_mood(self, mood: str, *, hop: bool = False) -> None:
            target = mood if (mood in self._pixmaps or mood in self._movies) else "idle"
            if target != self._mood or (not self.pixmap() and self.movie() is None):
                if self._mood in self._movies:
                    self._movies[self._mood].stop()
                self._mood = target
                if target in self._movies:
                    mv = self._movies[target]
                    self.setMovie(mv)
                    mv.start()
                elif target in self._pixmaps:
                    self.setMovie(None)
                    self.setPixmap(self._pixmaps[target])
            if hop:
                self._hop_frames = 10

        def tick_animation(self) -> None:
            self._bob_phase = (self._bob_phase + 0.14) % (2.0 * math.pi)
            if self._hop_frames > 0:
                t = (10 - self._hop_frames) / 10.0
                dy = int(-10 * math.sin(t * math.pi))
                self._hop_frames -= 1
            else:
                dy = int(round(3.5 * math.sin(self._bob_phase)))
            self.setContentsMargins(0, max(0, 7 + dy), 0, max(0, 7 - dy))

        def enterEvent(self, event) -> None:
            if callable(self.on_hover_changed):
                self.on_hover_changed(True)
            super().enterEvent(event)

        def leaveEvent(self, event) -> None:
            if callable(self.on_hover_changed):
                self.on_hover_changed(False)
            super().leaveEvent(event)

        def mousePressEvent(self, event) -> None:
            if event.button() == Qt.MouseButton.LeftButton:
                self._drag_origin = event.globalPosition().toPoint()
                self._dragging = False
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event) -> None:
            if self._drag_origin is not None and (event.buttons() & Qt.MouseButton.LeftButton):
                curr = event.globalPosition().toPoint()
                delta = curr - self._drag_origin
                if not self._dragging and (abs(delta.x()) + abs(delta.y()) >= 5):
                    self._dragging = True
                if self._dragging and callable(self.on_drag_delta):
                    self.on_drag_delta(delta)
                    self._drag_origin = curr
                event.accept()
                return
            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event) -> None:
            if event.button() == Qt.MouseButton.LeftButton:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
                was_dragging = self._dragging
                self._drag_origin = None
                self._dragging = False
                if not was_dragging and callable(self.on_click):
                    self.on_click()
                event.accept()
                return
            super().mouseReleaseEvent(event)

    class GeminiDesktopPet(QWidget):
        """Frameless per-pixel translucent desktop pet + smart speech bubble HUD."""

        BUBBLE_W = 316

        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("AutoRPG Gemini Pet")
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

            self._window_ctl = BorderlessWindowController(title_hints=hints)
            self._auto_borderless = bool(start_borderless)
            self._auto_borderless_hwnd: Optional[int] = None
            self._paused = bridge.is_paused()
            self._last_msg_id = 0
            self._history: List[Dict[str, Any]] = []
            self._rendered_fork_key = ""
            self._has_active_fork = False
            self._show_history = False
            self._show_input = False
            self._hovered = False
            self._bubble_on_left = True
            self._poll_tick = 0

            self._build_ui()
            self._place_initial_position()

            # Timers
            self._anim_timer = QTimer(self)
            self._anim_timer.timeout.connect(self._avatar.tick_animation)
            self._anim_timer.start(55)

            self._poll_timer = QTimer(self)
            self._poll_timer.timeout.connect(self._on_poll)
            self._poll_timer.start(250)

            self._hide_bubble_timer = QTimer(self)
            self._hide_bubble_timer.setSingleShot(True)
            self._hide_bubble_timer.timeout.connect(self._auto_hide_bubble)

            self._hide_tools_timer = QTimer(self)
            self._hide_tools_timer.setSingleShot(True)
            self._hide_tools_timer.timeout.connect(self._maybe_hide_toolbar)

            if self._auto_borderless:
                QTimer.singleShot(300, lambda: self._try_apply_borderless(silent=True))

        def _build_ui(self) -> None:
            self._root_layout = QHBoxLayout(self)
            self._root_layout.setContentsMargins(10, 10, 10, 10)
            self._root_layout.setSpacing(8)
            self._root_layout.setAlignment(Qt.AlignmentFlag.AlignBottom)

            # ---- Speech Bubble Container ----
            self._bubble_card = QFrame(self)
            self._bubble_card.setObjectName("BubbleCard")
            self._bubble_card.setFixedWidth(self.BUBBLE_W)
            self._bubble_card.setStyleSheet(
                """
                QFrame#BubbleCard {
                    background-color: rgba(20, 24, 42, 228);
                    border: 1.5px solid rgba(140, 126, 245, 210);
                    border-radius: 16px;
                }
                QLabel#BubbleHeader {
                    color: #b79cff;
                    font-family: "Microsoft YaHei UI";
                    font-size: 11px;
                    font-weight: bold;
                }
                QLabel#BubbleStatus {
                    color: #93a6cc;
                    font-family: "Microsoft YaHei UI";
                    font-size: 10px;
                }
                QLabel#BubbleBody {
                    color: #eef3ff;
                    font-family: "Microsoft YaHei UI";
                    font-size: 12px;
                }
                QPushButton.ForkBtn {
                    background-color: rgba(104, 120, 232, 70);
                    color: #f4f7ff;
                    border: 1px solid rgba(181, 108, 240, 160);
                    border-radius: 8px;
                    padding: 6px 10px;
                    text-align: left;
                    font-family: "Microsoft YaHei UI";
                    font-size: 12px;
                }
                QPushButton.ForkBtn:hover {
                    background-color: rgba(181, 108, 240, 130);
                }
                QLineEdit#DirectiveInput {
                    background-color: rgba(11, 14, 26, 235);
                    color: #f0f5ff;
                    border: 1px solid rgba(115, 132, 235, 175);
                    border-radius: 8px;
                    padding: 5px 8px;
                    font-family: "Microsoft YaHei UI";
                    font-size: 12px;
                }
                QPushButton#SendBtn {
                    background-color: #7b76ea;
                    color: #ffffff;
                    border: none;
                    border-radius: 8px;
                    padding: 5px 11px;
                    font-family: "Microsoft YaHei UI";
                    font-size: 11px;
                    font-weight: bold;
                }
                QPushButton#SendBtn:hover {
                    background-color: #9b7cf4;
                }
                QPushButton#MiniCloseBtn {
                    background: transparent;
                    color: #8ea0c4;
                    border: none;
                    font-size: 13px;
                    padding: 0px 4px;
                }
                QPushButton#MiniCloseBtn:hover {
                    color: #ffffff;
                }
                """
            )
            shadow = QGraphicsDropShadowEffect(self._bubble_card)
            shadow.setBlurRadius(22)
            shadow.setColor(QColor(12, 10, 32, 175))
            shadow.setOffset(0, 4)
            self._bubble_card.setGraphicsEffect(shadow)

            self._bubble_opacity = QGraphicsOpacityEffect(self._bubble_card)
            self._bubble_opacity.setOpacity(1.0)
            self._bubble_anim: Optional[QPropertyAnimation] = None

            b_lay = QVBoxLayout(self._bubble_card)
            b_lay.setContentsMargins(12, 10, 12, 10)
            b_lay.setSpacing(6)

            # Bubble top bar (title + collapse ×)
            top_row = QHBoxLayout()
            top_row.setSpacing(4)
            self._bubble_header = QLabel("✦ Gemini 助手", self._bubble_card)
            self._bubble_header.setObjectName("BubbleHeader")
            top_row.addWidget(self._bubble_header, 1)

            hide_btn = QPushButton("×", self._bubble_card)
            hide_btn.setObjectName("MiniCloseBtn")
            hide_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            hide_btn.clicked.connect(self._collapse_bubble)
            top_row.addWidget(hide_btn)
            b_lay.addLayout(top_row)

            self._status_label = QLabel("待机中 · 点击小人可发指令", self._bubble_card)
            self._status_label.setObjectName("BubbleStatus")
            self._status_label.setWordWrap(True)
            b_lay.addWidget(self._status_label)

            # Main message text (or scrollable history)
            self._body_label = QLabel(
                "我蹲在角落陪你推图啦！\n点我一下就能直接发指令，遇岔路我会自动举牌问你。",
                self._bubble_card,
            )
            self._body_label.setObjectName("BubbleBody")
            self._body_label.setWordWrap(True)
            self._body_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

            self._scroll = QScrollArea(self._bubble_card)
            self._scroll.setWidgetResizable(True)
            self._scroll.setFrameShape(QFrame.Shape.NoFrame)
            self._scroll.setStyleSheet("background: transparent;")
            self._scroll.setMaximumHeight(200)
            self._scroll.setWidget(self._body_label)
            b_lay.addWidget(self._scroll)

            # Dynamic clickable fork buttons
            self._fork_container = QWidget(self._bubble_card)
            self._fork_layout = QVBoxLayout(self._fork_container)
            self._fork_layout.setContentsMargins(0, 2, 0, 2)
            self._fork_layout.setSpacing(4)
            self._fork_container.hide()
            b_lay.addWidget(self._fork_container)

            # Pop-up directive input row (shown when clicking pet or in fork/history mode)
            self._input_row = QWidget(self._bubble_card)
            in_lay = QHBoxLayout(self._input_row)
            in_lay.setContentsMargins(0, 2, 0, 0)
            in_lay.setSpacing(6)
            self._input_edit = QLineEdit(self._input_row)
            self._input_edit.setObjectName("DirectiveInput")
            self._input_edit.setPlaceholderText("给 AI 发指令（回车发送）…")
            self._input_edit.returnPressed.connect(self._on_send_directive)
            in_lay.addWidget(self._input_edit, 1)

            send_btn = QPushButton("发", self._input_row)
            send_btn.setObjectName("SendBtn")
            send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            send_btn.clicked.connect(self._on_send_directive)
            in_lay.addWidget(send_btn)
            self._input_row.hide()
            b_lay.addWidget(self._input_row)

            # ---- Pet Column (Avatar + Hover Micro-Toolbar) ----
            self._pet_col = QWidget(self)
            p_lay = QVBoxLayout(self._pet_col)
            p_lay.setContentsMargins(0, 0, 0, 0)
            p_lay.setSpacing(2)
            p_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

            self._avatar = _PetAvatarWidget(resolved_skin, pet_size, self._pet_col)
            self._avatar.on_click = self._on_pet_clicked
            self._avatar.on_drag_delta = self._on_pet_dragged
            self._avatar.on_hover_changed = self._on_hover_changed
            p_lay.addWidget(self._avatar, 0, Qt.AlignmentFlag.AlignCenter)

            # Hover mini pill toolbar under her feet (hidden when mouse leaves -> zero clutter!)
            self._toolbar = QFrame(self._pet_col)
            self._toolbar.setObjectName("PetToolbar")
            self._toolbar.setStyleSheet(
                """
                QFrame#PetToolbar {
                    background-color: rgba(20, 24, 42, 215);
                    border: 1px solid rgba(130, 120, 235, 165);
                    border-radius: 12px;
                }
                QPushButton {
                    background: transparent;
                    color: #dce6ff;
                    border: none;
                    border-radius: 7px;
                    padding: 3px 6px;
                    font-family: "Microsoft YaHei UI";
                    font-size: 10px;
                }
                QPushButton:hover {
                    background-color: rgba(123, 118, 234, 120);
                    color: #ffffff;
                }
                """
            )
            t_lay = QHBoxLayout(self._toolbar)
            t_lay.setContentsMargins(5, 2, 5, 2)
            t_lay.setSpacing(2)

            self._btn_borderless = QPushButton("无边框", self._toolbar)
            self._btn_borderless.setCursor(Qt.CursorShape.PointingHandCursor)
            self._btn_borderless.clicked.connect(self._on_toggle_borderless)
            t_lay.addWidget(self._btn_borderless)

            self._btn_pause = QPushButton("继续" if self._paused else "暂停", self._toolbar)
            self._btn_pause.setCursor(Qt.CursorShape.PointingHandCursor)
            self._btn_pause.clicked.connect(self._on_toggle_pause)
            t_lay.addWidget(self._btn_pause)

            self._btn_hist = QPushButton("记录", self._toolbar)
            self._btn_hist.setCursor(Qt.CursorShape.PointingHandCursor)
            self._btn_hist.clicked.connect(self._on_toggle_history)
            t_lay.addWidget(self._btn_hist)

            btn_quit = QPushButton("×", self._toolbar)
            btn_quit.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_quit.clicked.connect(self.close)
            t_lay.addWidget(btn_quit)

            self._toolbar.hide()
            p_lay.addWidget(self._toolbar, 0, Qt.AlignmentFlag.AlignCenter)

            self._root_layout.addWidget(self._bubble_card, 0, Qt.AlignmentFlag.AlignBottom)
            self._root_layout.addWidget(self._pet_col, 0, Qt.AlignmentFlag.AlignBottom)
            self.adjustSize()

        def _place_initial_position(self) -> None:
            screen = QApplication.primaryScreen()
            if screen is None:
                return
            geo = screen.availableGeometry()
            self.adjustSize()
            x = geo.right() - self.width() - 16
            y = geo.bottom() - self.height() - 28
            self.move(max(geo.left(), x), max(geo.top(), y))

        def _reflow_bubble_side(self) -> None:
            screen = QApplication.primaryScreen()
            if screen is None:
                return
            mid_x = screen.geometry().center().x()
            pet_center_x = self.x() + (self.width() // 2)
            want_left = pet_center_x >= mid_x
            if want_left != self._bubble_on_left:
                self._bubble_on_left = want_left
                self._root_layout.removeWidget(self._bubble_card)
                self._root_layout.removeWidget(self._pet_col)
                if want_left:
                    self._root_layout.addWidget(self._bubble_card, 0, Qt.AlignmentFlag.AlignBottom)
                    self._root_layout.addWidget(self._pet_col, 0, Qt.AlignmentFlag.AlignBottom)
                else:
                    self._root_layout.addWidget(self._pet_col, 0, Qt.AlignmentFlag.AlignBottom)
                    self._root_layout.addWidget(self._bubble_card, 0, Qt.AlignmentFlag.AlignBottom)
                self.adjustSize()

        def _keep_pet_anchored_after_resize(self, old_pet_global: QPoint) -> None:
            self.adjustSize()
            new_pet_global = self._pet_col.mapToGlobal(QPoint(0, 0))
            diff = old_pet_global - new_pet_global
            if diff.x() or diff.y():
                self.move(self.pos() + diff)

        def _show_bubble(self, *, auto_hide: bool = True, focus_input: bool = False) -> None:
            anchor = self._pet_col.mapToGlobal(QPoint(0, 0))
            self._bubble_card.show()
            self._keep_pet_anchored_after_resize(anchor)
            if focus_input:
                self._input_edit.setFocus()
            if auto_hide and not self._has_active_fork and not self._show_input and not self._show_history:
                self._hide_bubble_timer.start(bubble_auto_hide_ms)
            else:
                self._hide_bubble_timer.stop()

        def _collapse_bubble(self) -> None:
            if self._has_active_fork:
                return
            self._show_input = False
            self._show_history = False
            self._input_row.hide()
            anchor = self._pet_col.mapToGlobal(QPoint(0, 0))
            self._bubble_card.hide()
            self._keep_pet_anchored_after_resize(anchor)

        def _auto_hide_bubble(self) -> None:
            if self._hovered or self._has_active_fork or self._show_input or self._show_history:
                return
            self._collapse_bubble()

        def _on_hover_changed(self, hovered: bool) -> None:
            self._hovered = hovered
            if hovered:
                self._hide_tools_timer.stop()
                self._hide_bubble_timer.stop()
                if not self._toolbar.isVisible():
                    anchor = self._pet_col.mapToGlobal(QPoint(0, 0))
                    self._toolbar.show()
                    self._keep_pet_anchored_after_resize(anchor)
            else:
                self._hide_tools_timer.start(650)
                if (
                    self._bubble_card.isVisible()
                    and not self._has_active_fork
                    and not self._show_input
                    and not self._show_history
                ):
                    self._hide_bubble_timer.start(4500)

        def _maybe_hide_toolbar(self) -> None:
            if not self.underMouse() and not self._hovered:
                anchor = self._pet_col.mapToGlobal(QPoint(0, 0))
                self._toolbar.hide()
                self._keep_pet_anchored_after_resize(anchor)

        def enterEvent(self, event) -> None:
            self._on_hover_changed(True)
            super().enterEvent(event)

        def leaveEvent(self, event) -> None:
            self._on_hover_changed(False)
            super().leaveEvent(event)

        def _on_pet_dragged(self, delta: QPoint) -> None:
            self.move(self.pos() + delta)
            self._reflow_bubble_side()

        def _on_pet_clicked(self) -> None:
            # Toggle quick directive input bubble cleanly
            if self._bubble_card.isVisible() and self._show_input and not self._has_active_fork:
                self._collapse_bubble()
                return
            self._show_input = True
            self._input_row.show()
            self._show_bubble(auto_hide=False, focus_input=True)

        def _on_toggle_history(self) -> None:
            self._show_history = not self._show_history
            if self._show_history:
                self._render_history_text()
                self._show_input = True
                self._input_row.show()
                self._show_bubble(auto_hide=False)
            else:
                self._render_latest_text()
                self._show_input = False
                self._input_row.hide()
                self._show_bubble(auto_hide=True)

        def _on_send_directive(self) -> None:
            text = self._input_edit.text().strip()
            if not text:
                return
            self._input_edit.clear()
            bridge.send_user_message(text, kind="directive")
            self._show_input = False
            self._input_row.hide()
            self._avatar.set_mood("happy", hop=True)
            self._on_poll()

        def _on_click_fork(self, label: str, branch_type: int) -> None:
            bridge.send_user_message(f"选路：{label}", kind="fork_choice", branch_type=branch_type)
            self._avatar.set_mood("happy", hop=True)
            self._on_poll()

        def _try_apply_borderless(self, *, silent: bool = False) -> None:
            res = self._window_ctl.enable()
            if res.get("ok"):
                self._auto_borderless_hwnd = int(res.get("hwnd") or 0) or None
                self._btn_borderless.setText("还原")
                geom = res.get("geometry")
                g_s = f" {geom[2]}×{geom[3]}" if isinstance(geom, list) and len(geom) == 4 else ""
                self._status_label.setText(f"无边框全屏已生效{g_s}")
                if not silent:
                    self._body_label.setText(f"已把《{res.get('title', '游戏')}》切好无边框全屏啦！")
                    self._avatar.set_mood("happy", hop=True)
                    self._show_bubble(auto_hide=True)
                self._raise_topmost()
            elif not silent:
                self._body_label.setText("还没检测到《兰斯 10》窗口哦，先打开游戏我马上帮你切无边框！")
                self._avatar.set_mood("alert")
                self._show_bubble(auto_hide=True)

        def _on_toggle_borderless(self) -> None:
            if self._window_ctl.is_enabled:
                self._auto_borderless = False
                self._auto_borderless_hwnd = None
                res = self._window_ctl.restore()
                if res.get("ok"):
                    self._btn_borderless.setText("无边框")
                    self._status_label.setText("已还原普通窗口")
                    self._body_label.setText("已还原游戏窗口边框和菜单栏。")
                    self._show_bubble(auto_hide=True)
            else:
                self._auto_borderless = True
                self._try_apply_borderless(silent=False)

        def _on_toggle_pause(self) -> None:
            self._paused = not self._paused
            bridge.set_paused(self._paused)
            self._btn_pause.setText("继续" if self._paused else "暂停")
            self._status_label.setText("已暂停" if self._paused else "已恢复推进")
            self._body_label.setText("好哒，先暂停等你发话！" if self._paused else "收到，继续往后推！")
            self._avatar.set_mood("idle" if self._paused else "happy", hop=True)
            self._show_bubble(auto_hide=True)

        def _render_latest_text(self) -> None:
            if not self._history:
                return
            m = self._history[-1]
            kind = str(m.get("kind", "commentary"))
            title_map = {
                "commentary": "✦ 战况实况",
                "review": "★ 战后感想",
                "fork": "❓ 岔路选择",
                "alert": "✦ 提示",
                "user": "💬 你发了指令",
            }
            hdr = str(m.get("title") or "").strip() or title_map.get(kind, "✦ Gemini")
            ts = str(m.get("ts") or "")
            self._bubble_header.setText(f"{hdr}  {ts}".strip())
            self._body_label.setText(str(m.get("text") or ""))

        def _render_history_text(self) -> None:
            self._bubble_header.setText("✦ 最近消息记录")
            lines = []
            for m in self._history[-8:]:
                ts = m.get("ts", "")
                title = m.get("title") or m.get("kind", "")
                lines.append(f"[{ts}] {title}\n{m.get('text', '')}")
            self._body_label.setText("\n\n".join(lines) if lines else "暂无消息记录。")

        def _render_fork_buttons(self, options: List[Dict[str, Any]]) -> None:
            key = "|".join(f"{o.get('branch_type')}:{o.get('label')}" for o in options)
            if key == self._rendered_fork_key:
                return
            self._rendered_fork_key = key
            self._has_active_fork = bool(options)

            while self._fork_layout.count():
                item = self._fork_layout.takeAt(0)
                if item and item.widget():
                    item.widget().deleteLater()

            if not options:
                self._fork_container.hide()
                return

            for idx, opt in enumerate(options):
                lbl = str(opt.get("label") or f"路线 {idx + 1}")
                bt = int(opt.get("branch_type", idx))
                btn = QPushButton(f"{idx + 1}. {lbl}", self._fork_container)
                btn.setProperty("class", "ForkBtn")
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.clicked.connect(lambda _=False, l=lbl, b=bt: self._on_click_fork(l, b))
                self._fork_layout.addWidget(btn)

            self._fork_container.show()
            self._avatar.set_mood("alert", hop=True)
            self._show_bubble(auto_hide=False)

        def _raise_topmost(self) -> None:
            if platform.system() == "Windows":
                try:
                    raise_window_topmost(int(self.winId()))
                except Exception:
                    pass

        def _on_poll(self) -> None:
            st = bridge.read_state()
            phase = str(st.get("phase") or "idle")
            status_line = str(st.get("status_line") or "").strip()
            if status_line:
                self._status_label.setText(status_line)

            fork_opts = list(st.get("fork_options") or [])
            self._render_fork_buttons(fork_opts)

            msgs = list(st.get("messages") or [])
            new_msgs = [m for m in msgs if int(m.get("id", 0)) > self._last_msg_id]
            if new_msgs:
                for m in new_msgs:
                    self._history.append(m)
                    self._last_msg_id = max(self._last_msg_id, int(m.get("id", 0)))
                self._history = self._history[-30:]
                if self._show_history:
                    self._render_history_text()
                else:
                    self._render_latest_text()
                mood = choose_pet_mood(phase, new_msgs[-1])
                self._avatar.set_mood(mood, hop=True)
                self._show_bubble(auto_hide=(not self._has_active_fork))
            elif not self._has_active_fork:
                self._avatar.set_mood(choose_pet_mood(phase, None), hop=False)

            self._poll_tick += 1
            if self._auto_borderless and (self._poll_tick % 4 == 0):
                hwnd, _ = self._window_ctl.find_window()
                if hwnd and hwnd != self._auto_borderless_hwnd:
                    self._try_apply_borderless(silent=True)
                elif not hwnd and self._auto_borderless_hwnd is not None:
                    self._auto_borderless_hwnd = None
                    self._window_ctl._enabled = False
                    self._window_ctl._saved = None
                    self._btn_borderless.setText("无边框")
            if self._poll_tick % 3 == 0:
                self._raise_topmost()

        def closeEvent(self, event) -> None:
            if self._window_ctl.is_enabled:
                try:
                    self._window_ctl.restore()
                except Exception:
                    pass
            super().closeEvent(event)

    app = QApplication.instance() or QApplication(sys.argv)
    pet = GeminiDesktopPet()
    pet.show()
    pet._raise_topmost()
    return int(app.exec())


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AutoRPG-Agent PySide6 Desktop Pet Overlay")
    parser.add_argument(
        "--bridge-dir",
        default=".autorpg_bridge",
        help="Bridge directory shared with MCP / adapter",
    )
    parser.add_argument(
        "--skin-dir",
        default=None,
        help="Directory containing idle/thinking/happy/alert (.png or .gif) sprites",
    )
    parser.add_argument(
        "--title-hint",
        action="append",
        default=None,
        help="Game window title substring for reversible Borderless Fullscreen",
    )
    parser.add_argument(
        "--borderless",
        action="store_true",
        help="Auto-enable reversible borderless fullscreen as soon as the game window appears",
    )
    parser.add_argument("--size", type=int, default=230, help="Pet avatar height in pixels (default: 230)")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    return run_pet_overlay(
        bridge_dir=args.bridge_dir,
        skin_dir=args.skin_dir,
        title_hints=args.title_hint,
        start_borderless=bool(args.borderless),
        pet_size=max(96, min(320, int(args.size))),
    )


if __name__ == "__main__":
    raise SystemExit(main())
