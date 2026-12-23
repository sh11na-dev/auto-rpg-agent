"""Live PTY adapter driving the real Dungeon Crawl Stone Soup (DCSS) game binary."""

from __future__ import annotations

try:
    import fcntl
    import pty
    import termios
except ImportError:  # Windows has no POSIX PTY/termios
    fcntl = None  # type: ignore[assignment]
    pty = None  # type: ignore[assignment]
    termios = None  # type: ignore[assignment]
import os
import select
import shutil
import signal
import struct
import tempfile
import time
from pathlib import Path
from typing import List, Optional

import pyte

from adapters.base import BaseAdapter
from adapters.dcss.parser import (
    DCSSInventoryItem,
    DCSSSnapshot,
    parse_dcss_inventory,
    parse_dcss_screen,
    snapshot_to_battle_state,
)
from core.protocol import ActionCommand, BattleState

CODEX_PATH = Path(__file__).with_name("codex.json")

DCSS_GAME_RULES = (
    "你正在实机游玩经典开源回合制地牢 RPG《Dungeon Crawl Stone Soup》(DCSS)，职业是牛头人狂战士 (Minotaur Berserker of Trog)。"
    "1) 看到单个普通怪时，优先直接用 `melee_tab`（Tab 近战追击）高效击杀；"
    "2) 当血量偏低（<55%）或面对 2 只以上怪物/命名 Boss 时，可优先使用 `ability_trogs_hand`（强力回血）、已鉴定的保命药水（curing / heal wounds）或 `ability_berserk`（狂暴）；"
    "3) 注意狂暴期间无法喝药或读卷轴，且狂暴结束后会进入短暂 `-Berserk` 减速期；未鉴定的药水/卷轴仅在绝境时尝试。"
)


class DCSSAdapter(BaseAdapter):
    """Controls a real /usr/games/crawl process via PTY + pyte virtual terminal."""

    name = "dcss"

    def __init__(
        self,
        crawl_bin: str = "/usr/games/crawl",
        seed: int = 42,
        species: str = "Mi",
        background: str = "Be",
        weapon: str = "hand axe",
        sprint_map: Optional[str] = None,
        save_dir: Optional[str | Path] = None,
        cols: int = 100,
        rows: int = 30,
    ) -> None:
        self.crawl_bin = crawl_bin
        self.seed = seed
        self.species = species
        self.background = background
        self.weapon = weapon
        self.sprint_map = sprint_map
        self._explicit_save_dir = Path(save_dir) if save_dir else None
        self._temp_dir: Optional[Path] = None
        self.cols = cols
        self.rows = rows

        self._pid: Optional[int] = None
        self._fd: Optional[int] = None
        self._screen = pyte.Screen(cols, rows)
        self._stream = pyte.Stream(self._screen)

        self._battle_counter = 0
        self._current_battle_id = "dcss_battle_0"
        self._in_encounter = False
        self._battle_turn = 1
        self._last_snapshot = DCSSSnapshot()
        self._inventory: List[DCSSInventoryItem] = []
        self._inventory_dirty = True
        self._seen_kill_lines: List[str] = []
        self.total_kills = 0
        self.battles_completed = 0

    def __enter__(self) -> "DCSSAdapter":
        self.attach()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def attach(self) -> bool:
        if not Path(self.crawl_bin).exists():
            return False

        if self._explicit_save_dir is not None:
            run_dir = self._explicit_save_dir
            shutil.rmtree(run_dir, ignore_errors=True)
            run_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="autorpg_dcss_"))
            run_dir = self._temp_dir

        args = [self.crawl_bin]
        if self.sprint_map:
            args.extend(["-sprint", "-sprint-map", self.sprint_map])
        args.extend(
            [
                "-name",
                "AutoRPG",
                "-species",
                self.species,
                "-background",
                self.background,
                "-dir",
                str(run_dir),
                "-seed",
                str(self.seed),
                "-extra-opt-last",
                f"weapon={self.weapon}",
                "-extra-opt-last",
                "travel_delay=-1",
                "-extra-opt-last",
                "rest_delay=-1",
                "-extra-opt-last",
                "show_more=false",
                "-extra-opt-last",
                "autofight_stop=0",
                "-extra-opt-last",
                "hp_warning=0",
                "-extra-opt-last",
                "easy_confirm=all",
            ]
        )

        self._screen = pyte.Screen(self.cols, self.rows)
        self._stream = pyte.Stream(self._screen)

        pid, fd = pty.fork()
        if pid == 0:
            os.environ["TERM"] = "xterm-256color"
            os.execv(self.crawl_bin, args)

        self._pid = pid
        self._fd = fd
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", self.rows, self.cols, 0, 0))

        # Wait for DCSS dungeon initialization and initial HUD render
        self._drain(max_wait=12.0, idle_wait=0.45)
        self._refresh_snapshot()
        return self._last_snapshot.max_hp > 0

    def close(self) -> None:
        if self._pid is not None:
            try:
                os.kill(self._pid, signal.SIGTERM)
                os.waitpid(self._pid, 0)
            except OSError:
                pass
            self._pid = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._temp_dir is not None:
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None

    def get_game_rules(self) -> str:
        return DCSS_GAME_RULES

    def get_codex_path(self) -> Optional[Path]:
        return CODEX_PATH

    def get_screen_lines(self) -> List[str]:
        return list(self._screen.display)

    def get_last_snapshot(self) -> DCSSSnapshot:
        return self._last_snapshot

    def get_inventory(self) -> List[DCSSInventoryItem]:
        return list(self._inventory)

    def is_alive(self) -> bool:
        if self._pid is None or self._fd is None:
            return False
        return not self._last_snapshot.is_dead

    def _drain(self, max_wait: float = 2.0, idle_wait: float = 0.22) -> int:
        if self._fd is None:
            return 0
        start = time.time()
        got_any = False
        last_data = start
        total_bytes = 0
        while True:
            now = time.time()
            if now - start > max_wait:
                break
            if got_any and (now - last_data) > idle_wait:
                break
            r, _, _ = select.select([self._fd], [], [], 0.05)
            if r:
                try:
                    data = os.read(self._fd, 65536)
                    if not data:
                        break
                    total_bytes += len(data)
                    got_any = True
                    last_data = time.time()
                    self._stream.feed(data.decode("utf-8", errors="replace"))
                except OSError:
                    break
        return total_bytes

    def _send_keys(self, keys: str, max_wait: float = 1.6, idle_wait: float = 0.2) -> None:
        if self._fd is None:
            return
        os.write(self._fd, keys.encode("utf-8"))
        self._drain(max_wait=max_wait, idle_wait=idle_wait)

    def _clear_transient_prompts(self) -> None:
        """Dismiss --more--, level-up stat choices, or stray menus without disrupting combat."""
        for _ in range(4):
            snap = parse_dcss_screen(self._screen.display)
            if snap.is_dead:
                self._last_snapshot = snap
                return
            if snap.in_ability_menu or snap.in_inventory_menu:
                self._send_keys("\x1b", max_wait=0.8, idle_wait=0.15)
                continue
            if snap.modal_prompt == "level_up_stat":
                self._send_keys("S", max_wait=0.8, idle_wait=0.15)
                continue
            if snap.has_more_prompt:
                self._send_keys(" ", max_wait=0.8, idle_wait=0.15)
                continue
            if snap.modal_prompt == "confirm_yn":
                self._send_keys("y", max_wait=0.8, idle_wait=0.15)
                continue
            self._last_snapshot = snap
            return
        self._last_snapshot = parse_dcss_screen(self._screen.display)

    def _sync_inventory(self) -> None:
        """Read potions & scrolls via DCSS inventory screen ('i' -> Esc), taking 0.0 game turns."""
        if not self.is_alive():
            return
        self._send_keys("i", max_wait=1.0, idle_wait=0.18)
        inv_lines = list(self._screen.display)
        if inv_lines and inv_lines[0].lstrip().startswith("Inventory:"):
            self._inventory = parse_dcss_inventory(inv_lines)
        self._send_keys("\x1b", max_wait=0.8, idle_wait=0.15)
        self._clear_transient_prompts()
        self._inventory_dirty = False

    def _refresh_snapshot(self) -> DCSSSnapshot:
        self._clear_transient_prompts()
        snap = self._last_snapshot

        # Track newly observed kills from the combat log
        kill_lines = [line for line in snap.message_log if "you kill " in line.lower() or "you destroy " in line.lower()]
        if kill_lines:
            overlap = 0
            max_ov = min(len(self._seen_kill_lines), len(kill_lines))
            for k in range(max_ov, 0, -1):
                if self._seen_kill_lines[-k:] == kill_lines[:k]:
                    overlap = k
                    break
            new_kills = kill_lines[overlap:]
            self.total_kills += len(new_kills)
            self._seen_kill_lines = kill_lines

        # Track encounter transitions; mark inventory dirty when entering a new encounter
        if snap.monsters and not snap.is_dead:
            if not self._in_encounter:
                self._in_encounter = True
                self._battle_counter += 1
                self._current_battle_id = f"dcss_battle_{self._battle_counter}"
                self._battle_turn = 1
                self._inventory_dirty = True
        else:
            if self._in_encounter and not snap.is_dead:
                self.battles_completed += 1
            self._in_encounter = False

        return snap

    def is_in_battle(self) -> bool:
        if self._pid is None or self._fd is None:
            return False
        snap = self._refresh_snapshot()
        return (not snap.is_dead) and bool(snap.monsters)

    def read_state(self) -> BattleState:
        snap = self._refresh_snapshot()
        if self._inventory_dirty and not snap.is_dead:
            self._sync_inventory()
            snap = self._last_snapshot
        return snapshot_to_battle_state(
            snap=snap,
            battle_id=self._current_battle_id,
            turn=self._battle_turn,
            kills=self.total_kills,
            inventory=self._inventory,
        )

    def execute(self, cmd: ActionCommand) -> bool:
        if not self.is_alive():
            return False

        prev_time = self._last_snapshot.game_time

        if cmd.action_id == "melee_tab":
            self._send_keys("\t", max_wait=1.5, idle_wait=0.2)
        elif cmd.action_id == "ability_berserk":
            self._send_keys("a", max_wait=0.8, idle_wait=0.15)
            self._send_keys("a", max_wait=1.2, idle_wait=0.2)
        elif cmd.action_id == "ability_trogs_hand":
            self._send_keys("a", max_wait=0.8, idle_wait=0.15)
            self._send_keys("b", max_wait=1.2, idle_wait=0.2)
        elif cmd.action_id == "wait_turn":
            self._send_keys(".", max_wait=1.2, idle_wait=0.2)
        elif cmd.action_id.startswith("quaff_") and len(cmd.action_id) == 7:
            slot = cmd.action_id[-1]
            self._send_keys("q", max_wait=0.8, idle_wait=0.15)
            self._send_keys(slot, max_wait=1.2, idle_wait=0.2)
            self._inventory_dirty = True
        elif cmd.action_id.startswith("read_") and len(cmd.action_id) == 6:
            slot = cmd.action_id[-1]
            self._send_keys("r", max_wait=0.8, idle_wait=0.15)
            self._send_keys(slot, max_wait=1.2, idle_wait=0.2)
            self._inventory_dirty = True
        elif cmd.action_id.startswith("evoke_") and len(cmd.action_id) == 7:
            slot = cmd.action_id[-1]
            self._send_keys("V", max_wait=0.8, idle_wait=0.15)
            self._send_keys(slot, max_wait=0.8, idle_wait=0.15)
            self._send_keys("\r", max_wait=1.2, idle_wait=0.2)
            self._inventory_dirty = True
        else:
            return False

        snap = self._refresh_snapshot()

        # If Tab didn't advance time (e.g., monster blocked/not autofightable), take a cautious wait step
        if cmd.action_id == "melee_tab" and snap.game_time == prev_time and snap.monsters and not snap.is_dead:
            self._send_keys(".", max_wait=1.0, idle_wait=0.18)
            self._refresh_snapshot()

        self._battle_turn += 1
        return True

    def advance_to_next_battle(self, max_explore_actions: int = 12) -> bool:
        """Simulate the player resting & exploring between fights until a real enemy appears."""
        for _ in range(max_explore_actions):
            snap = self._refresh_snapshot()
            if snap.is_dead:
                return False
            if snap.monsters:
                return True

            # Rest to recover HP when safe and hurt (or recovering from -Berserk)
            if snap.hp < snap.max_hp or any("-berserk" in s.lower() or "slow" in s.lower() for s in snap.statuses):
                self._send_keys("5", max_wait=2.5, idle_wait=0.25)
                snap = self._refresh_snapshot()
                if snap.is_dead:
                    return False
                if snap.monsters:
                    return True

            # Auto-explore the dungeon floor ('o') until an enemy comes into sight
            prev_time = snap.game_time
            self._send_keys("o", max_wait=3.0, idle_wait=0.3)
            snap = self._refresh_snapshot()
            if snap.is_dead:
                return False
            if snap.monsters:
                return True

            # If floor is fully explored ('Done exploring'), travel to downstairs ('G>' / '>')
            recent_text = " ".join(snap.message_log[-3:]).lower()
            if "done exploring" in recent_text or "nothing left to explore" in recent_text or snap.game_time == prev_time:
                self._send_keys("X>\r", max_wait=2.5, idle_wait=0.3)
                self._send_keys(">", max_wait=2.0, idle_wait=0.3)
                snap = self._refresh_snapshot()
                if snap.is_dead:
                    return False
                if snap.monsters:
                    return True

        return self.is_in_battle()

    def get_fallback_action(self, state: BattleState) -> Optional[ActionCommand]:
        tab = state.get_action("melee_tab")
        if tab and tab.usable:
            return ActionCommand(
                reasoning="DCSS safe fallback: auto-melee nearest visible enemy (Tab).",
                action_id="melee_tab",
                target_id=None,
            )
        return ActionCommand(
            reasoning="DCSS safe fallback: wait 1 turn.",
            action_id="wait_turn",
            target_id=None,
        )
