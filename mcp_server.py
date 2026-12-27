"""Model Context Protocol (MCP) server for AutoRPG-Agent.

Allows any MCP-compatible Agent window (Antigravity, Claude Desktop, Cursor, Claude Code)
to directly take over RPG battles using the user's existing Agent subscription—especially
effective when paired with a short-lived per-battle subagent so the main chat stays clean.

Usage:
    # Stdio transport (standard for local MCP clients)
    python mcp_server.py

    # Pre-attach a target game on startup
    python mcp_server.py --adapter mock_rpg --boss
    python mcp_server.py --adapter bridge --bridge-dir ./bridge_io
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, List, Optional

from core.mcp_service import BattleSessionService, create_default_service

MCP_INSTRUCTIONS = """You are connected to AutoRPG-Agent via MCP to play a single-player turn-based RPG battle and dungeon progression strictly within the game rules.

Recommended low-context & Speak-Then-Act workflow:
1. If no game is attached yet, call `attach_game(adapter=...)`.
2. Call `observe_world()` (or `observe_battle()` during combat) to inspect the current phase and state.
3. During combat (`supports_turn_plan=True`), prefer `execute_turn_plan(steps=[...], reasoning="...", wait_for_speech="started")` so your spoken commentary begins before the combo executes, and enemy-turn `animating` frames settle cleanly into the next turn or post-battle screen.
4. Outside combat, combine announce -> wait for speech -> act -> auto-advance straight tiles in ONE call via `advance_world(action=..., say="...", wait_for_speech="finished", fast_forward_max_tiles=10)` (or `action="fast_forward"`).
5. Confirm-Before-Act (ONLY for map forks): whenever hitting a map fork (`quest_map_fork`), call `post_hud_message(...)` stating your proposed route and a concise reason in natural language, and pass `fork_options` with `recommended: true` (and optional brief `reason`) on the proposed route so the player can confirm by clicking or saying "好的"/"听你的"/"选2".
6. Treasure chests (`card_select`, including rare/event chests): do NOT pause for a confirmation popup; pick the best card directly via `advance_world(action="pick_card", ..., say="...", fast_forward_max_tiles=10)` while briefly announcing which card you picked and why (`recommended_policy="auto_pick_best"`).
7. Grand strategy & basecamp (`strategy_select`) and food-ticket upgrades (`food_ticket`): inspect `strategy` (turn, human_dead_pct, four nations, selectable quests) or `food` (food_ticket, selectable cards) from `observe_world()`, then commit via `advance_world(action="select_quest", seq=..., quest_index=..., quest_id=..., say="...")` or `advance_world(action="food_action", seq=..., food_op="pick_card"|"finish", card_index=..., say="...")`.
8. As soon as a battle or quest segment completes, call `get_session_summary()` if reporting back to a parent chat.
"""


def _create_mcp_instance(name: str, instructions: str) -> Any:
    """Support both mcp 2.x (MCPServer) and mcp 1.x (FastMCP)."""
    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer(name=name, instructions=instructions)
    except ImportError:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

        return FastMCP(name, instructions=instructions)


def build_mcp_server(service: Optional[BattleSessionService] = None) -> Any:
    """Create and configure the MCP server wired to a BattleSessionService."""
    svc = service or create_default_service()
    server = _create_mcp_instance("AutoRPG-Agent", instructions=MCP_INSTRUCTIONS)

    @server.tool(
        name="attach_game",
        description=(
            "Attach AutoRPG-Agent to a target RPG adapter ('mock_rpg', 'bridge', 'rpgmaker', 'rance10', or 'dcss'). "
            "Returns game_rules, supports_turn_plan, and initial battle readiness."
        ),
    )
    def attach_game(
        adapter: str = "mock_rpg",
        boss: bool = False,
        bridge_dir: str = "./bridge_io",
        game_dir: Optional[str] = None,
        dcss_seed: int = 42,
        enable_online_wiki: bool = False,
        action_delay_seconds: float = 0.0,
    ) -> Dict[str, Any]:
        return svc.attach_game(
            adapter=adapter,
            boss=boss,
            bridge_dir=bridge_dir,
            game_dir=game_dir,
            dcss_seed=dcss_seed,
            enable_online_wiki=enable_online_wiki,
            action_delay_seconds=action_delay_seconds,
        )

    @server.tool(
        name="observe_battle",
        description=(
            "Read the current self-contained BattleState JSON (HP, resources, enemies, buffs, "
            "usable actions, recent_events, and codex notes). Set advance_to_battle=True on "
            "dungeon adapters like DCSS to explore until the next enemy appears."
        ),
    )
    def observe_battle(
        compact: bool = True,
        advance_to_battle: bool = False,
    ) -> Dict[str, Any]:
        return svc.observe_battle(compact=compact, advance_to_battle=advance_to_battle)

    @server.tool(
        name="execute_action",
        description=(
            "Validate and execute a single legal ActionCommand (`action_id`, optional `target_id`, "
            "`reasoning`), immediately returning the post-action battle observation."
        ),
    )
    def execute_action(
        action_id: str,
        target_id: Optional[str] = None,
        reasoning: str = "",
        compact: bool = True,
    ) -> Dict[str, Any]:
        return svc.execute_action(
            action_id=action_id,
            target_id=target_id,
            reasoning=reasoning,
            compact=compact,
        )

    @server.tool(
        name="execute_turn_plan",
        description=(
            "Execute an ordered multi-step combo list for the CURRENT player turn in a single call "
            "(ideal when supports_turn_plan=True). Each step is re-validated against live state before "
            "execution; waits across transient `animating` enemy-turn frames and stops cleanly when the "
            "battle ends, turn advances, or a step becomes illegal. If `reasoning` is provided and the "
            "desktop pet HUD is online, announces commentary first and waits per `wait_for_speech` "
            "('started' | 'finished' | 'none') before executing. "
            "Each item in `steps` is an object: {\"action_id\": \"...\", \"target_id\": null or \"...\", \"reasoning\": \"...\"}."
        ),
    )
    def execute_turn_plan(
        steps: List[Dict[str, Any]],
        reasoning: str = "",
        compact: bool = True,
        wait_for_speech: str = "started",
        speech_timeout: float = 5.0,
    ) -> Dict[str, Any]:
        return svc.execute_turn_plan(
            steps=steps,
            reasoning=reasoning,
            compact=compact,
            wait_for_speech=wait_for_speech,
            speech_timeout=speech_timeout,
        )

    @server.tool(
        name="observe_world",
        description=(
            "Observe the current live game phase across battle, treasure card selection (card_select), "
            "pre-battle briefing (battle_info), dialog choices (dialog_choice), CP bonus setup (cp_select), "
            "title screen (title), food-ticket upgrades (food_ticket), grand strategy / basecamp quest "
            "selection (strategy_select), RPG Maker map exploration (map_explore), quest map routes "
            "(quest_map / quest_map_fork), and battle result, plus optional `save_slots` summary when "
            "exposed by the adapter."
        ),
    )
    def observe_world(
        compact: bool = True,
        wait_seconds: float = 0.0,
    ) -> Dict[str, Any]:
        return svc.observe_world(compact=compact, wait_seconds=wait_seconds)

    @server.tool(
        name="advance_world",
        description=(
            "Execute a non-battle dungeon or campaign action in ONE atomic call: optional HUD voice announcement "
            "(`say`, `say_kind`) -> wait for speech (`wait_for_speech`: 'finished' | 'started' | 'none') "
            "-> execute action ('start_battle', 'advance_map', 'pick_card', 'apply_party_ops', "
            "'set_auto_result', 'fast_forward', 'title_action', 'cp_select', 'dialog_choice', "
            "'save_game', 'load_game', 'refresh_saves', 'set_auto_skip_unread', 'select_quest', "
            "'food_action', 'explore_map', or 'set_world_config') -> optionally auto-advance "
            "consecutive single-path `quest_map` tiles (`fast_forward_max_tiles > 0`). "
            "Note: `save_game` and `load_game` strictly require `confirmed=True` and `slot >= 0`."
        ),
    )
    def advance_world(
        action: str,
        seq: int = 0,
        branch_type: int = 0,
        pick_index: int = 0,
        party_ops: Optional[List[List[Any]]] = None,
        auto_result: Optional[bool] = None,
        auto_skip_summary: Optional[bool] = None,
        wait_seconds: float = 4.0,
        say: str = "",
        say_kind: str = "status",
        wait_for_speech: str = "finished",
        speech_timeout: float = 6.0,
        fast_forward_max_tiles: int = 0,
        title_action: Optional[str] = None,
        toggle_indices: Optional[List[int]] = None,
        confirm: bool = True,
        option_index: int = 0,
        slot: int = -1,
        confirmed: bool = False,
        auto_skip_unread: Optional[bool] = None,
        quest_index: int = -1,
        quest_id: int = 0,
        food_op: str = "pick_card",
        card_index: int = -1,
        explore_action: str = "interact_event",
        event_id: int = 0,
        x: int = -1,
        y: int = -1,
        world_enabled: bool = False,
        story_advance: str = "manual",
        story_choices: str = "manual",
        allow_map_explore: bool = False,
    ) -> Dict[str, Any]:
        return svc.advance_world(
            action=action,
            seq=seq,
            branch_type=branch_type,
            pick_index=pick_index,
            party_ops=party_ops,
            auto_result=auto_result,
            auto_skip_summary=auto_skip_summary,
            wait_seconds=wait_seconds,
            say=say,
            say_kind=say_kind,
            wait_for_speech=wait_for_speech,
            speech_timeout=speech_timeout,
            fast_forward_max_tiles=fast_forward_max_tiles,
            title_action=title_action,
            toggle_indices=toggle_indices,
            confirm=confirm,
            option_index=option_index,
            slot=slot,
            confirmed=confirmed,
            auto_skip_unread=auto_skip_unread,
            quest_index=quest_index,
            quest_id=quest_id,
            food_op=food_op,
            card_index=card_index,
            explore_action=explore_action,
            event_id=event_id,
            x=x,
            y=y,
            world_enabled=world_enabled,
            story_advance=story_advance,
            story_choices=story_choices,
            allow_map_explore=allow_map_explore,
        )

    @server.tool(
        name="post_hud_message",
        description=(
            "Push live commentary, post-battle reflection, or confirm-before-act route proposals into the "
            "Desktop Pet Overlay HUD. On map forks (`quest_map_fork`), state your proposed route and brief "
            "reason naturally in `text` (instead of reading a bare option list), and pass `fork_options` "
            "marking the proposed route with `recommended: true` and optional concise `reason` so the "
            "player can confirm by clicking or saying '好的'/'听你的'. (Treasure chests `card_select` do "
            "not require confirmation popups—pick the best card directly and explain briefly via `say`.) "
            "Set `wait_for_speech` ('none' | 'started' | 'finished') to synchronize with TTS playback."
        ),
    )
    def post_hud_message(
        text: str,
        kind: str = "commentary",
        title: str = "",
        fork_options: Optional[List[Dict[str, Any]]] = None,
        wait_for_speech: str = "none",
        speech_timeout: float = 6.0,
    ) -> Dict[str, Any]:
        return svc.post_hud_message(
            text=text,
            kind=kind,
            title=title,
            fork_options=fork_options,
            wait_for_speech=wait_for_speech,
            speech_timeout=speech_timeout,
        )

    @server.tool(
        name="poll_hud_messages",
        description=(
            "Read unread user directives or clicked fork selections sent from the standalone MCP Overlay HUD "
            "(set wait_seconds > 0 to block while waiting for the player to pick a fork route in-game)."
        ),
    )
    def poll_hud_messages(
        wait_seconds: float = 0.0,
        mark_read: bool = True,
    ) -> Dict[str, Any]:
        return svc.poll_hud_messages(wait_seconds=wait_seconds, mark_read=mark_read)

    @server.tool(
        name="toggle_game_borderless",
        description=(
            "Enable, restore, or toggle reversible Win32 Borderless Windowed Fullscreen on the game window "
            "so translucent overlay HUDs render cleanly on top (set enabled=True/False or None to toggle)."
        ),
    )
    def toggle_game_borderless(
        enabled: Optional[bool] = None,
        title_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        return svc.toggle_game_borderless(enabled=enabled, title_hint=title_hint)

    @server.tool(
        name="get_session_summary",
        description=(
            "Return a concise battle settlement summary (outcome, turns, steps executed, remaining HP) "
            "for a short-lived battle subagent to hand back to the parent chat."
        ),
    )
    def get_session_summary() -> Dict[str, Any]:
        return svc.get_session_summary()

    @server.tool(
        name="detach_game",
        description="Cleanly disconnect and shut down the active game adapter session.",
    )
    def detach_game() -> Dict[str, Any]:
        return svc.detach_game()

    return server


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AutoRPG-Agent MCP Server")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--adapter",
        choices=["mock_rpg", "bridge", "rpgmaker", "rance10", "dcss"],
        default=None,
        help="Optional adapter to pre-attach immediately at startup",
    )
    parser.add_argument("--boss", action="store_true", help="Pre-attach mock_rpg in Boss mode")
    parser.add_argument("--bridge-dir", default="./bridge_io", help="Bridge directory when using --adapter bridge/rpgmaker/rance10")
    parser.add_argument("--game-dir", default=None, help="Game root directory when using --adapter rpgmaker/rance10")
    parser.add_argument("--dcss-seed", type=int, default=42, help="Seed when using --adapter dcss")
    parser.add_argument("--delay", type=float, default=0.0, help="Action delay seconds")
    parser.add_argument(
        "--allow-world-actions",
        action="store_true",
        help="Opt-in permission for non-battle world/dungeon actions via MCP advance_world",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    return parser.parse_args(argv)


def cli(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    service = create_default_service(args.config)
    service.allow_world_actions = bool(args.allow_world_actions)
    if args.adapter is not None:
        res = service.attach_game(
            adapter=args.adapter,
            boss=args.boss,
            bridge_dir=args.bridge_dir,
            game_dir=args.game_dir,
            dcss_seed=args.dcss_seed,
            action_delay_seconds=args.delay,
        )
        if not res.get("ok"):
            print(f"Failed to pre-attach adapter: {res.get('error')}", file=sys.stderr)
            return 1

    server = build_mcp_server(service)
    try:
        server.run(transport=args.transport)
    finally:
        service.detach_game()
    return 0


if __name__ == "__main__":
    sys.exit(cli())
