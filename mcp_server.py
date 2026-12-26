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

MCP_INSTRUCTIONS = """You are connected to AutoRPG-Agent via MCP to play a single-player turn-based RPG battle strictly within the game rules.

Recommended low-context workflow (ideal for a short-lived battle subagent):
1. If no game is attached yet, call `attach_game(adapter=...)`.
2. Call `observe_battle()` to receive the self-contained compact BattleState JSON, `game_rules`, and `supports_turn_plan`.
3. If `supports_turn_plan` is true (e.g. Rance 10 / mock_rpg), prefer `execute_turn_plan(steps=[...])` to run your entire player-turn combo in ONE tool call; otherwise call `execute_action(action_id=..., target_id=...)`.
4. Both execution tools automatically validate your actions and return the updated `observation` immediately—no need to call `observe_battle()` separately between steps.
5. As soon as `in_battle` becomes false, call `get_session_summary()` and report the concise result back to the user/parent agent.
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
            "execution; stops cleanly if the battle ends, turn advances, or a step becomes illegal. "
            "Each item in `steps` is an object: {\"action_id\": \"...\", \"target_id\": null or \"...\", \"reasoning\": \"...\"}."
        ),
    )
    def execute_turn_plan(
        steps: List[Dict[str, Any]],
        reasoning: str = "",
        compact: bool = True,
    ) -> Dict[str, Any]:
        return svc.execute_turn_plan(steps=steps, reasoning=reasoning, compact=compact)

    @server.tool(
        name="observe_world",
        description=(
            "Observe the current live game phase across battle, pre-battle briefing (battle_info), "
            "treasure card selection (card_select), quest map routes (quest_map / quest_map_fork), "
            "and battle result (overkill/treasure feedback)."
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
            "Execute a non-battle dungeon action: 'start_battle' (with optional party_ops), "
            "'advance_map' (with branch_type for single-path or user-chosen fork), "
            "'pick_card' (with pick_index), 'apply_party_ops' ([[1, bonus_idx, '1'|'0'], [2, slot_idx, card_id]]), "
            "or 'set_auto_result'."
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
        )

    @server.tool(
        name="post_hud_message",
        description=(
            "Push live play-by-play commentary, post-battle reflection, or clickable fork choices "
            "into the standalone translucent MCP Overlay HUD window (`python -m core.mcp_overlay_ui`)."
        ),
    )
    def post_hud_message(
        text: str,
        kind: str = "commentary",
        title: str = "",
        fork_options: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        return svc.post_hud_message(text=text, kind=kind, title=title, fork_options=fork_options)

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
