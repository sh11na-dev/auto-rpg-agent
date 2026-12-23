"""CLI entry point for AutoRPG-Agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from adapters.base import BaseAdapter
from adapters.bridge import FileBridgeAdapter
from adapters.mock_rpg import MockRPGAdapter
from core.config import AppConfig, load_config
from core.console_server import start_console_server
from core.engine import BattleEngine, BattleReview, StepResult
from core.llm_client import OpenAICompatibleLLMClient
from core.memory import TacticalMemory
from core.protocol import BattleState
from core.router import DecisionRouter

console = Console()


def build_adapter(args: argparse.Namespace) -> BaseAdapter:
    if args.adapter == "mock_rpg":
        return MockRPGAdapter(boss_battle=args.boss)
    if args.adapter == "bridge":
        return FileBridgeAdapter(bridge_dir=args.bridge_dir)
    if args.adapter == "rpgmaker":
        from adapters.rpgmaker_mvz import RPGMakerBridgeAdapter

        return RPGMakerBridgeAdapter(
            game_dir=args.game_dir,
            bridge_dir=None if args.game_dir else args.bridge_dir,
        )
    if args.adapter == "rance10":
        from adapters.rance10 import Rance10BridgeAdapter

        return Rance10BridgeAdapter(
            game_dir=args.game_dir,
            bridge_dir=None if args.game_dir else args.bridge_dir,
        )
    if args.adapter == "dcss":
        from adapters.dcss import DCSSAdapter

        return DCSSAdapter(seed=args.dcss_seed)
    raise ValueError(f"Unsupported adapter: {args.adapter}")


def render_review(review: BattleReview) -> None:
    """Display the optional post-battle tactical review in the terminal."""
    cost_part = f" | Cost: ${review.cost_usd:.4f}" if review.cost_usd > 0 else ""
    body = review.summary_text
    if review.battle_result:
        br = review.battle_result
        box_s = "是" if br.get("got_treasure") else "否"
        body = (
            f"[dim]实测结算: 超杀 {br.get('overkill_pct', 0)}% | 宝箱率 {br.get('treasure_pct', 0)}% | 掉箱: {box_s}[/]\n"
            + body
        )
    if review.learned_lesson:
        body += f"\n[bold yellow]🧠 已写入经验本:[/] {review.learned_lesson}"
    console.print(
        Panel(
            body,
            title=f"战后复盘评价 · {review.battle_id} ({review.turns} 回合 / {review.steps} 步{cost_part})",
            border_style="magenta",
        )
    )


def render_card_advice(advice: dict) -> None:
    """Display post-battle treasure card recommendation or auto-pick result in the terminal."""
    mode = "已自动选卡" if advice.get("auto_picked") else "只读建议（待玩家点击）"
    cands = " | ".join(
        f"[{c['index'] + 1}] {c['name']}({c['rare_type']}/{c['get_state']})"
        for c in (advice.get("candidates") or [])
    )
    console.print(
        Panel(
            f"[bold yellow]推荐:[/] [{int(advice['recommended_index']) + 1}] {advice['recommended_name']} ({mode})\n"
            f"[dim]候选: {cands}[/]\n"
            f"[bold cyan]理由:[/] {advice.get('reasoning', '')}",
            title="战后宝箱选卡顾问",
            border_style="yellow",
        )
    )


def render_map_alert(alert: dict) -> None:
    """Display a prominent route-choice request when encountering a map fork."""
    opts = " | ".join(f"[{i + 1}] {o}" for i, o in enumerate(alert.get("options") or []))
    loc = " · ".join(x for x in (alert.get("quest_name"), alert.get("place_name")) if x)
    console.print(
        Panel(
            f"[bold yellow]遇到岔路，请求玩家在游戏内选路！[/] ({loc or '副本探索'})\n"
            f"[bold cyan]可选路线:[/] {opts}",
            title="🧭 请求选路",
            border_style="yellow",
        )
    )


def render_party_advice(advice: dict) -> None:
    """Display PartyBonus & Party Formation recommendation or applied changes."""
    mode = "已自动应用" if advice.get("applied") else "仅建议（勾选自动配队/加成生效）"
    changes = " ; ".join(
        [*(advice.get("bonus_changes") or []), *(advice.get("party_changes") or [])]
    )
    console.print(
        Panel(
            f"[bold green]方案 ({mode}):[/] {changes}\n"
            f"[bold cyan]理由:[/] {advice.get('reasoning', '')}",
            title="📋 部队加成 / 编队军师",
            border_style="green",
        )
    )


def render_step(state: BattleState, result: StepResult) -> None:
    """Display a clean battle snapshot + AI action summary in the terminal."""
    ally_summary = " | ".join(
        f"{a.name}: HP {a.hp}/{a.max_hp}"
        + (f" (+{a.shield}盾)" if a.shield else "")
        + (f" [{', '.join(a.buffs)}]" if a.buffs else "")
        for a in state.allies
    )

    table = Table(show_header=True, header_style="bold cyan", expand=True)
    table.add_column("敌方单位", style="bold")
    table.add_column("HP / 护盾", justify="right")
    table.add_column("状态", style="yellow")
    table.add_column("意图", style="magenta")

    for enemy in state.enemies:
        hp_text = f"{enemy.hp}/{enemy.max_hp}" + (f" (+{enemy.shield}盾)" if enemy.shield else "")
        status_text = ", ".join(enemy.buffs) if enemy.buffs else "-"
        table.add_row(enemy.name, hp_text, status_text, enemy.intent or "-")

    res_text = " ".join(f"{k}={v}" for k, v in state.resources.items())
    route_tag = f"{result.route}" + (f" ({result.model})" if result.model else "")
    flags = []
    if result.from_plan_queue:
        flags.append("PLAN-REUSE 0-tok")
    if result.retries_used:
        flags.append(f"retries={result.retries_used}")
    if result.used_fallback:
        flags.append("FALLBACK")
    if result.usage is not None:
        flags.append(f"{result.usage.total_tokens:,} tok / ${result.cost_usd:.4f}")
    flag_str = f" [{' | '.join(flags)}]" if flags else ""

    action = state.get_action(result.command.action_id)
    action_name = action.name if action else result.command.action_id
    target_part = f" -> {result.command.target_id}" if result.command.target_id else ""

    console.rule(
        f"[bold green]Turn {result.turn}[/] | {res_text} | Route: [bold blue]{route_tag}[/]{flag_str}"
    )
    console.print(f"[bold]我方:[/] {ally_summary}")
    console.print(table)
    console.print(
        Panel(
            f"[bold yellow]决策动作:[/] {action_name} (`{result.command.action_id}`){target_part}\n"
            f"[bold cyan]战术思考:[/] {result.command.reasoning}",
            title="AutoRPG-Agent Action",
            border_style="green" if not result.used_fallback else "red",
        )
    )


def register_hotkey(engine: BattleEngine, hotkey: str) -> bool:
    """Optionally bind a global hotkey (e.g., F8) to pause/resume takeover."""
    try:
        import keyboard  # type: ignore[import-not-found]
    except ImportError:
        console.print(
            "[yellow]未安装 `keyboard`（可选 Windows/桌面依赖），将跳过全局热键并直接运行。[/]"
        )
        return False

    def _on_toggle() -> None:
        paused = engine.toggle_pause()
        status = "已暂停托管（玩家接管）" if paused else "已开启 AI 托管"
        console.print(f"[bold magenta][Hotkey {hotkey.upper()}][/] {status}")

    try:
        keyboard.add_hotkey(hotkey, _on_toggle)
        return True
    except Exception as err:
        console.print(f"[yellow]全局热键注册失败（{err}），将直接运行。[/]")
        return False


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AutoRPG-Agent: AI auto-battle framework")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--adapter",
        choices=["mock_rpg", "bridge", "rpgmaker", "rance10", "dcss"],
        default="mock_rpg",
        help="Target game adapter",
    )
    parser.add_argument(
        "--boss",
        action="store_true",
        help="Run mock_rpg in Boss (Fiend) battle mode",
    )
    parser.add_argument(
        "--bridge-dir",
        default="./bridge_io",
        help="Directory for FileBridgeAdapter / RPGMaker / Rance10 state.json & command.json",
    )
    parser.add_argument(
        "--game-dir",
        default=None,
        help="Root directory of an RPG Maker MV/MZ or Rance 10 game (auto-resolves .autorpg_bridge)",
    )
    parser.add_argument(
        "--dcss-seed",
        type=int,
        default=42,
        help="Dungeon RNG seed for DCSS adapter",
    )
    parser.add_argument(
        "--dcss-battles",
        type=int,
        default=3,
        help="Number of live dungeon encounters to auto-battle in DCSS mode",
    )
    parser.add_argument(
        "--strategy",
        choices=["auto", "heuristic", "fast_llm", "smart_llm"],
        default=None,
        help="Override routing.strategy from config.yaml",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=None,
        help="Override engine.action_delay_seconds",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=40,
        help="Maximum actions to execute before exiting (0 for unlimited)",
    )
    parser.add_argument(
        "--hotkey",
        action="store_true",
        help="Enable global hotkey toggle (requires keyboard package)",
    )
    parser.add_argument(
        "--start-paused",
        action="store_true",
        help="Start in standby mode until toggled on by hotkey or console",
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Launch always-on-top translucent desktop corner overlay (best for single-monitor play)",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=None,
        help="Overlay translucency 0.35..1.0 (default: 0.86)",
    )
    parser.add_argument(
        "--console",
        action="store_true",
        help="Launch local interactive web tactical console (for dual-monitor / browser use)",
    )
    parser.add_argument(
        "--console-port",
        type=int,
        default=None,
        help="Port for the interactive web console (default: 8780)",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Enable automatic AI post-battle tactical review after each battle",
    )
    parser.add_argument(
        "--auto-pick-card",
        action="store_true",
        help="Allow AI to auto-click post-battle treasure card selection (off by default: read-only advice)",
    )
    return parser.parse_args(argv)


def cli(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config)
    config: AppConfig = load_config(cfg_path) if cfg_path.exists() else AppConfig()

    if args.strategy is not None:
        config.routing.strategy = args.strategy
    if args.delay is not None:
        config.engine.action_delay_seconds = max(0.0, args.delay)
    if args.review:
        config.engine.enable_post_battle_review = True
    if args.auto_pick_card:
        config.engine.enable_auto_pick_card = True
    if args.overlay:
        config.runtime.enable_overlay = True
    if args.overlay_alpha is not None:
        config.runtime.overlay_alpha = max(0.35, min(1.0, args.overlay_alpha))
    if args.console:
        config.runtime.enable_console = True
    if args.console_port is not None:
        config.runtime.console_port = args.console_port

    adapter = build_adapter(args)
    if not adapter.attach():
        console.print(f"[bold red]适配器 `{adapter.name}` 挂载失败。[/]")
        return 1

    llm_client = OpenAICompatibleLLMClient(config.llm)
    router = DecisionRouter(
        routing_config=config.routing,
        fast_model=config.llm.fast_model,
        smart_model=config.llm.smart_model,
        llm_client=llm_client,
        allow_heuristic_fallback=True,
    )
    tactical_memory = None
    if config.engine.enable_tactical_memory and adapter.name != "mock_rpg":
        mem_path = Path(config.engine.tactical_memory_dir) / f"{adapter.name}_lessons.json"
        tactical_memory = TacticalMemory(
            path=mem_path,
            adapter_name=adapter.name,
            max_global_lessons=config.engine.max_global_lessons,
            max_enemy_lessons=config.engine.max_enemy_lessons,
        )

    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=config.engine,
        llm_client=llm_client,
        knowledge_config=config.knowledge,
        tactical_memory=tactical_memory,
        on_step=render_step,
        on_review=render_review,
        on_card_advice=render_card_advice,
        on_map_alert=render_map_alert,
        on_party_advice=render_party_advice,
    )

    console_server = None
    console_url = None
    if config.runtime.enable_console:
        console_server, _console_thread, console_url = start_console_server(
            engine=engine, port=config.runtime.console_port
        )

    if args.start_paused:
        engine.set_paused(True)
    if args.hotkey:
        hotkey_ok = register_hotkey(engine, config.runtime.hotkey)
        if hotkey_ok and args.start_paused:
            console.print(
                f"[bold cyan]待机中：按下 {config.runtime.hotkey.upper()} 开启 AI 托管（Ctrl+C 退出）。[/]"
            )

    extra_lines = []
    if config.runtime.enable_overlay:
        extra_lines.append(f"桌面置顶悬浮窗: [bold green]已开启 (alpha={config.runtime.overlay_alpha:.2f})[/]")
    if console_url:
        extra_lines.append(f"网页控制台: [bold green]{console_url}[/]")
    extra_block = ("\n" + " | ".join(extra_lines)) if extra_lines else ""
    console.print(
        Panel(
            f"Adapter: [bold]{adapter.name}[/] | Strategy: [bold]{config.routing.strategy}[/] | "
            f"LLM Configured: [bold]{llm_client.is_configured()}[/] | "
            f"Post-Battle Review: [bold]{config.engine.enable_post_battle_review}[/]{extra_block}",
            title="AutoRPG-Agent 启动",
            border_style="cyan",
        )
    )

    max_steps = None if args.max_steps <= 0 else args.max_steps
    wait_when_idle = args.adapter in ("bridge", "rpgmaker", "rance10") or args.start_paused
    results: list[StepResult] = []

    try:
        if args.adapter == "dcss":
            from adapters.dcss import DCSSAdapter

            assert isinstance(adapter, DCSSAdapter)
            remaining_steps = max_steps
            for encounter_idx in range(1, args.dcss_battles + 1):
                if not adapter.is_alive():
                    break
                if remaining_steps is not None and remaining_steps <= 0:
                    break
                console.print(
                    f"[bold cyan][探索阶段 #{encounter_idx}][/] 自动休整并探索地牢，寻找下一批敌人..."
                )
                found = adapter.advance_to_next_battle()
                if not found:
                    break
                console.print(
                    f"[bold yellow][遭遇战斗 #{encounter_idx}][/] 检测到敌方单位，AI 接管战斗！"
                )
                battle_results = engine.run_loop(
                    max_steps=remaining_steps,
                    wait_when_idle=False,
                )
                results.extend(battle_results)
                if remaining_steps is not None:
                    remaining_steps -= len(battle_results)
                if engine.halt_reason:
                    break

            snap = adapter.get_last_snapshot()
            status_color = "green" if adapter.is_alive() else "red"
            halt_line = f"\n[bold red]熔断暂停原因:[/] {engine.halt_reason}" if engine.halt_reason else ""
            console.print(
                Panel(
                    f"生存状态: [bold {status_color}]{'存活' if adapter.is_alive() else '阵亡'}[/] | "
                    f"地点: {snap.place} | 等级: XL {snap.xl} ({snap.next_xp_pct}%) | "
                    f"HP: {snap.hp}/{snap.max_hp} | 虔诚度: {snap.piety_stars}★\n"
                    f"完成遭遇战: {adapter.battles_completed} 场 | 累计击杀: {adapter.total_kills} | "
                    f"AI 决策步数: {len(results)}\n"
                    f"[cyan]{engine.usage_tracker.format_summary()}[/]{halt_line}",
                    title="DCSS 实机托管结算",
                    border_style=status_color,
                )
            )
            return 0 if adapter.is_alive() else 2

        if config.runtime.enable_overlay:
            import threading
            from core.overlay_ui import TacticalOverlayWindow

            worker_results: list[StepResult] = []
            worker_error: list[BaseException] = []

            def _run_engine() -> None:
                try:
                    worker_results.extend(
                        engine.run_loop(max_steps=max_steps, wait_when_idle=wait_when_idle)
                    )
                except BaseException as err:  # noqa: BLE001
                    worker_error.append(err)
                    engine.halt_reason = f"后台引擎异常退出: {err}"

            worker = threading.Thread(target=_run_engine, daemon=True)
            worker.start()
            overlay = TacticalOverlayWindow(engine=engine, alpha=config.runtime.overlay_alpha)
            overlay.run()
            engine.stop()
            worker.join(timeout=2.0)
            if worker_error:
                raise worker_error[0]
            results = worker_results
        else:
            results = engine.run_loop(max_steps=max_steps, wait_when_idle=wait_when_idle)
    except KeyboardInterrupt:
        console.print("\n[yellow]收到中断信号，已安全退出托管。[/]")
        return 0
    finally:
        if console_server is not None:
            console_server.shutdown()
        close_fn = getattr(adapter, "close", None)
        if callable(close_fn):
            close_fn()

    halt_line = f"\n[bold red]熔断暂停原因:[/] {engine.halt_reason}" if engine.halt_reason else ""

    if isinstance(adapter, MockRPGAdapter):
        color = "green" if adapter.outcome == "victory" else "red"
        console.print(
            Panel(
                f"战果: [bold {color}]{adapter.outcome.upper()}[/] | "
                f"总步数: {len(results)} | 回合数: {adapter.turn} | "
                f"剩余我方 HP: {adapter.party_hp}/{adapter.party_max_hp}\n"
                f"[cyan]{engine.usage_tracker.format_summary()}[/]{halt_line}",
                title="Mock 战斗结算",
                border_style=color,
            )
        )
        return 0 if adapter.outcome == "victory" else 2

    console.print(
        f"[green]执行完成，共执行 {len(results)} 步动作。[/] {engine.usage_tracker.format_summary()}"
    )
    if engine.halt_reason:
        console.print(f"[bold red]熔断暂停原因:[/] {engine.halt_reason}")
    return 0


if __name__ == "__main__":
    sys.exit(cli())
