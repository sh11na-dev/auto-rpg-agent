"""Rance 10 adapter built on top of FileBridgeAdapter + AutoRPG_R10.dll HLL bridge."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from adapters.bridge.adapter import FileBridgeAdapter


class Rance10BridgeAdapter(FileBridgeAdapter):
    """Connects AutoRPG-Agent to a live Rance 10 instance running AutoRPG_R10.dll."""

    name = "rance10"

    def __init__(
        self,
        game_dir: Optional[str | Path] = None,
        bridge_dir: Optional[str | Path] = None,
    ) -> None:
        if bridge_dir is not None:
            resolved_bridge = Path(bridge_dir)
        elif game_dir is not None:
            resolved_bridge = Path(game_dir) / ".autorpg_bridge"
        else:
            resolved_bridge = Path(".autorpg_bridge")
        self.game_dir = Path(game_dir) if game_dir is not None else None
        super().__init__(bridge_dir=resolved_bridge)

    def supports_turn_plan(self) -> bool:
        """Rance 10 supports multi-action AP turns, so Turn Plan batching saves significant tokens."""
        return True

    def get_game_rules(self) -> str:
        override = super().get_game_rules()
        if override:
            return override
        return (
            "当前游戏为《兰斯10》（Rance 10）回合制卡牌战斗。"
            "优先关注当前 AP/最大 AP、0费连击技能、敌方护盾/异常抗性/倒计时意图、以及全局部队等级与加成效果；"
            "合理分配输出、破盾、异常与支援，无高收益动作或 AP 不足时选择 end_turn 结束回合。"
        )
