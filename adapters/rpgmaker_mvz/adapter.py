"""Python adapter connecting AutoRPG-Agent to any RPG Maker MV / MZ game running AutoRPG_Bridge.js."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from adapters.bridge.adapter import FileBridgeAdapter
from adapters.rpgmaker_mvz.installer import detect_rpgmaker_layout

DEFAULT_RM_RULES = (
    "你正在接管一款 RPG Maker MV/MZ 回合制游戏。每回合依次为当前行动角色（allies 中 `is_active: true`）选择 1 个技能或道具。"
    "1) 仔细阅读技能与道具的原版描述（`description`）及作用范围标签（`[单体敌方]`/`[全体敌方]`/`[单体友方]`/`[全体友方]`）；"
    "2) 当有队友血量危险（<45%）或阵亡时，优先使用治疗/复活技能或回复药水；"
    "3) 面对多名敌人时优先使用高性价比全体技，单体技能优先集火残血或高威胁目标；"
    "4) 杂兵战注意合理节省 MP/道具，Boss 战则积极使用增益、破防和强力技能。"
)


class RPGMakerBridgeAdapter(FileBridgeAdapter):
    """Universal adapter for RPG Maker MV & MZ via AutoRPG_Bridge.js."""

    name = "rpgmaker"

    def __init__(
        self,
        game_dir: Optional[str | Path] = None,
        bridge_dir: Optional[str | Path] = None,
    ) -> None:
        if bridge_dir is not None:
            resolved_dir = Path(bridge_dir).expanduser().resolve()
        elif game_dir is not None:
            layout = detect_rpgmaker_layout(game_dir)
            resolved_dir = layout.default_bridge_dir
        else:
            resolved_dir = Path(".autorpg_bridge").resolve()

        super().__init__(bridge_dir=resolved_dir)
        self.game_dir = Path(game_dir).expanduser().resolve() if game_dir is not None else None

    def get_game_rules(self) -> str:
        dynamic_rules = super().get_game_rules()
        return dynamic_rules if dynamic_rules.strip() else DEFAULT_RM_RULES

    def supports_turn_plan(self) -> bool:
        # In standard RPG Maker MV/MZ, each actor selects 1 action in sequence, so 1 action per prompt is exact.
        return False
