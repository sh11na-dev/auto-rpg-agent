# AutoRPG-Agent 项目设计文档（SPEC）

## 1. 项目定位与愿景

**AutoRPG-Agent** 是一个面向单机 RPG 玩家的极客向开源 AI 自动战斗框架（定位为“智能托管版的 Cheat Engine”）。

* **核心痛点：** 许多剧情向/轻度玩家不想在繁琐的战斗机制上耗费精力，但使用传统修改器（锁血、一刀秒）会严重破坏 Boss 战的演出张力与沉浸感。
* **解决方案：** 玩家负责剧情体验与战略选择；进入战斗后，通过全局热键一键移交给遵守游戏规则的 AI 代打（静音工具人模式）。
* **架构哲学：** 将“具体游戏的数据读取/操作”与“通用的 AI 战术决策”彻底解耦。用户自带 API Key（BYOK），社区只需为不同游戏编写极薄的适配插件（Adapter）即可实现跨游戏复用。

---

## 2. 系统架构（三层解耦）

### 2.1 游戏适配层（Adapter Layer）

针对具体单机游戏（无强反作弊）编写的轻量级插件，负责打通游戏本体与核心框架。框架**不绑定单一的状态采集技术**，而是按目标游戏生态分档支持：

* **Tier 1（推荐生态标准）— Mod 导出“人造实时日志”（JSON / Local Bridge）：** 针对 Unity（BepInEx/MelonLoader）、RPG Maker、Godot、CRPG 等可挂轻量 Mod 的游戏，在游戏内直接序列化战斗快照与可用动作到 `state.json` 或本地 HTTP 接口，配合框架内置 `BridgeAdapter` 实现零 Python 胶水代码接入。
* **Tier 2 — 原生日志 + 轻量状态信号：** 对支持落盘战斗日志的游戏，`tail -f` 解析事件流，辅以轻量画面/状态标志判断可操作时机。
* **Tier 3 — 混合观测（固定 ROI 视觉 / 极简内存 + 静态词典 `codex.json`）：** 针对无原生日志、无 Mod 框架的自研引擎游戏（如《兰斯10》），静态技能/角色/敌人描述通过本地 `codex.json` 查表注入，战斗中只采集最少动态信息（HP/AP/回合/Combo/技能亮灰与剩余次数），按需附带局部截图走多模态 LLM。
* **Tier 4 — 纯视觉多模态（VLM 兜底）：** 零逆向快速尝鲜或冷门回合制 RPG 通用兜底。
* **动作执行（Act）：** 将核心层下发的标准化动作指令，映射为具体的键鼠点击/快捷键操作（如 `pyautogui` / `pydirectinput` / `ctypes`）或直接回写给 Bridge Mod。
* **状态检测与数据采集解耦：** 允许 `is_in_battle()`（判断是否轮到玩家操作）与 `read_state()`（采集战斗数据）采用不同手段实现（例如 2ms 像素模板匹配“回合结束”按钮 + 读文件/内存/ROI 采集数据）。

### 2.2 统一状态协议层（Protocol Layer）

使用 `Pydantic` 定义强类型的标准数据结构，作为 Adapter 与决策层之间的唯一契约。

* **结构化主干：** 抽象所有回合制/卡牌/战棋 RPG 的共性字段（敌我血量、护盾、AP/SP/MP、Combo/倍率、Buff/Debuff、可用技能与剩余次数/冷却）。
* **事件流一等公民（`recent_events`）：** 既支持游戏原生/Mod 战斗日志直接注入，也支持由 `Engine` 层自动对比前后两帧 `BattleState` 的 Diff 生成“伪战斗日志”（如伤害变化、新增/消失的状态），帮助 LLM 理解 Boss 隐藏机制与行动轴。
* **半结构化逃生口与静态知识注入：** 保留 `description`、`extra_context` 与 `game_rules` 文本字段；Adapter 可自带静态 `codex.json` 查表补全原版技能描述，避免运行时逆向读取字符串。
* **可选多模态快照（`screenshot_b64`）：** 默认为空（纯文本模式零视觉 Token 消耗）；在遇到复杂 UI/站位/大量细小状态图标时可按需附带截图无缝走多模态推理。

### 2.3 决策与路由层（Decision Layer）

* **LLM 客户端：** 基于 OpenAI 兼容协议（支持 Gemini、DeepSeek、OpenAI 及本地 Ollama），强制使用 **Structured Outputs / JSON Mode** 约束模型输出合法的动作指令，并原生兼容附带 `screenshot_b64` 的多模态消息。
* **分层路由（Routing）：**
  * **杂兵战（Fast Path，默认走极速小模型）：** 默认使用低延迟、低成本的轻量小模型（`fast_model`，如 Gemini Flash / DeepSeek / GPT-4o-mini），保证开箱即用的跨游戏泛化能力；本地启发式规则保留作为无 Key 演示、异常安全兜底以及后续按需开启的降本优化开关（`use_fast_llm_for_normal: false`）。
  * **精英/Boss 战（Smart Path）：** 路由至高智商推理模型（`smart_model`），结合完整技能文本、静态词典、历史事件流与可选画面快照进行深度战术规划。

---

## 3. 项目目录结构

```text
auto-rpg-agent/
├── SPEC.md               # 项目设计文档与协议基准
├── core/
│   ├── protocol.py       # Pydantic 定义的标准 BattleState、ActionCommand、ActionPlan 与状态 Diff
│   ├── config.py         # YAML + 环境变量配置加载与校验
│   ├── usage.py          # 实时 Token / 费用统计与会话预算熔断
│   ├── knowledge.py      # 静态词典(codex.json)查表、本地持久化缓存与可选 Boss Wiki 查询
│   ├── llm_client.py     # 兼容 OpenAI 格式的客户端、紧凑 JSON、Turn Plan 与多模态/JSON 强约束
│   ├── router.py         # 战斗难度判断、本地启发式规则与 Fast/Smart 模型路由
│   ├── engine.py         # 主循环：Observe -> 熔断校验 -> Diff/Enrich -> Plan/Think -> Retry -> Act
│   ├── automation.py     # 通用插件扩展点：AdapterToggleSpec 与 BaseWorldAutomation（战外流程解耦）
│   ├── overlay_ui.py     # 单屏置顶半透明浮窗（按 adapter.get_automation_toggles() 动态渲染插件开关）
│   └── mcp_service.py    # 面向 Agent 窗口与短命子代理的无状态友好战斗会话服务（默认禁用战外写操作）
├── adapters/
│   ├── base.py           # BaseAdapter 抽象基类（含可选 get_automation_toggles / create_world_automation）
│   ├── bridge/           # 通用 JSON 文件桥接适配器（“人造日志” Mod 标准接入）
│   ├── rpgmaker_mvz/     # 通用 RPG Maker MV/MZ 插件（1 个 JS 插件通吃数千款剧情向 RPG）
│   ├── mock_rpg/         # 类兰斯10机制的纯文本模拟战斗插件（Phase 1 脱离游戏验证）
│   ├── dcss/             # 开源真机示范插件（DCSS PTY + 药水/卷轴/魔杖 + 静态词典）
│   └── rance10/          # 《兰斯 10》深度自包含插件（原生 HLL DLL + AIN 字节码 Hook + world_automation.py）
├── tests/                # 单元测试与端到端闭环验证
├── config.example.yaml   # 配置模板（API Key、Base URL、路由模型、预算熔断、全局热键）
├── main.py               # 模式一：独立 CLI + BYOK API + 全局热键（F8）托管入口
├── mcp_server.py         # 模式二：标准 MCP Server 入口（--allow-world-actions 显式授权战外写入）
├── MCP_GUIDE.md          # MCP 客户端配置与短命子代理单场托管指南
└── pyproject.toml        # 依赖管理
```

### 3.1 分层能力边界（Core vs 深度游戏插件）

为防止特定游戏的战外机制污染通用核心，框架采用三层能力边界：

* **L0（`core/` 通用战斗闭环）：** 所有游戏默认只包含战斗内 `Observe -> Think -> Act`、战后复盘与跨场战术记忆，不硬编码任何特定游戏的抽卡、编队或地图逻辑。
* **L1（只读战外顾问，默认开启）：** 插件可在战外输出只读建议（如宝箱选卡推荐、编队/部队加成建议）到浮窗，不自动点击。
* **L2（插件自包含的 Opt-in 养成/线性推图自动化）：** 对战斗与构筑强耦合的深度插件（如 `adapters/rance10/world_automation.py`），通过 `BaseWorldAutomation` 与 `AdapterToggleSpec` 独立实现**默认关闭、按需勾选**的辅助能力（宝箱自动选卡、自动应用部队加成/补齐空位、线性迷宫自动推进、已读总结跳过）；所有写操作统一受 `F8` 暂停与会话预算熔断约束，且**遇到分岔路口或剧情抉择一律停止交还玩家**。

---

## 4. 核心接口与数据结构定义

### 4.1 标准协议（`core/protocol.py`）

```python
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Literal, Optional


class Entity(BaseModel):
    id: str
    name: str
    side: Literal["ally", "enemy"]
    hp: int
    max_hp: int
    shield: int = 0
    buffs: List[str] = Field(default_factory=list)
    intent: Optional[str] = None    # 敌方下回合意图或蓄力提示（如有）
    extra: Dict[str, Any] = Field(default_factory=dict)


class AvailableAction(BaseModel):
    action_id: str                  # 唯一标识，供 LLM 选定后回传
    name: str
    category: str = "other"         # "attack" | "magic" | "heal" | "support" | "debuff" | "end_turn" | "other"
    cost: Dict[str, int] = Field(default_factory=dict)  # 如 {"AP": 2}
    remaining_uses: Optional[int] = None                # 技能剩余使用次数（如兰斯10回数）
    usable: bool = True             # 当前是否可用（False 时仅作参考，不可被选中）
    description: str                # 游戏原版技能描述或静态词典注入文本
    valid_targets: List[str] = Field(default_factory=list)  # 合法目标的 Entity.id；群体/自身/结束回合可为空
    extra: Dict[str, Any] = Field(default_factory=dict)


class BattleState(BaseModel):
    battle_id: str = "default"
    turn: int
    is_boss_battle: bool = False
    resources: Dict[str, int] = Field(default_factory=dict)  # 如 {"AP": 5, "max_AP": 8, "combo": 2}
    allies: List[Entity]
    enemies: List[Entity]
    available_actions: List[AvailableAction]
    recent_events: List[str] = Field(default_factory=list)   # 近期战斗日志（原生日志或 Engine 自动 Diff 合成）
    extra_context: str = ""         # 游戏特有机制说明、支援栏或本场特殊规则
    screenshot_b64: Optional[str] = None  # 可选 Base64 PNG/JPEG 局部或整屏截图（用于多模态兜底）
    screenshot_mime: str = "image/png"


class ActionCommand(BaseModel):
    reasoning: str                  # 简短战术思考（仅用于终端日志调试）
    action_id: str                  # 必须匹配当前 usable=True 的 available_actions 中的某一项
    target_id: Optional[str] = None # 若该动作定义了 valid_targets，则必须匹配其中一项
```

### 4.2 适配器基类（`adapters/base.py`）

```python
from abc import ABC, abstractmethod
from core.protocol import ActionCommand, BattleState


class BaseAdapter(ABC):
    name: str = "base"

    @abstractmethod
    def attach(self) -> bool:
        """挂载到目标游戏进程、窗口或桥接文件"""
        pass

    @abstractmethod
    def is_in_battle(self) -> bool:
        """判断当前是否处于可操作的战斗回合（非战斗/动画演出期间返回 False）"""
        pass

    @abstractmethod
    def read_state(self) -> BattleState:
        """读取当前战斗状态并转换为标准协议"""
        pass

    @abstractmethod
    def execute(self, cmd: ActionCommand) -> bool:
        """将标准动作指令翻译为游戏内的实际操作（键鼠/快捷键/桥接指令）"""
        pass

    def get_game_rules(self) -> str:
        """可选：返回目标游戏的通用战斗规则提示词（注入 System Prompt）"""
        return ""

    def get_fallback_action(self, state: BattleState) -> Optional[ActionCommand]:
        """可选：当决策全部失败时，提供适配器自定义的安全兜底指令"""
        return None
```

---

## 5. 运行流与交互设计

1. **静默后台运行：** 用户在终端启动 `python main.py --adapter mock_rpg`（或 `--adapter rance10`），程序挂载目标并进入待机或自动运行状态。
2. **热键接管：** 玩家进入战斗后按下全局热键（默认 `F8`）开启托管；再次按下 `F8` 立即交还控制权（在无图形/非特权环境下支持 `--auto` 直接运行或终端回车切换）。
3. **主循环（Engine Loop）：**
   * 轮询 `adapter.is_in_battle()`，未在可操作状态时休眠（不消耗 Token）。
   * 调用 `adapter.read_state()` 获取快照；对比上一帧快照自动补齐状态变化事件到 `recent_events`。
   * 经 `router` 判断走本地启发式规则（Fast Path）还是 LLM（Fast/Smart Model），拿到 `ActionCommand`。
   * 严格校验 `action_id` 存在且 `usable=True`、且 `target_id` 符合 `valid_targets`；若 LLM 输出非法指令，将具体错误原因回传并触发自动纠错重试（最多 2 次），仍失败则降级执行安全兜底动作（优先默认普通攻击/0AP 安全技/结束回合）。
   * 调用 `adapter.execute(cmd)` 执行操作，记录执行日志，等待动画间隔后进入下一轮循环。

---

## 6. MVP 迭代路线图

* **Phase 1：核心闭环与 Mock 验证（当前目标）**
  * 搭建项目目录，完成 `protocol.py`、`config.py`、`llm_client.py`、`router.py`、`engine.py` 和 `main.py`。
  * 编写 `adapters/mock_rpg`（模拟《兰斯10》风格的共享总 HP、AP、Combo 连击倍率、壁障、异常状态、技能次数与魔人蓄力意图）及 `codex.json` 静态词典示例。
  * 编写通用 `adapters/bridge`（文件 JSON 桥接协议），为 Mod 生态预留标准接口。
  * 跑通 `Observe -> Diff -> Think -> Validate/Retry -> Act` 全链路，通过自动化测试验证 JSON 强约束输出、非法指令纠错重试、降级兜底与分层路由。

* **Phase 2：《兰斯10》首个真实插件（分阶段务实落地）**
  * **Phase 2a（快速真机跑通）：** 采用 **固定窗口 ROI 截屏 + 轻量数字/亮灰检测（或 VLM 混合）+ 静态技能词典 `codex.json`**，配合模板匹配「回合结束」按钮与固定坐标点击，不碰内存、同时兼容日版/汉化版，最快速度在真机验证 AI 对 AP 分配、Combo 顺序、破盾与魔人蓄力的战术决策力。
  * **Phase 2b（可选进阶提速）：** 基于 `alice-tools` 分析 `Rance10.ain` 战斗结构体，按需将观测层平滑升级为 **`.ain` Hook 导出 `state.json`（Bridge 模式）** 或 **轻量 `pymem` 内存读取**，上层决策引擎零改动。

* **Phase 3：体验优化与社区化**
  * 完善全局热键与终端 TUI 日志面板（基于 `rich`）。
  * 补充真实游戏 Adapter 脚手架与《如何为新游戏编写 Adapter（Bridge / 混合视觉 / 内存三路线）》贡献指南。
