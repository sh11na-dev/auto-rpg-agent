# AutoRPG-Agent MCP 接入指南（Agent 窗口 / 短命子代理免 API Key 模式）

除了独立运行 `main.py`（BYOK API Key + `F8` 热键托管），**AutoRPG-Agent** 还内置了标准 **MCP Server（`mcp_server.py`）**，可直接接入 **Antigravity、Claude Desktop、Cursor、Claude Code** 等任意支持 MCP 的 Agent 客户端，直接利用你已有的订阅额度来接管战斗。

---

## 1. 客户端 MCP 配置示例（Stdio 模式）

在你的 Agent 客户端 MCP 配置文件（如 `mcp_config.json` / `claude_desktop_config.json`）中加入：

```json
{
  "mcpServers": {
    "auto-rpg-agent": {
      "command": "python3",
      "args": [
        "/path/to/auto-rpg-agent/mcp_server.py"
      ],
      "cwd": "/path/to/auto-rpg-agent"
    }
  }
}
```

也可以在启动参数里直接预挂载目标游戏（省去对话里调 `attach_game`）：

```json
{
  "mcpServers": {
    "auto-rpg-agent": {
      "command": "python3",
      "args": [
        "/path/to/auto-rpg-agent/mcp_server.py",
        "--adapter", "mock_rpg",
        "--boss"
      ],
      "cwd": "/path/to/auto-rpg-agent"
    }
  }
}
```

---

## 2. 暴露的 6 个标准 MCP 工具

| 工具名 | 作用 |
| :--- | :--- |
| `attach_game` | 挂载目标适配器（`mock_rpg` / `bridge` / `dcss`，后续含 `rance10`），返回游戏规则与是否支持整回合规划 |
| `observe_battle` | 读取 100% 自包含的紧凑 `BattleState` JSON（敌我 HP、资源、合法动作枚举、近期日志、图鉴速查） |
| `execute_action` | 严格校验并执行单步动作，并**立刻附带返回执行后的最新 `observation`**（省去额外一次读状态调用） |
| `execute_turn_plan` | **整回合多步连招工具**（适用于《兰斯10》/`mock_rpg` 等）：一次提交本回合连招列表，每步自动用实时状态重校验，若提前击杀或某步失效自动安全中止并返回最新战况 |
| `get_session_summary` | 返回 1~2 行的极简战斗结算摘要，供短命子代理汇报给主窗口 |
| `detach_game` | 安全断开并关闭当前游戏适配器 |

---

## 3. 推荐最佳实践：「短命子代理单场接管」（防上下文膨胀）

不要在同一个主对话窗口里连续打几十场战斗（否则对话历史会越滚越大、越跑越慢）。利用 `observe_battle()` 状态完全自包含的特性，推荐让**主窗口只负责调度，每场战斗派一个全新短命子代理**：

> **给主 Agent 的一句指令模板：**
> 「接下来每进入一场新战斗，请新建一个临时子代理，让它调用 `auto-rpg-agent` MCP 工具打完这一场：先调用 `observe_battle()`；若 `supports_turn_plan=true` 则尽量每回合用一次 `execute_turn_plan` 打出完整连招；战斗结束后调用 `get_session_summary()`，只把一行战果汇报回主对话。」

这样：
* 3 回合的 Boss 战，子代理只需 **3~4 次 MCP 工具调用**即可打穿；
* 战后子代理销毁，主窗口上下文永远清爽，轻松连打几十场不掉速、不爆窗。
