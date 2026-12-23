# AutoRPG-Agent

面向单机 RPG 玩家的极客向开源 **AI 自动战斗框架**（“智能托管版的 Cheat Engine”）。

玩家负责剧情体验与战略决策；进入战斗后，一键移交给遵守游戏规则的 AI 代打——告别枯燥刷怪，同时保留 Boss 战的机制博弈与演出张力。

---

## 核心特性

* **三层彻底解耦架构**：游戏适配层（Adapter） ↔ 强类型统一协议（Pydantic `BattleState` / `ActionCommand` / `ActionPlan`） ↔ 决策引擎（路由 / 校验重试 / 兜底 / 熔断）。
* **RPG Maker MV / MZ 通用插件（开箱通吃数千款剧情向 RPG）**：
  * 1 个轻量 JS 插件（[`adapters/rpgmaker_mvz/AutoRPG_Bridge.js`](adapters/rpgmaker_mvz/AutoRPG_Bridge.js)）+ 一键安全安装/卸载工具（自动备份 `plugins.js`）。
  * 零 OCR、零内存逆向、直接透传游戏原版中/日/英文技能与道具描述，实时捕获 `Window_BattleLog`，原生调用 `BattleManager` 执行（支持局内 `F8` 一键开关）。
* **双运行模式（BYOK API & MCP Agent 窗口）**：
  * **模式一：独立 CLI + BYOK API**（[`main.py`](main.py)）：兼容 OpenAI / DeepSeek / Gemini / Ollama，支持杂兵小模型 + Boss 强模型分层路由、**整回合连招规划（`ActionPlan`）**、紧凑 JSON（节省 80%+ Token）以及实时费用统计 / 预算上限 / 卡死熔断保护。
  * **模式二：标准 MCP Server**（[`mcp_server.py`](mcp_server.py)）：直接接入 Antigravity / Claude Desktop / Cursor / Claude Code 等 Agent 窗口，配合“短命子代理单场接管”直接使用现有订阅额度，免配 API Key（详见 [`MCP_GUIDE.md`](MCP_GUIDE.md)）。
* **通用知识层（`core/knowledge.py`）**：支持本地静态图鉴（`codex.json`）+ 本地持久化缓存 + 可选 Boss 战开局一次性 MediaWiki 查询。
* **内置多类型参考适配器**：
  * `rpgmaker`：通用 RPG Maker MV/MZ 引擎桥接插件
  * `bridge`：通用 JSON 文件桥接（任何 Unity / Godot / 自定义 Mod 零胶水接入）
  * `mock_rpg`：类《兰斯10》机制纯文本回合制模拟器（共享 HP / AP / Combo / 壁障 / 蓄力大招）
  * `dcss`：开源真机地牢 RPG（Dungeon Crawl Stone Soup PTY + 药水/卷轴/魔杖全接入示范）

---

## 快速开始

### 1. 安装依赖

```bash
git clone https://github.com/sh11na-dev/auto-rpg-agent.git
cd auto-rpg-agent
pip install -e ".[dev]"
# 若需在 Windows 上使用全局热键或视觉/内存扩展：
# pip install -e ".[windows]"
```

### 2. 配置模型 API（模式一：BYOK）

复制并编辑配置文件：

```bash
cp config.example.yaml config.yaml
```

以 DeepSeek 为例，在 `config.yaml` 中设置 `base_url: "https://api.deepseek.com"`、`fast_model: "deepseek-chat"`、`smart_model: "deepseek-reasoner"`，并导出 `DEEPSEEK_API_KEY`（或对应 `OPENAI_API_KEY`）。

### 3. 30 秒接入任意 RPG Maker MV / MZ 游戏

```bash
# 1) 一键安全安装插件（自动识别 MV/MZ 并备份 plugins.js）
python3 -m adapters.rpgmaker_mvz.installer install "/path/to/你的RPGMaker游戏根目录"

# 2) 启动 AI 托管监听
python3 main.py --adapter rpgmaker --game-dir "/path/to/你的RPGMaker游戏根目录"

# 3) 打开游戏进入战斗，按 F8 开启/暂停 AI 托管！
# 卸载还原：
python3 -m adapters.rpgmaker_mvz.installer uninstall "/path/to/你的RPGMaker游戏根目录"
```

### 4. 脱离游戏快速体验 & 跑测试

```bash
# 运行内置类兰斯10 Mock 魔人战
python3 main.py --adapter mock_rpg --boss

# 运行完整测试套件（含 Node.js RPG Maker 端到端测试与 MCP Stdio 握手测试）
pytest -v
```

### 5. MCP 模式接入 Agent 窗口（模式二：免 API Key）

参见 [`MCP_GUIDE.md`](MCP_GUIDE.md)，一键接入支持 MCP 的 Agent 客户端。

---

## 目录结构

```text
auto-rpg-agent/
├── SPEC.md                 # 项目架构与协议设计文档
├── MCP_GUIDE.md            # MCP Agent 窗口与短命子代理接入指南
├── core/
│   ├── protocol.py         # BattleState / ActionCommand / ActionPlan / 状态 Diff
│   ├── config.py           # YAML & 环境变量配置加载
│   ├── usage.py            # 实时 Token / 费用统计与会话预算熔断
│   ├── knowledge.py        # 静态图鉴 / 缓存 / 可选 MediaWiki 查询
│   ├── llm_client.py       # OpenAI 兼容客户端（Structured Outputs / JSON / Vision）
│   ├── router.py           # 杂兵/Boss 分层路由与兜底策略
│   ├── engine.py           # 主循环（Observe -> 熔断 -> Enrich -> Plan/Think -> Retry -> Act）
│   └── mcp_service.py      # 面向 MCP / 短命子代理的战斗会话服务
├── adapters/
│   ├── base.py             # BaseAdapter 抽象基类
│   ├── bridge/             # 通用 JSON 文件桥接适配器
│   ├── rpgmaker_mvz/       # 通用 RPG Maker MV/MZ 插件与安全安装器
│   ├── mock_rpg/           # 类兰斯10机制纯文本模拟器
│   └── dcss/               # 开源真机地牢 RPG（DCSS）示范适配器
├── tests/                  # 单元测试与端到端集成测试
├── main.py                 # CLI 主入口
├── mcp_server.py           # MCP Server 入口
└── pyproject.toml
```
