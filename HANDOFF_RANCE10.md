# AutoRPG-Agent × 《兰斯 10》本机 Agent 移交文档（HANDOFF）

> 本文件供 **Windows 本机 Coding Agent** 直接接手阅读与执行。所有基础设施（核心框架、32 位 Windows 原生 HLL DLL、AIN v12 解析器、单屏置顶半透明浮窗、实时指令与战后复盘）已在云端开发并验证通过（`pytest` 38/38 passed），本机 Agent 只需接手完成 **本地环境安装 + `Rance10.ain` 战斗读写/执行字节码 Hook 对齐 + 真机联调**。

---

## 1. 环境与路径信息

- **项目仓库（GitHub）**：`https://github.com/sh11na-dev/auto-rpg-agent`（分支 `main`）
- **用户本机仓库目录**：`D:\myProject\auto-rpg-agent-main`（此前通过 GitHub ZIP 下载；如后续改为 `git clone`，注意本机 `git` 直连 GitHub 443 超时，需配代理）
- **用户本机《兰斯 10》目录**：`D:\Game\ALICE\Rance Series\R 10_CN\`
- **目标 AIN 文件**：`D:\Game\ALICE\Rance Series\R 10_CN\Rance10.ain`（中文版，大概率为 GBK / CP936 编码，具体子版本需运行探测脚本按 SHA-256 确认）
- **目标 LLM**：DeepSeek API（OpenAI 兼容接口，`base_url: "https://api.deepseek.com"`，`fast_model` / `smart_model`: `"deepseek-chat"`）

---

## 1.5 Git 接入与双端同步规范（本机 Agent ↔ 云端 Agent）

> **重要**：用户目前在 `D:\myProject\auto-rpg-agent-main` 是通过网页 **Download ZIP** 解压的，**目录里还没有 `.git`**；且本机终端直连 `github.com:443` 会超时（需要走系统代理或 SSH）。请**第一步**先把 Git 仓库打通，否则无法和云端同步！

### A. 打通 Git 与代理（二选一）
1. **自动读取 Windows 系统代理并配给 Git**（PowerShell）：
   ```powershell
   $proxy = (Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings').ProxyServer
   if ($proxy) {
     if ($proxy -notmatch '^https?://') { $proxy = "http://$proxy" }
     git config --global http.proxy $proxy
     git config --global https.proxy $proxy
   }
   ```
   （如用户本机已配 GitHub SSH Key，也可改用 `git@github.com:sh11na-dev/auto-rpg-agent.git`。）
2. **把现有目录原地转为正规 Git 仓库**（或重新 `git clone` 到干净目录）：
   ```powershell
   cd D:\myProject\auto-rpg-agent-main
   git init
   git remote add origin https://github.com/sh11na-dev/auto-rpg-agent.git
   git fetch origin
   git checkout -B main origin/main
   ```
   验证 `git status` 和 `git log -n 3` 正常看到云端最新提交后，再开始写代码。

### B. 双端同步与提交约定
- **每次开工前**：先 `git pull --rebase origin main`，确保拿到云端最新代码；
- **推荐工作分支**：切到 `git checkout -b feat/rance10-live-hook`（或测试稳定后直接合回 `main`）；
- **每次完成阶段性改动 / 需要云端协助审查或接力时**：
  1. 跑 `python -m pytest -v` 确认回归通过；
  2. 执行 `git add ... && git commit -m "..." && git push -u origin <当前分支>`；
  3. 把 **分支名 + commit SHA** 告诉用户，云端 Agent 只要 `git fetch && git pull` 就能无缝同步继续协助。
- **严禁提交（安全 & 版权红线）**：
  - 严禁提交含真实 API Key 的 `config.yaml`、`.env`；
  - 严禁提交《兰斯 10》游戏本体/版权文件（`Rance10.ain`、`*.bak`、`*.afa`、`*.ex`、存档文件）；
  - 严禁提交 `.autorpg_bridge/`、`bridge_io/` 运行时临时目录。

---

## 2. 已对齐的产品边界与用户偏好（请严格遵守）

1. **核心边界（Core 通用 + 兰斯 10 深度插件分层）**：
   - **`core/` 保持 100% 游戏无关**：只负责通用战斗循环、浮窗能力驱动渲染、预算熔断与战术记忆；严禁把兰斯 10 专有逻辑写回 `core/engine.py`、`core/llm_client.py` 或 `core/overlay_ui.py`。
   - **兰斯 10 深度插件（`adapters/rance10/world_automation.py`）**：允许通过 `BaseWorldAutomation` 提供 **默认关闭（opt-in）** 的战斗-构筑闭环能力（战中换领队、战后宝箱选卡、PartyBonus/编队调整、线性迷宫单路推进、已读 `SceneSummary` 跳过），**所有写操作必须遵守 `F8` 暂停与会话预算熔断**，且 **遇到迷宫分岔口或剧情抉择一律停止交还玩家**。
2. **模型路由策略**：
   - 杂兵战默认走轻量 LLM（`routing.use_fast_llm_for_normal: true`），**不要**硬编码兰斯 10 专用规则替代 LLM。
3. **单屏交互体验**：
   - 用户为**单屏游玩**，玩游戏时必须看游戏画面，因此**优先使用桌面置顶半透明角落小浮窗**（`core/overlay_ui.py`，启动参数 `--overlay`），不需要网页控制台或 MCP 模式。
   - 浮窗支持：拖拽定位、一键折叠成顶栏横条、一键切透明度、实时滚动 AI 动作与临场发言、底部输入框随时发送本回合临时指令 / 常驻战术偏好、暂停/继续（`F8`）与单步执行（首日排错用）。
4. **提示词风格（重要）**：
   - `config.yaml` 中 `llm.commentary_prompt` 保持**自然克制的中文口语**即可（当前默认已改好），**不要**人为添加人设系统或刻意引导“吃瘪/受苦”表演。
5. **可配置战后复盘**：
   - `engine.enable_post_battle_review`（`--review` 或浮窗复选框）开启后，每场战斗结束自动输出 3–5 条简短复盘评价。
6. **必须读取的关键战斗数据**：
   - 除了基础的 **AP / AP 上限、我方 HP / 护盾、敌方 HP / 护盾 / 意图 / 倒计时、可用卡牌与技能（名称、AP 消耗、剩余次数、描述、可选目标）** 外，用户明确要求读取 **全局部队等级加成、支援被动与敌我 Buff / 异常状态**（原生 DLL 已预留 `AddMetaInt` / `AddMetaText` / `AddBuff` 通道）。

---

## 3. 仓库现状（已完成且 38/38 测试通过）

| 模块 | 路径 | 说明 |
| :--- | :--- | :--- |
| 核心协议与引擎 | `core/protocol.py`, `core/engine.py`, `core/llm_client.py`, `core/router.py`, `core/usage.py` | 完整闭环：Observe → 熔断/预算保护 → 状态 Diff → 玩家临时/常驻指令注入 → Turn Plan 批处理 → 校验重试 → Act → 可选战后复盘 |
| 单屏置顶半透明浮窗 | `core/overlay_ui.py` | 纯 Python 标准库 `tkinter` 实现，无外部 GUI 依赖，`-topmost` + `-alpha`，支持折叠、单步、发指令与复盘展示 |
| 32 位原生 HLL DLL | `adapters/rance10/native/AutoRPG_R10.c`, `AutoRPG_R10.def`, **`AutoRPG_R10.dll`** | 已用 `i686-w64-mingw32-gcc` 交叉编译为 32 位 Windows PE32 DLL（21 个纯整数 `__cdecl` 导出），零内存基址、零后台线程，负责写入 `.autorpg_bridge/state.json` 与轮询 `command.json`，内置 `F8` 热键检测 |
| AIN v12 解析与探测 | `adapters/rance10/ain_parser.py`, `adapters/rance10/ain_inspector.py` | 纯标准库解包 `AI2` zlib 容器，解析 `VERS/CODE/FUNC/GLOB/STRT/HLL0`，支持幂等追加 `HLL0` 库表 |
| 安全安装/还原器 | `adapters/rance10/installer.py` | 复制 `AutoRPG_R10.dll` 到 `DLL/`，自动备份 `Rance10.ain.autorpg.bak` 并校验 SHA-256，支持 `uninstall` 逐字节还原 |
| 兰斯 10 适配器 | `adapters/rance10/adapter.py` | 继承 `FileBridgeAdapter`，已接入 `main.py --adapter rance10 --game-dir ...`，开启 `supports_turn_plan() = True` |
| 通用参考实现 | `adapters/rpgmaker_mvz/` | 已在真实 Chrome + RPG Maker MV 游戏上跑通 DeepSeek 实机战斗，可作为桥接协议参考 |

---

## 4. 本机 Agent 接手后的执行步骤（按顺序）

### Step 1：配置本机 Python 环境与 `config.yaml`
1. 在 `D:\myProject\auto-rpg-agent-main` 安装依赖（PyPI 慢时用清华源）：
   ```powershell
   python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
   python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple keyboard
   ```
2. 复制 `config.example.yaml` 为 `config.yaml`（**切勿提交包含真实 API Key 的 `config.yaml`**），配置 DeepSeek：
   ```yaml
   llm:
     base_url: "https://api.deepseek.com"
     api_key_env: "DEEPSEEK_API_KEY"
     fast_model: "deepseek-chat"
     smart_model: "deepseek-chat"
     compact_prompt: true
     enable_commentary: true
   routing:
     strategy: "auto"
     use_fast_llm_for_normal: true
   ```
3. 跑一次离线冒烟验证（同时向用户确认单屏浮窗显示正常）：
   ```powershell
   python main.py --adapter mock_rpg --boss --overlay --review
   ```

### Step 2：扫描并分析本机 `Rance10.ain` 战斗符号
1. 运行只读探测脚本：
   ```powershell
   python -m adapters.rance10.ain_inspector "D:\Game\ALICE\Rance Series\R 10_CN\Rance10.ain" --out rance10_battle_symbols.json
   ```
2. 如果需要反汇编具体战斗函数字节码来定位出牌/读卡入口，可直接使用开源工具 [`nunuhara/alice-tools`](https://github.com/nunuhara/alice-tools/releases)（`alice ain dump -c` / `alice ain edit`），或参考 [`Misakura-R1n/R10Trainer`](https://github.com/Misakura-R1n/R10Trainer) 中已验证的 `scripts/bridge/battle_ain.py` 与 `ain_profiles.py`（包含中文 BugFix、整合补丁、自动战斗补丁等 8 种版本的 `BattleContext`、`Ap`、`m_players`、`PARTY`、`PLAYER_PARAMETERS` 与 `Selector` 结构）。
3. 确认以下 4 组关键符号与成员偏移：
   - **战局核心状态**：当前回合数、当前 AP / AP 上限、连击数、是否 Boss/魔人战；
   - **双方单位**：我方部队 HP / 最大 HP / 护盾 / 异常与 Buff；敌方各单位 HP / 最大 HP / 护盾 / Buff / 抗性 / 下回合意图或倒计时；
   - **全局部队加成**：部队等级加成、部队点数/ATK/HP 倍率、支援被动（写入 `AddMetaInt` / `AddMetaText`）；
   - **行动选择与执行入口**：我方行动选择阶段循环（判定当前可操作且未弹窗）、枚举当前可出卡牌/技能（ID、名、AP 消耗、剩余次数、可用标志、描述、目标类型），以及把 `GetCommandKind()` / `GetCommandAction()` / `GetCommandTarget()` 映射回游戏内真实出牌或结束回合调用。

### Step 3：修复中文 GBK → UTF-8 编码问题（重要坑点！）
- 中文版 `Rance10.ain` 内部字符串为 **GBK（Code Page 936）**（日文版为 Shift-JIS / CP932）。
- 当前 `adapters/rance10/native/AutoRPG_R10.c` 的 `fput_json_str()` 直接把 `PushTextByte` 攒到的原始字节写入 `state.json`。如果从 `Rance10.ain` 推送的是 GBK 字节，JSON 文件会变成非 UTF-8 导致 Python `json.loads` 报错！
- **推荐修复（二选一）**：
  - **推荐 A（在 DLL 内转码）**：在 `AutoRPG_R10.c` 的 `_WIN32` 分支中，用 Win32 原生 `MultiByteToWideChar(CP_ACP 或 936/932, ...)` → `WideCharToMultiByte(CP_UTF8, ...)` 统一转成合法 UTF-8 后再写 JSON（可加一个导出函数 `SetCodePage(int cp)` 默认 936），然后用 32 位 MinGW 或 MSVC x86 重新编译 32 位 `AutoRPG_R10.dll`；
  - **备选 B（在 Python 侧兼容）**：`AutoRPG_R10.c` 把非 ASCII 字节转成 hex 或 base64，在 `Rance10BridgeAdapter` 中按 `gbk`/`cp932` 解码。

### Step 4：编写安全的 `Rance10.ain` 战斗 Hook 补丁器并真机测试
1. 新增 `adapters/rance10/battle_patcher.py`（或集成进 `installer.py`）：
   - 打补丁前必须确保 `Rance10.ain.autorpg.bak` 存在，先对原始文件做 SHA-256 校验，再通过 `alice-tools` 或字节码重定位注入：
     - `HLL0` 注册 `AutoRPG_R10`（`installer.py` 已实现）；
     - 战斗输入等待循环 Hook：检查 `AutoRPG_R10.IsEnabled()` → 发布一次 `BeginState ... CommitState` → 每帧 `PollCommand()` → 收到指令后 `AckCommand()` 并执行出牌 / 结束回合；
     - 离开战斗或退出时调用 `AutoRPG_R10.WriteIdle()`。
2. **真机首测安全流程**：
   - 将《兰斯 10》设为**窗口化 / 无边框窗口**；
   - 启动：
     ```powershell
     python main.py --adapter rance10 --game-dir "D:\Game\ALICE\Rance Series\R 10_CN" --overlay --review --start-paused
     ```
   - 进入一场普通杂兵战，先检查 `.autorpg_bridge/state.json` 是否包含准确的 AP、HP、Buff、全局部队加成与中文技能名；
   - 点击浮窗顶栏 **「单步」** 按钮验证 AI 能正确打出一张牌且不卡死、不崩溃；
   - 确认稳定后再点 **「继续」**（或按 `F8`）跑完整场战斗，并测试复盘输出与 `installer uninstall` 逐字节还原。

---

## 5. 关键注意事项（踩坑预警）

- **`Rance10.exe` 是 32 位（x86）程序**：`DLL\AutoRPG_R10.dll` **必须**编译为 32 位 PE32（不能用 64 位编译），且导出符号不能带 C++ 名称修饰（保留 `AutoRPG_R10.def`）。
- **只从游戏主线程调用 HLL**：严禁在 DLL 里开后台线程直接操作 System 4 VM 内存或对象，所有数据推送和出牌执行都在游戏主线程的每帧回调里完成（`AutoRPG_R10.c` 已严格遵守此原则）。
- **测试务必用隔离存档或备份**：真机首测前提醒用户备份 `Rance10` 存档目录，避免首次 Hook 调试时触发意外存档覆写。
- **验证回归**：改动公共模块后运行 `python -m pytest -v`，确保现有 38 项测试保持全绿。
