# RPG Maker MV / MZ 通用适配插件（`AutoRPG_Bridge.js`）

一套插件通吃绝大多数 **RPG Maker MV（1.6+）与 RPG Maker MZ** 回合制单机游戏：
- 无需 OCR、无需 Cheat Engine 找内存、无需手写 `codex.json`；
- 直接读取引擎原版中/日/英文技能与道具描述、实时 `Window_BattleLog` 战斗日志；
- 直接调用 `BattleManager` 原生执行指令（无视分辨率，后台不抢鼠键）。

---

## 30 秒上手步骤

### 1. 一键安装插件到目标游戏（自动备份 `plugins.js`）

```bash
python3 -m adapters.rpgmaker_mvz.installer install "/path/to/你的RPGMaker游戏根目录"
```

* 自动识别 **MV**（`www/js/plugins.js`）或 **MZ**（`js/plugins.js`）。
* 修改前自动保存原文件到 `plugins.js.autorpg.bak`。
* 如想一进战斗默认开启托管（免按 F8），可追加 `--enabled-by-default`。

### 2. 启动 AutoRPG-Agent 监听

* **模式一：独立客户端（BYOK API Key，如 DeepSeek / Gemini）**
  ```bash
  python3 main.py --adapter rpgmaker --game-dir "/path/to/你的RPGMaker游戏根目录"
  ```
* **模式二：MCP 接入 Agent 窗口（用现有订阅额度，免 API Key）**
  ```bash
  python3 mcp_server.py --adapter rpgmaker --game-dir "/path/to/你的RPGMaker游戏根目录"
  ```

### 3. 进入游戏开打

* **桌面版（NW.js `Game.exe`）**：直接双击启动游戏，进入任意战斗后按 **`F8`** 开启 AI 托管；再次按 **`F8`** 立即交还控制权给玩家。
* **网页版 / 浏览器运行（无 NW.js）**：插件会自动切换至 HTTP Fetch 桥接模式，只需用内置静态+桥接服务启动游戏目录，再用任意浏览器打开 `http://127.0.0.1:8765/`：
  ```bash
  python3 -m adapters.rpgmaker_mvz.web_bridge "/path/to/你的RPGMaker游戏根目录" --port 8765
  ```

### 4. 一键卸载还原

```bash
python3 -m adapters.rpgmaker_mvz.installer uninstall "/path/to/你的RPGMaker游戏根目录"
```
