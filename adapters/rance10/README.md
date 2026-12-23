# 《兰斯 10》原生 AIN Hook + HLL DLL 桥接（`adapters/rance10`）

基于 AliceSoft **System 4.3** 原生 HLL（High Level Library）扩展机制打造，**无需 Cheat Engine 扫内存、无需 OCR、无需视觉模型**。

## 架构概览

1. **`native/AutoRPG_R10.dll`**：32 位 Windows 原生 DLL（纯整数 `__cdecl` ABI，云端已用 MinGW-w64 交叉编译好，零依赖）。
   - 支持直接从 `Rance10.ain` 战斗主线程接收：敌我 HP/护盾、AP/最大 AP/连击数、双方 Buff/异常、全局部队等级加成（`AddMetaInt`/`AddMetaText`）、可用技能/手牌与剩余次数、实时战斗日志；
   - 原子写入 `<游戏目录>/.autorpg_bridge/state.json`，轮询 `command.json` 并返回给游戏主线程执行，内置 `F8` 热键开关。
2. **`ain_parser.py` & `ain_inspector.py`**：纯 Python 标准库实现的 **AIN v12**（`AI2` zlib）解析器与战斗符号探测器，自动识别中文补丁（GBK）或日文原版（Shift-JIS）。
3. **`installer.py`**：安全安装/卸载工具，修改 `Rance10.ain` 前自动创建逐字节备份 `Rance10.ain.autorpg.bak` 并输出 SHA-256 校验值。

---

## 首次对接（在你本机 Windows 上执行 1 条探测命令）

因为不同汉化版 / BugFix / 整合补丁的 `Rance10.ain` 内部函数索引略有差异，请先在你的游戏目录跑一次只读探测脚本（只导出战斗结构体/函数名与全局加成符号，**不包含任何剧情文本**）：

```bash
python -m adapters.rance10.ain_inspector "C:\path\to\Rance10\Rance10.ain" --out rance10_battle_symbols.json
```

把生成的 `rance10_battle_symbols.json`（或你当前的 `Rance10.ain`）发给开发者对齐你版本的战斗选卡与执行入口后，即可一键安装并启动：

```bash
# 1. 安全安装 AutoRPG_R10.dll 并备份 Rance10.ain
python -m adapters.rance10.installer install "C:\path\to\Rance10"

# 2. 启动 AutoRPG-Agent + 交互战术控制台 + 战后 AI 复盘（推荐先带 --start-paused 单步测试）
python main.py --adapter rance10 --game-dir "C:\path\to\Rance10" --console --review --start-paused

# 3. 随时一键逐字节还原游戏文件
python -m adapters.rance10.installer uninstall "C:\path\to\Rance10"
```
