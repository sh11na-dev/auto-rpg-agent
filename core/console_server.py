"""Lightweight local interactive web console for live AI directives, stepping, and post-battle reviews.

Zero external dependencies (Python stdlib http.server). Launch via:
    python main.py --adapter rance10 --game-dir "C:\\Rance10" --console
"""

from __future__ import annotations

import functools
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Tuple
from urllib.parse import urlparse

from core.engine import BattleEngine

CONSOLE_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>AutoRPG-Agent 战术控制台</title>
<style>
  :root {
    --bg: #0f141d; --panel: #171f2e; --border: #263248; --text: #e6edf7;
    --muted: #8ea0bc; --accent: #4f9cff; --ok: #38c172; --warn: #f59e0b; --danger: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; justify-content: space-between; align-items: center; padding: 12px 18px; border-bottom: 1px solid var(--border); background: #131a27; }
  header h1 { margin: 0; font-size: 16px; letter-spacing: 0.4px; }
  .badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #223049; color: var(--accent); margin-left: 8px; }
  .badge.paused { background: rgba(245,158,11,0.18); color: var(--warn); }
  .badge.running { background: rgba(56,193,114,0.18); color: var(--ok); }
  main { display: grid; grid-template-columns: 1.15fr 1fr; gap: 14px; padding: 14px 18px; max-width: 1280px; margin: 0 auto; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-bottom: 14px; }
  .card h2 { margin: 0 0 10px; font-size: 14px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; display: flex; justify-content: space-between; align-items: center; }
  .btn-row { display: flex; flex-wrap: wrap; gap: 8px; }
  button { cursor: pointer; border: 1px solid var(--border); background: #1f2b40; color: var(--text); border-radius: 7px; padding: 7px 12px; font-size: 13px; font-weight: 500; }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); color: #08111f; border-color: var(--accent); font-weight: 600; }
  button.warn { background: rgba(245,158,11,0.15); color: var(--warn); border-color: rgba(245,158,11,0.4); }
  input[type=text], textarea { width: 100%; background: #0d121b; color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 8px 10px; font-size: 13px; font-family: inherit; }
  .entity { padding: 8px 10px; background: #111826; border-radius: 7px; margin-bottom: 6px; border: 1px solid #1f2a3e; }
  .entity-top { display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; }
  .sub { font-size: 12px; color: var(--muted); margin-top: 3px; }
  .feed-item { border-left: 3px solid var(--accent); padding: 6px 10px; margin-bottom: 8px; background: #111826; border-radius: 0 6px 6px 0; font-size: 13px; }
  .feed-item .meta { font-size: 11px; color: var(--muted); margin-bottom: 3px; }
  .review-box { white-space: pre-wrap; font-size: 13px; line-height: 1.6; background: #111826; border: 1px solid #264060; padding: 10px 12px; border-radius: 8px; }
  label.toggle { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text); text-transform: none; cursor: pointer; }
  .pill { display: inline-block; padding: 2px 7px; margin: 2px 4px 2px 0; border-radius: 5px; font-size: 11px; background: #202d44; color: #b8cdf0; }
</style>
</head>
<body>
<header>
  <div>
    <h1 style="display:inline;">AutoRPG-Agent 战术控制台</h1>
    <span id="adapterBadge" class="badge">...</span>
    <span id="statusBadge" class="badge">...</span>
  </div>
  <div id="usageText" style="font-size:12px;color:var(--muted);">加载中...</div>
</header>

<main>
  <section>
    <div class="card">
      <h2>实时托管控制</h2>
      <div class="btn-row">
        <button id="btnTogglePause" class="primary" onclick="togglePause()">暂停 / 继续 (F8)</button>
        <button class="warn" onclick="singleStep()">单步执行 1 次决策</button>
        <button onclick="triggerReview()">立即生成本场复盘</button>
      </div>
      <div id="haltBox" class="sub" style="color:var(--danger);margin-top:8px;"></div>
    </div>

    <div class="card">
      <h2>给 AI 下达战术指令</h2>
      <div style="margin-bottom:10px;">
        <div class="sub" style="margin-bottom:4px;">本回合临时指令（执行 1 次后自动清空，立即打断当前队列）：</div>
        <div style="display:flex;gap:8px;">
          <input id="oneTurnInput" type="text" placeholder="例如：这回合别交大招，留 AP 给下回合破盾 / 优先给 Boss 上毒" />
          <button class="primary" onclick="sendOneTurn()">发送</button>
        </div>
        <div id="oneTurnQueue" class="sub"></div>
      </div>
      <div>
        <div class="sub" style="margin-bottom:4px;">常驻战术偏好（整场战斗持续生效）：</div>
        <div style="display:flex;gap:8px;">
          <input id="persistentInput" type="text" placeholder="例如：稳健为主，血量低于 50% 优先治疗或防御" />
          <button onclick="savePersistent()">保存</button>
          <button onclick="clearDirectives()">清空</button>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>当前战局与全局加成 <span id="turnTag" style="font-weight:normal;"></span></h2>
      <div id="resourcesRow" style="margin-bottom:8px;"></div>
      <div id="extraContextBox" class="sub" style="margin-bottom:10px;"></div>
      <div id="alliesBox"></div>
      <div id="enemiesBox" style="margin-top:8px;"></div>
    </div>
  </section>

  <section>
    <div class="card">
      <h2>
        战后 AI 复盘评价
        <label class="toggle">
          <input id="reviewToggle" type="checkbox" onchange="toggleReviewSetting(this.checked)" />
          战后自动复盘
        </label>
      </h2>
      <div id="reviewBox" class="review-box">暂无复盘记录。开启上方开关后，每场战斗结束会自动输出 3-5 条战术复盘与改进建议。</div>
    </div>

    <div class="card">
      <h2>AI 决策流（最新在前）</h2>
      <div id="stepFeed" style="max-height:460px;overflow-y:auto;"></div>
    </div>
  </section>
</main>

<script>
async function api(path, body) {
  const opts = body !== undefined
    ? { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) }
    : { method: 'GET', cache: 'no-store' };
  const r = await fetch(path, opts);
  return await r.json();
}
function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
async function togglePause() { await api('/api/toggle_pause', {}); refresh(); }
async function singleStep() { await api('/api/step_once', {}); refresh(); }
async function sendOneTurn() {
  const el = document.getElementById('oneTurnInput');
  if (!el.value.trim()) return;
  await api('/api/directive', { mode: 'one_turn', text: el.value.trim() });
  el.value = '';
  refresh();
}
async function savePersistent() {
  const el = document.getElementById('persistentInput');
  await api('/api/directive', { mode: 'persistent', text: el.value.trim() });
  refresh();
}
async function clearDirectives() {
  await api('/api/directive', { mode: 'clear', text: '' });
  document.getElementById('persistentInput').value = '';
  refresh();
}
async function toggleReviewSetting(enabled) {
  await api('/api/review_setting', { enabled });
  refresh();
}
async function triggerReview() {
  await api('/api/review_now', {});
  refresh();
}

let initializedPersistent = false;
async function refresh() {
  try {
    const data = await api('/api/status');
    document.getElementById('adapterBadge').textContent = data.adapter || '-';
    const stBadge = document.getElementById('statusBadge');
    stBadge.textContent = data.paused ? '已暂停（玩家接管）' : 'AI 托管运行中';
    stBadge.className = 'badge ' + (data.paused ? 'paused' : 'running');
    document.getElementById('usageText').textContent = data.usage_summary || '';
    document.getElementById('haltBox').textContent = data.halt_reason ? ('熔断提示: ' + data.halt_reason) : '';
    document.getElementById('reviewToggle').checked = !!data.enable_post_battle_review;

    const dirs = data.directives || {};
    if (!initializedPersistent && dirs.persistent) {
      document.getElementById('persistentInput').value = dirs.persistent;
      initializedPersistent = true;
    }
    const q = dirs.one_turn_queue || [];
    document.getElementById('oneTurnQueue').textContent = q.length ? ('待执行临时指令: ' + q.join(' | ')) : '';

    const st = data.state;
    if (st) {
      document.getElementById('turnTag').textContent = `Turn ${st.turn}` + (st.is_boss_battle ? ' · BOSS' : '');
      const resHtml = Object.entries(st.resources || {}).map(([k,v]) => `<span class="pill">${esc(k)}: ${esc(v)}</span>`).join('');
      document.getElementById('resourcesRow').innerHTML = resHtml;
      document.getElementById('extraContextBox').textContent = st.extra_context || '';
      document.getElementById('alliesBox').innerHTML = (st.allies || []).map(a =>
        `<div class="entity"><div class="entity-top"><span>[我方] ${esc(a.name)}</span><span>HP ${a.hp}/${a.max_hp}${a.shield ? ' (+'+a.shield+'盾)' : ''}</span></div>` +
        `<div class="sub">${(a.buffs||[]).join(', ') || '无状态'}</div></div>`
      ).join('');
      document.getElementById('enemiesBox').innerHTML = (st.enemies || []).map(e =>
        `<div class="entity"><div class="entity-top"><span>[敌方] ${esc(e.name)}</span><span>HP ${e.hp}/${e.max_hp}${e.shield ? ' (+'+e.shield+'盾)' : ''}</span></div>` +
        `<div class="sub">${(e.buffs||[]).join(', ') || '无状态'}${e.intent ? ' · 意图: ' + esc(e.intent) : ''}</div></div>`
      ).join('');
    } else {
      document.getElementById('turnTag').textContent = '待机中';
    }

    if (data.last_review) {
      const r = data.last_review;
      document.getElementById('reviewBox').textContent =
        `[${r.battle_id} | ${r.turns} 回合 / ${r.steps} 步 | ${r.outcome}]\n\n${r.summary_text}`;
    }

    const steps = (data.recent_steps || []).slice().reverse();
    document.getElementById('stepFeed').innerHTML = steps.length
      ? steps.map(s => `<div class="feed-item"><div class="meta">T${s.turn} · ${esc(s.route)}${s.model ? ' ('+esc(s.model)+')' : ''} · ${esc(s.action_name)}${s.target_id ? ' → '+esc(s.target_id) : ''}</div><div>${esc(s.reasoning)}</div></div>`).join('')
      : '<div class="sub">等待战斗决策...</div>';
  } catch (_e) {}
}
refresh();
setInterval(refresh, 900);
</script>
</body>
</html>
"""


class ConsoleRequestHandler(BaseHTTPRequestHandler):
    """Serves the interactive tactical console UI and JSON control endpoints."""

    def __init__(self, *args, engine: BattleEngine, **kwargs) -> None:
        self.engine = engine
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            body = CONSOLE_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/status":
            self._send_json(HTTPStatus.OK, self.engine.get_live_snapshot())
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        body = self._read_json()

        if path == "/api/toggle_pause":
            paused = self.engine.toggle_pause()
            self._send_json(HTTPStatus.OK, {"ok": True, "paused": paused})
            return
        if path == "/api/step_once":
            self.engine.request_single_step()
            self._send_json(HTTPStatus.OK, {"ok": True})
            return
        if path == "/api/directive":
            mode = str(body.get("mode", "one_turn"))
            text = str(body.get("text", ""))
            if mode == "persistent":
                self.engine.set_persistent_directive(text)
            elif mode == "clear":
                self.engine.clear_directives()
            else:
                self.engine.enqueue_one_turn_directive(text)
            self._send_json(HTTPStatus.OK, {"ok": True, "directives": self.engine.get_directives()})
            return
        if path == "/api/review_setting":
            enabled = bool(body.get("enabled", False))
            self.engine.set_post_battle_review_enabled(enabled)
            self._send_json(HTTPStatus.OK, {"ok": True, "enable_post_battle_review": enabled})
            return
        if path == "/api/review_now":
            review = self.engine.generate_battle_review(outcome=str(body.get("outcome", "manual_review")))
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": review is not None,
                    "review": review.summary_text if review else None,
                },
            )
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def start_console_server(
    engine: BattleEngine,
    host: str = "127.0.0.1",
    port: int = 8780,
) -> Tuple[ThreadingHTTPServer, threading.Thread, str]:
    """Start the local interactive tactical console in a background daemon thread."""
    handler = functools.partial(ConsoleRequestHandler, engine=engine)
    server = ThreadingHTTPServer((host, port), handler)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://{host}:{actual_port}/"
