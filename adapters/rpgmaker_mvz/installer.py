"""Safe one-click installer/uninstaller for AutoRPG_Bridge.js in RPG Maker MV & MZ games.

Usage:
    python3 -m adapters.rpgmaker_mvz.installer install /path/to/game [--enabled-by-default]
    python3 -m adapters.rpgmaker_mvz.installer uninstall /path/to/game
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

PLUGIN_NAME = "AutoRPG_Bridge"
PLUGIN_SRC_PATH = Path(__file__).with_name(f"{PLUGIN_NAME}.js")
BACKUP_SUFFIX = ".autorpg.bak"

_PLUGINS_ASSIGN_RE = re.compile(r"var\s+\$plugins\s*=\s*")


@dataclass(frozen=True)
class RPGMakerLayout:
    engine: Literal["MV", "MZ"]
    game_root: Path
    content_root: Path  # game_root/www for MV, game_root for MZ
    js_dir: Path
    plugins_dir: Path
    plugins_js: Path
    default_bridge_dir: Path


def detect_rpgmaker_layout(game_dir: str | Path) -> RPGMakerLayout:
    """Auto-detect RPG Maker MV (www/js/plugins.js) vs MZ (js/plugins.js) directory layout."""
    root = Path(game_dir).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Game directory does not exist: {root}")

    # RPG Maker MV desktop export places web assets under www/
    mv_content = root / "www"
    if (mv_content / "js" / "plugins.js").exists():
        js_dir = mv_content / "js"
        return RPGMakerLayout(
            engine="MV",
            game_root=root,
            content_root=mv_content,
            js_dir=js_dir,
            plugins_dir=js_dir / "plugins",
            plugins_js=js_dir / "plugins.js",
            default_bridge_dir=mv_content / ".autorpg_bridge",
        )

    # RPG Maker MZ (or unpacked MV project folder) places js/ directly at root
    if (root / "js" / "plugins.js").exists():
        js_dir = root / "js"
        engine: Literal["MV", "MZ"] = "MZ" if (js_dir / "rmmz_core.js").exists() else "MV"
        return RPGMakerLayout(
            engine=engine,
            game_root=root,
            content_root=root,
            js_dir=js_dir,
            plugins_dir=js_dir / "plugins",
            plugins_js=js_dir / "plugins.js",
            default_bridge_dir=root / ".autorpg_bridge",
        )

    raise FileNotFoundError(
        f"Could not locate js/plugins.js or www/js/plugins.js under {root}. "
        "Please point to the root folder of an RPG Maker MV or MZ game."
    )


def _parse_plugins_js(content: str) -> tuple[str, List[Dict[str, Any]], str]:
    match = _PLUGINS_ASSIGN_RE.search(content)
    if not match:
        raise ValueError("Could not locate `var $plugins =` assignment in plugins.js")
    arr_start = content.find("[", match.end())
    arr_end = content.rfind("]")
    if arr_start == -1 or arr_end == -1 or arr_end <= arr_start:
        raise ValueError("Could not locate `$plugins` JSON array bounds in plugins.js")
    prefix = content[:arr_start]
    array_text = content[arr_start : arr_end + 1]
    suffix = content[arr_end + 1 :]
    # Strip trailing comma before closing bracket if any hand-edited plugins.js has one
    cleaned_array = re.sub(r",\s*\]", "]", array_text)
    entries = json.loads(cleaned_array)
    if not isinstance(entries, list):
        raise ValueError("Parsed $plugins in plugins.js is not a JSON list")
    return prefix, entries, suffix


def _format_plugins_array(entries: List[Dict[str, Any]]) -> str:
    lines = ["["]
    for idx, entry in enumerate(entries):
        comma = "," if idx < len(entries) - 1 else ""
        lines.append(json.dumps(entry, ensure_ascii=False) + comma)
    lines.append("]")
    return "\n".join(lines)


def install_plugin(
    game_dir: str | Path,
    bridge_dir: str = ".autorpg_bridge",
    enabled_by_default: bool = False,
    toggle_key: str = "F8",
    include_items: bool = True,
) -> Dict[str, Any]:
    """Install AutoRPG_Bridge.js into an RPG Maker MV/MZ game with automatic backup."""
    layout = detect_rpgmaker_layout(game_dir)
    layout.plugins_dir.mkdir(parents=True, exist_ok=True)

    # 1. Back up original plugins.js once before any modification
    backup_path = layout.plugins_js.with_name(layout.plugins_js.name + BACKUP_SUFFIX)
    if not backup_path.exists():
        shutil.copy2(layout.plugins_js, backup_path)

    # 2. Copy AutoRPG_Bridge.js into js/plugins/
    dest_js = layout.plugins_dir / f"{PLUGIN_NAME}.js"
    shutil.copy2(PLUGIN_SRC_PATH, dest_js)

    # 3. Register / update entry in plugins.js cleanly (idempotent)
    raw_plugins_js = layout.plugins_js.read_text(encoding="utf-8")
    prefix, entries, suffix = _parse_plugins_js(raw_plugins_js)

    plugin_entry: Dict[str, Any] = {
        "name": PLUGIN_NAME,
        "status": True,
        "description": "[AutoRPG-Agent] Universal AI Auto-Battle Bridge for RPG Maker MV & MZ",
        "parameters": {
            "bridgeDir": bridge_dir,
            "enabledByDefault": "true" if enabled_by_default else "false",
            "toggleKey": toggle_key,
            "pollFrames": "6",
            "includeItems": "true" if include_items else "false",
        },
    }

    updated = False
    for idx, entry in enumerate(entries):
        if isinstance(entry, dict) and entry.get("name") == PLUGIN_NAME:
            entries[idx] = plugin_entry
            updated = True
            break
    if not updated:
        entries.append(plugin_entry)

    new_content = prefix + _format_plugins_array(entries) + suffix
    layout.plugins_js.write_text(new_content, encoding="utf-8")

    resolved_bridge = (
        Path(bridge_dir)
        if Path(bridge_dir).is_absolute()
        else (layout.content_root / bridge_dir)
    )
    resolved_bridge.mkdir(parents=True, exist_ok=True)

    return {
        "ok": True,
        "engine": layout.engine,
        "plugin_file": str(dest_js),
        "plugins_js": str(layout.plugins_js),
        "backup_file": str(backup_path),
        "bridge_dir": str(resolved_bridge),
    }


def uninstall_plugin(game_dir: str | Path) -> Dict[str, Any]:
    """Remove AutoRPG_Bridge.js and cleanly restore the original plugins.js."""
    layout = detect_rpgmaker_layout(game_dir)
    dest_js = layout.plugins_dir / f"{PLUGIN_NAME}.js"
    backup_path = layout.plugins_js.with_name(layout.plugins_js.name + BACKUP_SUFFIX)

    removed_js = False
    if dest_js.exists():
        dest_js.unlink()
        removed_js = True

    restored_from_backup = False
    if backup_path.exists():
        shutil.copy2(backup_path, layout.plugins_js)
        backup_path.unlink()
        restored_from_backup = True
    else:
        raw_plugins_js = layout.plugins_js.read_text(encoding="utf-8")
        prefix, entries, suffix = _parse_plugins_js(raw_plugins_js)
        filtered = [e for e in entries if not (isinstance(e, dict) and e.get("name") == PLUGIN_NAME)]
        layout.plugins_js.write_text(prefix + _format_plugins_array(filtered) + suffix, encoding="utf-8")

    return {
        "ok": True,
        "engine": layout.engine,
        "removed_plugin_file": removed_js,
        "restored_from_backup": restored_from_backup,
        "plugins_js": str(layout.plugins_js),
    }


def cli(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Install or uninstall AutoRPG_Bridge.js for RPG Maker MV/MZ")
    sub = parser.add_subparsers(dest="command", required=True)

    p_in = sub.add_parser("install", help="Install AutoRPG_Bridge.js into an RPG Maker MV/MZ game")
    p_in.add_argument("game_dir", help="Path to the RPG Maker MV/MZ game root directory")
    p_in.add_argument("--bridge-dir", default=".autorpg_bridge", help="Bridge directory relative to game content root")
    p_in.add_argument("--enabled-by-default", action="store_true", help="Start with AI takeover ON automatically")
    p_in.add_argument("--toggle-key", default="F8", help="In-game toggle key (default: F8)")

    p_un = sub.add_parser("uninstall", help="Remove AutoRPG_Bridge.js and restore plugins.js")
    p_un.add_argument("game_dir", help="Path to the RPG Maker MV/MZ game root directory")

    args = parser.parse_args(argv)
    if args.command == "install":
        res = install_plugin(
            game_dir=args.game_dir,
            bridge_dir=args.bridge_dir,
            enabled_by_default=args.enabled_by_default,
            toggle_key=args.toggle_key,
        )
    else:
        res = uninstall_plugin(game_dir=args.game_dir)

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(cli())
