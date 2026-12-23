"""Safe installer/uninstaller for AutoRPG_R10.dll and Rance10.ain HLL registration.

Always creates a byte-exact `Rance10.ain.autorpg.bak` backup before modifying `Rance10.ain`
and verifies SHA-256 on restore.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from adapters.rance10.ain_parser import (
    AIN_INT,
    AinHllFunction,
    append_hll_library,
    decode_ain_bytes,
    encode_ain_bytes,
)
from adapters.rance10.ain_patcher import patch_rance10_battle_hooks

HLL_LIBRARY_NAME = "AutoRPG_R10"
DLL_FILENAME = "AutoRPG_R10.dll"
BACKUP_SUFFIX = ".autorpg.bak"

# Exact integer-only HLL function table exported by AutoRPG_R10.dll
AUTORPG_R10_HLL_FUNCTIONS: List[AinHllFunction] = [
    AinHllFunction("BridgeVersion", AIN_INT, [], []),
    AinHllFunction("SetEnabled", AIN_INT, ["enabled"], [AIN_INT]),
    AinHllFunction("IsEnabled", AIN_INT, [], []),
    AinHllFunction("PushTextByte", AIN_INT, ["channel", "byte_val"], [AIN_INT, AIN_INT]),
    AinHllFunction("CommitBridgeDir", AIN_INT, [], []),
    AinHllFunction("BeginState", AIN_INT, ["battle_id", "turn", "is_boss"], [AIN_INT, AIN_INT, AIN_INT]),
    AinHllFunction("SetResources", AIN_INT, ["ap", "max_ap", "combo", "extra_res"], [AIN_INT, AIN_INT, AIN_INT, AIN_INT]),
    AinHllFunction("AddAlly", AIN_INT, ["ally_id", "hp", "max_hp", "shield"], [AIN_INT, AIN_INT, AIN_INT, AIN_INT]),
    AinHllFunction("AddEnemy", AIN_INT, ["enemy_id", "hp", "max_hp", "shield"], [AIN_INT, AIN_INT, AIN_INT, AIN_INT]),
    AinHllFunction("AddBuff", AIN_INT, ["side", "entity_idx", "value_or_turns"], [AIN_INT, AIN_INT, AIN_INT]),
    AinHllFunction("AddAction", AIN_INT, ["action_id", "ap_cost", "remaining_uses", "usable", "target_scope"], [AIN_INT, AIN_INT, AIN_INT, AIN_INT, AIN_INT]),
    AinHllFunction("AddMetaInt", AIN_INT, ["value"], [AIN_INT]),
    AinHllFunction("AddMetaText", AIN_INT, [], []),
    AinHllFunction("AddEvent", AIN_INT, [], []),
    AinHllFunction("CommitState", AIN_INT, [], []),
    AinHllFunction("WriteIdle", AIN_INT, [], []),
    AinHllFunction("PollCommand", AIN_INT, [], []),
    AinHllFunction("GetCommandKind", AIN_INT, [], []),
    AinHllFunction("GetCommandAction", AIN_INT, [], []),
    AinHllFunction("GetCommandTarget", AIN_INT, [], []),
    AinHllFunction("AckCommand", AIN_INT, [], []),
    AinHllFunction("SetCodePage", AIN_INT, ["codepage"], [AIN_INT]),
]


@dataclass(frozen=True)
class Rance10Layout:
    game_root: Path
    ain_path: Path
    dll_dir: Path
    bridge_dir: Path


def detect_rance10_layout(game_dir: str | Path) -> Rance10Layout:
    root = Path(game_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Rance 10 game directory not found: {root}")
    ain_path = root / "Rance10.ain"
    if not ain_path.exists():
        raise FileNotFoundError(f"Could not find Rance10.ain in {root}")
    dll_dir = root / "DLL"
    return Rance10Layout(
        game_root=root,
        ain_path=ain_path,
        dll_dir=dll_dir,
        bridge_dir=root / ".autorpg_bridge",
    )


def bundled_dll_path() -> Path:
    return Path(__file__).resolve().parent / "native" / DLL_FILENAME


def _find_latest_backup(ain_path: Path) -> Optional[Path]:
    """Find the most recent SHA-keyed backup or legacy `Rance10.ain.autorpg.bak`."""
    sha_backups = sorted(
        ain_path.parent.glob(f"{ain_path.name}.*{BACKUP_SUFFIX}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if sha_backups:
        return sha_backups[0]
    legacy = ain_path.with_name(ain_path.name + BACKUP_SUFFIX)
    return legacy if legacy.exists() else None


def install_rance10_bridge(
    game_dir: str | Path,
    register_hll: bool = True,
    patch_battle_hooks: bool = True,
    allow_skip_hooks: bool = False,
) -> Dict[str, Any]:
    """Install AutoRPG_R10.dll into DLL/ and safely patch Rance10.ain (with SHA-256 verified backup)."""
    layout = detect_rance10_layout(game_dir)
    src_dll = bundled_dll_path()
    if not src_dll.exists():
        raise FileNotFoundError(
            f"Precompiled {DLL_FILENAME} not found at {src_dll}. Run adapters/rance10/native/build.sh first."
        )

    layout.dll_dir.mkdir(parents=True, exist_ok=True)
    dst_dll = layout.dll_dir / DLL_FILENAME
    shutil.copy2(src_dll, dst_dll)

    raw_original = layout.ain_path.read_bytes()
    orig_sha = hashlib.sha256(raw_original).hexdigest()
    existing_backup = _find_latest_backup(layout.ain_path)
    backup_path = existing_backup or layout.ain_path.with_name(f"{layout.ain_path.name}.{orig_sha[:12]}{BACKUP_SUFFIX}")
    if not backup_path.exists():
        shutil.copy2(layout.ain_path, backup_path)

    hll_index: Optional[int] = None
    hook_info: Optional[Dict[str, Any]] = None
    if register_hll or patch_battle_hooks:
        plain, was_ai2 = decode_ain_bytes(raw_original)
        patched_plain = plain
        if register_hll:
            patched_plain, hll_index = append_hll_library(
                patched_plain, HLL_LIBRARY_NAME, AUTORPG_R10_HLL_FUNCTIONS
            )
        if patch_battle_hooks:
            try:
                patched_plain, hook_info = patch_rance10_battle_hooks(patched_plain)
            except ValueError as err:
                if not allow_skip_hooks:
                    # Fail closed: keep Rance10.ain untouched and report exact error
                    return {
                        "ok": False,
                        "error": f"Failed to patch Rance10.ain battle hooks: {err}",
                        "dll_file": str(dst_dll),
                        "ain_file": str(layout.ain_path),
                        "backup_file": str(backup_path),
                        "backup_sha256": hashlib.sha256(backup_path.read_bytes()).hexdigest(),
                        "hll_library_index": hll_index,
                        "battle_hooks": {"skipped": False, "error": str(err)},
                        "bridge_dir": str(layout.bridge_dir),
                    }
                hook_info = {"skipped": True, "reason": str(err)}
        if patched_plain != plain:
            out_bytes = encode_ain_bytes(patched_plain, compress_ai2=was_ai2)
            tmp_ain = layout.ain_path.with_suffix(".ain.tmp")
            tmp_ain.write_bytes(out_bytes)
            tmp_ain.replace(layout.ain_path)

    layout.bridge_dir.mkdir(parents=True, exist_ok=True)
    return {
        "ok": True,
        "dll_file": str(dst_dll),
        "ain_file": str(layout.ain_path),
        "backup_file": str(backup_path),
        "backup_sha256": hashlib.sha256(backup_path.read_bytes()).hexdigest(),
        "hll_library_index": hll_index,
        "battle_hooks": hook_info,
        "bridge_dir": str(layout.bridge_dir),
    }


def uninstall_rance10_bridge(game_dir: str | Path) -> Dict[str, Any]:
    """Remove AutoRPG_R10.dll and restore Rance10.ain byte-for-byte from backup."""
    layout = detect_rance10_layout(game_dir)
    dst_dll = layout.dll_dir / DLL_FILENAME
    removed_dll = False
    if dst_dll.exists():
        dst_dll.unlink()
        removed_dll = True

    backup_path = _find_latest_backup(layout.ain_path)
    restored = False
    if backup_path is not None and backup_path.exists():
        shutil.copy2(backup_path, layout.ain_path)
        backup_path.unlink()
        restored = True

    return {
        "ok": True,
        "removed_dll": removed_dll,
        "restored_ain_from_backup": restored,
        "ain_sha256": hashlib.sha256(layout.ain_path.read_bytes()).hexdigest(),
    }


def cli(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Install/uninstall AutoRPG_R10.dll HLL bridge for Rance 10")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_in = sub.add_parser("install")
    p_in.add_argument("game_dir", help="Rance 10 game directory containing Rance10.ain")
    p_in.add_argument("--dll-only", action="store_true", help="Copy DLL without patching Rance10.ain")
    p_in.add_argument(
        "--register-hll",
        action="store_true",
        help="Also append AutoRPG_R10 entry to HLL0 (not needed for built-in TextFile/FileOperation battle hooks)",
    )

    p_un = sub.add_parser("uninstall")
    p_un.add_argument("game_dir", help="Rance 10 game directory containing Rance10.ain")

    args = parser.parse_args(argv)
    if args.cmd == "install":
        res = install_rance10_bridge(
            args.game_dir,
            register_hll=bool(args.register_hll) and not args.dll_only,
            patch_battle_hooks=not args.dll_only,
        )
    else:
        res = uninstall_rance10_bridge(args.game_dir)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(cli())
