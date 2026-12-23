"""CLI inspector to extract a lightweight battle-symbol report from any local Rance10.ain.

Usage:
    python -m adapters.rance10.ain_inspector "C:\\Path\\To\\Rance10.ain" --out rance10_symbols.json

Exports ONLY struct/global/function signatures and HLL table info (no copyrighted story text),
so version-specific battle hooks can be generated accurately for any Rance 10 edition/patch.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from adapters.rance10.ain_parser import AinFile, parse_ain

BATTLE_KEYWORDS = re.compile(
    r"(battle|combat|selector|ap|hp|buff|debuff|status|state|skill|card|party|enemy|troop|bonus|"
    r"rank|combo|shield|guard|turn|action|param|unit|player|monster|"
    r"戦闘|戦場|選択|部隊|味方|敵|状態|異常|スキル|カード|行動|攻撃|防御|回復|支援|加算|補正|倍率|レベル|"
    r"战斗|战场|选择|部队|敌|状态|异常|技能|卡片|行动|攻击|回复|加成|等级|护盾|连击|回合|★)",
    re.IGNORECASE,
)


def build_battle_symbol_report(ain: AinFile, max_functions: int = 350) -> Dict[str, Any]:
    """Extract battle, troop-bonus, buff, card/skill, and HLL symbols from a parsed AIN v12 file."""
    struct_names = [s.name for s in ain.structures]

    matched_structs = []
    for st in ain.structures:
        if BATTLE_KEYWORDS.search(st.name):
            matched_structs.append(
                {
                    "index": st.index,
                    "name": st.name,
                    "members": [
                        {
                            "index": m.index,
                            "name": m.name,
                            "type": m.var_type.format(struct_names),
                        }
                        for m in st.members
                    ],
                }
            )

    matched_globals = []
    for g in ain.globals:
        tstr = g.var_type.format(struct_names)
        if BATTLE_KEYWORDS.search(g.name) or BATTLE_KEYWORDS.search(tstr):
            matched_globals.append(
                {
                    "index": g.index,
                    "hex_index": hex(g.index),
                    "name": g.name,
                    "type": tstr,
                }
            )

    matched_functions = []
    for fn in ain.functions:
        if BATTLE_KEYWORDS.search(fn.name):
            matched_functions.append(
                {
                    "index": fn.index,
                    "hex_index": hex(fn.index),
                    "address": hex(fn.address),
                    "name": fn.name,
                    "return_type": fn.return_type.format(struct_names),
                    "args": [
                        {"name": v.name, "type": v.var_type.format(struct_names)}
                        for v in fn.vars[: fn.nr_args]
                    ],
                }
            )
            if len(matched_functions) >= max_functions:
                break

    return {
        "ain_version": ain.version,
        "was_ai2_compressed": ain.was_ai2,
        "detected_encoding": ain.encoding,
        "source_sha256": ain.source_sha256,
        "plain_sha256": ain.plain_sha256,
        "code_size": ain.code_size,
        "totals": {
            "functions": len(ain.functions),
            "globals": len(ain.globals),
            "structures": len(ain.structures),
            "hll_libraries": len(ain.hll_libraries),
        },
        "sections": {k: [start, end] for k, (start, end) in ain.sections.items()},
        "hll_libraries": [
            {"index": lib.index, "name": lib.name, "fn_count": len(lib.functions)}
            for lib in ain.hll_libraries
        ],
        "battle_globals": matched_globals,
        "battle_structs": matched_structs,
        "battle_functions": matched_functions,
    }


def cli(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect a Rance10.ain file and export battle/troop-bonus/buff symbols."
    )
    parser.add_argument("ain_path", help="Path to Rance10.ain")
    parser.add_argument(
        "--encoding",
        choices=["gbk", "cp932"],
        default=None,
        help="Override auto-detected string encoding",
    )
    parser.add_argument(
        "--out",
        default="rance10_battle_symbols.json",
        help="Output JSON report path (use '-' for stdout)",
    )
    args = parser.parse_args(argv)

    ain = parse_ain(args.ain_path, encoding=args.encoding)
    report = build_battle_symbol_report(ain)
    text = json.dumps(report, ensure_ascii=False, indent=2)

    if args.out == "-":
        print(text)
    else:
        out_path = Path(args.out)
        out_path.write_text(text, encoding="utf-8")
        print(
            f"[OK] Inspected Rance10.ain (v{ain.version}, encoding={ain.encoding}, "
            f"sha256={ain.source_sha256[:12]}...)\n"
            f"     Found {len(report['battle_globals'])} battle globals, "
            f"{len(report['battle_structs'])} battle structs, "
            f"{len(report['battle_functions'])} battle functions, "
            f"{len(report['hll_libraries'])} HLL libs.\n"
            f"     Saved report to: {out_path.resolve()}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(cli())
