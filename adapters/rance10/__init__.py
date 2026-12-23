"""Rance 10 (AliceSoft System 4.3) AIN v12 + native HLL DLL bridge package."""

from adapters.rance10.adapter import Rance10BridgeAdapter
from adapters.rance10.ain_inspector import build_battle_symbol_report
from adapters.rance10.ain_parser import (
    AinFile,
    AinHllFunction,
    append_hll_library,
    decode_ain_bytes,
    encode_ain_bytes,
    parse_ain,
    parse_ain_bytes,
)
from adapters.rance10.installer import (
    detect_rance10_layout,
    install_rance10_bridge,
    uninstall_rance10_bridge,
)

__all__ = [
    "AinFile",
    "AinHllFunction",
    "Rance10BridgeAdapter",
    "append_hll_library",
    "build_battle_symbol_report",
    "decode_ain_bytes",
    "detect_rance10_layout",
    "encode_ain_bytes",
    "install_rance10_bridge",
    "parse_ain",
    "parse_ain_bytes",
    "uninstall_rance10_bridge",
]
