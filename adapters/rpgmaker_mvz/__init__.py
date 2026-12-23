"""Universal RPG Maker MV / MZ bridge adapter and safe plugin installer."""

from adapters.rpgmaker_mvz.adapter import RPGMakerBridgeAdapter
from adapters.rpgmaker_mvz.installer import detect_rpgmaker_layout, install_plugin, uninstall_plugin
from adapters.rpgmaker_mvz.web_bridge import start_web_bridge_server

__all__ = [
    "RPGMakerBridgeAdapter",
    "detect_rpgmaker_layout",
    "install_plugin",
    "uninstall_plugin",
    "start_web_bridge_server",
]
