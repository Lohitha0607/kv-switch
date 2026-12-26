"""kv-switch: switch to a bigger model mid-conversation by translating the smaller model's KV cache."""
from .maps import check_compatible, fit_maps, translate_cache
from .switcher import Switcher

__all__ = ["Switcher", "fit_maps", "translate_cache", "check_compatible"]
__version__ = "0.1.0"
