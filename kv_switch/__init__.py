"""kv-switch: switch to a bigger model mid-conversation by translating the smaller model's KV cache."""
from .maps import check_compatible, fit_maps, layer_alignment, load_maps, translate_cache
from .switcher import Switcher

__all__ = ["Switcher", "fit_maps", "translate_cache", "check_compatible", "load_maps", "layer_alignment"]
__version__ = "0.2.0"
