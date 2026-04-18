import copy

from .gfl_head import GFLHead
from .nanodet_head import NanoDetHead
from .nanodet_plus_head import NanoDetPlusHead
from .simple_conv_head import SimpleConvHead
from .nanodet_plus_head_light import NanoDetPlusHead_light
from .simple_conv_head_GFLv2 import SimpleConvHead_GFLv2

def build_head(cfg):
    head_cfg = copy.deepcopy(cfg)
    name = head_cfg.pop("name")
    if name == "GFLHead":
        return GFLHead(**head_cfg)
    elif name == "NanoDetHead":
        return NanoDetHead(**head_cfg)
    elif name == "NanoDetPlusHead":
        return NanoDetPlusHead(**head_cfg)
    elif name == "SimpleConvHead":
        return SimpleConvHead(**head_cfg)
    elif name == "NanoDetPlusHead_light":
        return NanoDetPlusHead_light(**head_cfg)
    elif name == "SimpleConvHead_GFLv2":
        return SimpleConvHead_GFLv2(**head_cfg)
    else:
        raise NotImplementedError
