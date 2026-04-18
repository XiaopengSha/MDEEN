import torch
import torch.nn as nn
from torchinfo import summary
from thop import profile, clever_format
import torch.distributed as dist
from pytorch_lightning import LightningModule
from pytorch_lightning.utilities import rank_zero_only

from nanodet.data.batch_process import stack_batch_img
from nanodet.optim import build_optimizer
from nanodet.util import (
    NanoDetLightningLogger,
    cfg,
    convert_old_model,
    env_utils,
    load_config,
    load_model_weight,
    mkdir,
)
import yaml

from nanodet.model.arch import build_model
from nanodet.model.weight_averager import build_weight_averager

def calculate_model_params_flops(model, input_size=(96, 3, 192, 192)):
    """
    计算模型的参数量和FLOPs
    
    Args:
        model: PyTorch模型
        input_size: 输入张量形状 (batch_size, channels, height, width)
    """
    print("=" * 50)
    print("模型参数量和FLOPs计算")
    print("=" * 50)
    
    # 设置模型为评估模式
    model.eval()
    
    # 1. 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"不可训练参数量: {total_params - trainable_params:,}")
    
    # 2. 计算FLOPs
    device = next(model.parameters()).device
    dummy_input = torch.randn(input_size).to(device)
    
    flops, params = profile(model, inputs=(dummy_input,), verbose=False)
    flops_formatted, params_formatted = clever_format([flops, params], "%.3f")
    
    print(f"FLOPs: {flops_formatted}")
    print(f"参数量: {params_formatted}")

class my_model(nn.Module):
     def __init__(self, cfg):
        super(my_model, self).__init__()
        #self.cfg = cfg
        self.model = build_model(cfg.model)
     def forward(self, x):
        x = self.model(x)
        return x
    

if __name__ == "__main__":
    config_path = 'config/nanodet-plus-m_shufflite.yml'
    load_config(cfg,config_path)
    # with open(config_path, 'r') as f:
    #     cfg = yaml.safe_load(f)
    # 创建模型实例
    model = my_model(cfg)
    
    # 设置输入尺寸 (batch_size, channels, height, width)
    # 请根据您的数据集修改这个值
    input_size = (1, 3, 192, 192)
    
    # 计算参数量和FLOPs
    calculate_model_params_flops(model, input_size)