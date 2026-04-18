import sys
sys.path.insert(0,'D:/xdh/LIDD-Net-FSASplus')
import torch
from torchvision.models import resnet50
from nanodet.model.arch import build_model
from nanodet.util import cfg, load_config
import argparse
from thop import profile

def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Convert .pth model to onnx.",
    )
    parser.add_argument("cfg", type=str, help="Path to .yml config file.")
    return parser.parse_args()

args = parse_args()
cfg_path = args.cfg
load_config(cfg, cfg_path)
config=cfg
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# 创建resnet50网络
model = build_model(config.model)
 
# 创建输入网络的tensor
#tensor = (torch.rand(1, 3, 192, 192),)
#summary(model,input_size=(3,192,192), device="cuda")

dummy_input = torch.randn(1, 3, 192, 192)#.to(device)
 
flops, params = profile(model, (dummy_input,))
 
print('FLOPs: ', flops, 'params: ', params)
 
print('FLOPs: %.2f M, params: %.2f M' % (flops / 1000000.0, params / 1000000.0))
# # 分析FLOPs
# flops = FlopCountAnalysis(model, tensor)
# print("FLOPs: ", flops.total())
 
# # 分析parameters
# print(summary)