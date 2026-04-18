import os
import cv2
import torch
from nanodet.util import cfg, load_config, Logger
from demo.demo import Predictor
import time
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"]="0"

device = torch.device('cuda')
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


config_path = 'config/m_416_LCNet_1.0x_light_loss.yml'
model_path = 'yolov5s.pt'
image_path = 'demo/onnx_demo/test.jpg'
load_config(cfg, config_path)
logger = Logger(-1, use_tensorboard=False)


predictor = Predictor(cfg, model_path, logger, device=device)
start = time.time()
meta, res = predictor.inference(image_path)
end = time.time()
print('infer_time:', end-start)