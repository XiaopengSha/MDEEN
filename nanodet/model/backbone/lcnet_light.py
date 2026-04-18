import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from ..module.activation import act_layers
import cv2

__all__ = [
    "PPLCNet_light"
]

NET_CONFIG = {
    # k, in_c, out_c, s, use_se
    "blocks2": [[3, 16, 32, 1, False]],  
    "blocks3": [[3, 32, 64, 2, False], [3, 64, 64, 1, False]],
    "blocks4": [[3, 64, 128, 2, False], [3, 128, 128, 1, False]],
    "blocks5": [[3, 128, 256, 2, False], [5, 256, 256, 1, False],
                [5, 256, 256, 1, False], [5, 256, 256, 1, False],
                [5, 256, 256, 1, False], [5, 256, 256, 1, False]],
    "blocks6": [[5, 256, 512, 2, True], [5, 512, 512, 1, True]]
}


def make_divisible(v, divisor=8, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class ConvBNLayer(nn.Module):
    def __init__(self,
                 num_channels,
                 filter_size,
                 num_filters,
                 stride,
                 num_groups=1, 
                 activation='HardSwish'):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels=num_channels,
            out_channels=num_filters,
            kernel_size=filter_size,
            stride=stride,
            padding=(filter_size - 1) // 2,
            groups=num_groups,
            bias=False)

        self.bn = nn.BatchNorm2d(
            num_filters
        )
        self.act = act_layers(activation) 

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class DepthwiseSeparable(nn.Module):
    def __init__(self,
                 num_channels,
                 num_filters,
                 stride,
                 dw_size=3,
                 use_se=False,
                 activation='HardSwish',
                 se_activation="HardSigmoid"):
        super().__init__()
        self.use_se = use_se
        self.dw_conv = ConvBNLayer(
            num_channels=num_channels,
            num_filters=num_channels,
            filter_size=3,
            stride=stride,
            num_groups=num_channels,
            activation=activation)
        if dw_size==5:
            self.dw_conv1 = ConvBNLayer(
                num_channels=num_channels,
                num_filters=num_channels,
                filter_size=3,
                stride=1,
                num_groups=num_channels,
                activation=activation)
        else:
            self.dw_conv1 = None
            
        if use_se:
            self.se = SEModule(num_channels, se_activation=se_activation)
        
        self.pw_conv = ConvBNLayer(
            num_channels=num_channels,
            filter_size=1,
            num_filters=num_filters,
            stride=1,
            activation=activation)

    def forward(self, x):
        x = self.dw_conv(x)
        if self.dw_conv1 != None:
            x = self.dw_conv1(x)
        if self.use_se:
            x = self.se(x)
        x = self.pw_conv(x)
        return x


class SEModule(nn.Module):
    def __init__(self, channel, reduction=4, se_activation="HardSigmoid"):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1 = nn.Conv2d(
            in_channels=channel,
            out_channels=channel // reduction,
            kernel_size=1,
            stride=1,
            padding=0)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(
            in_channels=channel // reduction,
            out_channels=channel,
            kernel_size=1,
            stride=1,
            padding=0)
        
        self.se_act = act_layers(se_activation)  

    def forward(self, x):
        identity = x
        x = self.avg_pool(x)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.se_act(x)
        x = torch.mul(identity, x)
        return x


class PPLCNet_light(nn.Module):
    def __init__(self,
                 model_size=1.0,
                 activation="HardSwish",
                 pretrain=True,
                 se_activation="HardSigmoid"
        ):
        super().__init__()
        self.scale = model_size
        self.activation = activation
        self.conv1 = ConvBNLayer(
            num_channels=3,
            filter_size=3,
            num_filters=make_divisible(16 * model_size),
            stride=2,
            activation=activation)

        self.blocks2 = nn.Sequential(*[
            DepthwiseSeparable(
                num_channels=make_divisible(in_c * self.scale),
                num_filters=make_divisible(out_c * self.scale),
                dw_size=k,
                stride=s,
                use_se=se,
                activation=activation,
                se_activation=se_activation)
            for i, (k, in_c, out_c, s, se) in enumerate(NET_CONFIG["blocks2"])
        ])

        self.blocks3 = nn.Sequential(*[
            DepthwiseSeparable(
                num_channels=make_divisible(in_c * self.scale),
                num_filters=make_divisible(out_c * self.scale),
                dw_size=k,
                stride=s,
                use_se=se,
                activation=activation,
                se_activation=se_activation)
            for i, (k, in_c, out_c, s, se) in enumerate(NET_CONFIG["blocks3"])
        ])

        self.blocks4 = nn.Sequential(*[
            DepthwiseSeparable(
                num_channels=make_divisible(in_c * self.scale),
                num_filters=make_divisible(out_c * self.scale),
                dw_size=k,
                stride=s,
                use_se=se,
                activation=activation,
                se_activation=se_activation)
            for i, (k, in_c, out_c, s, se) in enumerate(NET_CONFIG["blocks4"])
        ])

        self.blocks5 = nn.Sequential(*[
            DepthwiseSeparable(
                num_channels=make_divisible(in_c * self.scale),
                num_filters=make_divisible(out_c * self.scale),
                dw_size=k,
                stride=s,
                use_se=se,
                activation=activation,
                se_activation=se_activation)
            for i, (k, in_c, out_c, s, se) in enumerate(NET_CONFIG["blocks5"])
        ])

        self.blocks6 = nn.Sequential(*[
            DepthwiseSeparable(
                num_channels=make_divisible(in_c * self.scale),
                num_filters=make_divisible(out_c * self.scale),
                dw_size=k,
                stride=s,
                use_se=se,
                activation=activation,
                se_activation=se_activation)
            for i, (k, in_c, out_c, s, se) in enumerate(NET_CONFIG["blocks6"])
        ])
        
        self._initialize_weights(pretrain=pretrain)

    def forward(self, x):
        # print("x:", x.shape)
        output = []
        x = self.conv1(x)

        x = self.blocks2(x)
        x = self.blocks3(x)
        x = self.blocks4(x)
        # print("3:", x.shape)
        output.append(x)
        x = self.blocks5(x)
        # print("4:", x.shape)
        output.append(x)
        x = self.blocks6(x)
        # print("5:", x.shape)
        output.append(x)
        
        return tuple(output)


    def _initialize_weights(self, pretrain=True):
        print("init weights...")
        for name, m in self.named_modules():
            if isinstance(m, nn.Conv2d):
                if "first" in name:
                    nn.init.normal_(m.weight, 0, 0.01)
                else:
                    nn.init.normal_(m.weight, 0, 1.0 / m.weight.shape[1])
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0001)
                nn.init.constant_(m.running_mean, 0)
        if pretrain:
            act = dict(HardSwish='hswish', LeakyReLU='leakyrelu')
            pretrained_path = "./model/pretrained_model/lcnet_{}x_{}_pretrained_with_coco2017.pth".format(self.scale, act[self.activation])
            if os.path.exists(pretrained_path):
                pretrained_state_dict = torch.load(pretrained_path, map_location=lambda storage, loc: storage)
                print("=> loading pretrained model {}".format(pretrained_path))
                self.load_state_dict(pretrained_state_dict, strict=False)
            else:
                print("=> failed load pretrained model {}".format(pretrained_path))
