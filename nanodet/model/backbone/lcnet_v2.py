import torch
import torch.nn as nn
import torch.nn.functional as F
from nanodet.model.module.activation import act_layers
import os

NET_CONFIG = {
    # in_channels, kernel_size, split_pw, use_se, use_shortcut
    "stage1": [64, 3, False, False, False],
    "stage2": [128, 3, False, False, False],
    "stage3": [256, 5, True, True, False],
    "stage4": [512, 5, False, False, True],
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
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride,
                 groups=1,
                 activation='HardSwish'):
        super(ConvBNLayer, self).__init__()
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(kernel_size - 1) // 2,
            groups=groups,
            bias=False)

        self.bn = nn.BatchNorm2d(out_channels)
 
        self.act = act_layers(activation)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class SEModule(nn.Module):
    def __init__(self, channel, reduction=4):
        super(SEModule, self).__init__()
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
        self.hardsigmoid = nn.Hardsigmoid()

    def forward(self, x):
        identity = x
        x = self.avg_pool(x)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.hardsigmoid(x)
        x = identity * x
        return x


class DepthwiseSeparable(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 stride,
                 dw_size=3,
                 split_pw=False,
                 use_se=False,
                 use_shortcut=False,
                 activation='HardSwish'):
        super(DepthwiseSeparable, self).__init__()
        self.in_channels = in_channels
        self.stride = stride
        self.dw_size = dw_size
        self.split_pw = split_pw
        self.use_se = use_se
        self.use_shortcut = True if use_shortcut and stride == 1 and in_channels == out_channels else False

        self.dw_conv = ConvBNLayer(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=dw_size,
            stride=stride,
            groups=in_channels,
            activation=activation)

        self.act = act_layers(activation)

        if use_se:
            self.se = SEModule(in_channels)

        if self.split_pw:
            pw_ratio = 0.5
            self.pw_conv_1 = ConvBNLayer(
                in_channels=in_channels,
                kernel_size=1,
                out_channels=int(out_channels * pw_ratio),
                stride=1,
                activation=activation)
            self.pw_conv_2 = ConvBNLayer(
                in_channels=int(out_channels * pw_ratio),
                kernel_size=1,
                out_channels=out_channels,
                stride=1,
                activation=activation)
        else:
            self.pw_conv = ConvBNLayer(
                in_channels=in_channels,
                kernel_size=1,
                out_channels=out_channels,
                stride=1,
                activation=activation)

    def forward(self, x):
        x = self.dw_conv(x)
        input_x = x

        if self.use_se:
            x = self.se(x)
        if self.split_pw:
            x = self.pw_conv_1(x)
            x = self.pw_conv_2(x)
        else:
            x = self.pw_conv(x)
        if self.use_shortcut:
            x = x + input_x
        return x

class PPLCNet_v2(nn.Module):
    def __init__(self,
                 model_size=0.5,
                 activation="HardSwish",
                 depth=[2, 2, 6, 2],
                 pretrain=False):
        super(PPLCNet_v2, self).__init__()
        self.scale = model_size
        self.stem = nn.Sequential(*[
            ConvBNLayer(
                in_channels=3,
                kernel_size=3,
                out_channels=make_divisible(32 * self.scale),
                stride=2,
                activation=activation),
            DepthwiseSeparable(
                in_channels=make_divisible(32 * self.scale),
                out_channels=make_divisible(64 * self.scale),
                stride=1,
                dw_size=3,
                activation=activation)
        ])

        # stages
        self.stages = nn.ModuleList()
        for depth_idx, k in enumerate(NET_CONFIG):
            in_channels, kernel_size, split_pw, use_se, use_shortcut = NET_CONFIG[
                k]
            self.stages.append(
                nn.Sequential(*[
                    DepthwiseSeparable(
                        in_channels=make_divisible((in_channels if i == 0 else
                                                    in_channels * 2) * self.scale),
                        out_channels=make_divisible(in_channels * 2 * self.scale),
                        stride=2 if i == 0 else 1,
                        dw_size=kernel_size,
                        split_pw=split_pw,
                        use_se=use_se,
                        use_shortcut=use_shortcut,
                        activation=activation)
                    for i in range(depth[depth_idx])
                ]))

        self._initialize_weights(pretrain=pretrain)

    def forward(self, x):
        output = []
        first_stage = True
        x = self.stem(x)

        for stage in self.stages:
            x = stage(x)
            if first_stage:
                first_stage = False
                continue
            output.append(x)

        return tuple(output)

    def _initialize_weights(self, pretrain=False):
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
            pretrained_path = "./model/pretrained_model/lcnetv4/lcnetv4_{}x_{}_pretrained_with_coco2017.pth".format(self.scale, act[self.activation])
            if os.path.exists(pretrained_path):
                pretrained_state_dict = torch.load(pretrained_path, map_location=lambda storage, loc: storage)
                print("=> loading pretrained model {}".format(pretrained_path))
                self.load_state_dict(pretrained_state_dict, strict=False)
            else:
                print("=> failed load pretrained model {}".format(pretrained_path))

if __name__ == '__main__':
    model = PPLCNet_v2(model_size=0.5, out_stages = (2, 3, 4), activation="LeakyReLU", depth=[2, 2, 6, 2], pretrain=False)
    imgs = torch.randn(2, 3, 416, 416)
    feat = model(imgs)
    print(feat[0].shape,feat[1].shape,feat[2].shape)