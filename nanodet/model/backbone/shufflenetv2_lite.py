import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
import torch.nn.functional as F
from ..module.activation import act_layers
from ..module.ODConv import *

import torch.nn.functional as F

from typing import List
from math import log

import numbers
from einops import rearrange

from timm.layers import  DropPath
model_urls = {
    "shufflenetv2_0.5x": "https://download.pytorch.org/models/shufflenetv2_x0.5-f707e7126e.pth",  # noqa: E501
    "shufflenetv2_1.0x": "https://download.pytorch.org/models/shufflenetv2_x1-5666bf0f80.pth",  # noqa: E501
    "shufflenetv2_1.5x": None,
    "shufflenetv2_2.0x": None,
}
def channel_shuffle(x, groups):
    # type: (torch.Tensor, int) -> torch.Tensor
    batchsize, num_channels, height, width = x.data.size()
    channels_per_group = num_channels // groups

    # reshape
    x = x.view(batchsize, groups, channels_per_group, height, width)

    x = torch.transpose(x, 1, 2).contiguous()

    # flatten
    x = x.view(batchsize, -1, height, width)

    return x

class ShuffleBlock(nn.Module):
    def __init__(self, groups=2):
        super(ShuffleBlock, self).__init__()
        self.groups = groups

    def forward(self, x):
        '''Channel shuffle: [N,C,H,W] -> [N,g,C/g,H,W] -> [N,C/g,g,H,w] -> [N,C,H,W]'''
        N, C, H, W = x.size()

        # print(x.view(N, g, C // g, H, W))
        g = self.groups
        return x.view(N, g, C // g, H, W).permute(0, 2, 1, 3, 4).reshape(N, C, H, W)


class SplitBlock(nn.Module):
    def __init__(self, ratio=(3 / 8)):
        super(SplitBlock, self).__init__()
        self.ratio = ratio

    def forward(self, x):

        ## AugshuffleNet的分割方式，为了实现channel crossover,输入通道提前被分割成3份。
        if self.ratio != 0.5:

            c = x.size(1)
            c1 = int(c * self.ratio)
            c2 = c3 = int(c * ((1 - self.ratio) / 2))
            out = torch.split(x, [c1, c2, c3], dim=1)

        ## ShuffleNetV2的分割方式，分成两半
        else:
            out = torch.chunk(x, 2, dim=1)
        return out

class SplitMidBlock(nn.Module):
    def __init__(self, ratio=(1 / 4)):
        super(SplitMidBlock, self).__init__()
        self.ratio = ratio

    def forward(self, x):

        ## AugshuffleNet的分割方式，为了实现channel crossover,输入通道提前被分割成3份。
        if self.ratio != 0.5:

            c = x.size(1)
            c1 = c2 = c3 = c4 = int(c * self.ratio)
            out = torch.split(x, [c1, c2, c3, c4], dim=1)

        ## ShuffleNetV2的分割方式，分成两半
        else:
            out = torch.chunk(x, 2, dim=1)
        return out

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, split_ratio=(3 / 8), activation="ReLU"):

        super(BasicBlock, self).__init__()

        if not (1 <= stride <= 3):
            raise ValueError("illegal stride value")
        self.stride = stride

        self.split_ratio = split_ratio
        self.split = SplitBlock(split_ratio)

        branch_features = out_channels // 2
        # assert (self.stride != 1) or (in_channels == branch_features << 1)
        cin = int(in_channels * split_ratio)  # 计算出分离后的通道数

        if self.stride > 1:
            self.conv3 = nn.Conv2d(
                int(0.5 * in_channels),
                int(0.5 * in_channels),
                kernel_size=3,
                stride=self.stride,
                padding=1,
                bias=False,
                groups=int(0.5 * in_channels),
            )
            self.bn3 = nn.BatchNorm2d(int(0.5 * in_channels))
            self.conv4 = DOConv2d(
                int(0.5 * in_channels), branch_features, kernel_size=1, bias=False
            )
            self.bn4 = nn.BatchNorm2d(branch_features)
            # act_layers(activation),

        self.conv0 = nn.Conv2d(
                cin,
                cin,
                kernel_size=1,
                bias=False,
            )
        self.bn0 = nn.BatchNorm2d(cin)
        # act_layers(activation),
        self.conv1 = nn.Conv2d(
            cin,
            cin,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
            groups=cin,
        )
        self.bn1 = nn.BatchNorm2d(cin)
        self.SimAM = SimAM()
        self.se = SELayer(in_channels // 2)
        self.conv2 = DOConv2d(
            int(0.5 * in_channels) if (self.stride > 1) else branch_features,
            branch_features,
            kernel_size=1,
            # groups=int(0.5 * in_channels) if (self.stride > 1) else branch_features,
            stride=self.stride,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(branch_features)
        # act_layers(activation),
        self.midconv = DOConv2d(
                cin,
                in_channels // 2,
                kernel_size=1,
                bias=False,
            )
        self.shuffle = ShuffleBlock(4)
       # self.CA = CoordAtt(cin)
        # self.shuffle = ShuffleBlock(2)
        # self.shuffle = ShuffleBlock(2) if self.split_ratio < 0.5 else ShuffleBlock(2)

    def depthwise_conv(i, o, kernel_size, stride=1, padding=0, bias=False):
        return nn.Conv2d(i, o, kernel_size, stride, padding, bias=bias, groups=i)

    def forward(self, x):
        ## Augmented Shuffle Block in AugShuffleNet
        if self.stride == 1:
            assert self.split_ratio < 0.5

            x1, x2, x3 = self.split(x)
            out = self.bn0(self.conv0(x1))
            out = self.bn1(self.conv1(out))
            c1, c2 = torch.chunk(out, 2, 1)
            out = torch.cat([c2, x2], 1)
            out = self.SimAM(out)
            out = F.relu(self.bn2(self.conv2(out)))
            m1 = self.midconv(x1)
            out = out + m1

            out = torch.cat([out, x3, c1], dim=1)
            # print(out.size())
            out = channel_shuffle(out, 4)
            # print("一个1号block")
            # print(out.size())

        else:
            assert self.split_ratio < 0.5

            x1, x2, x3 = self.split(x)
            out1 = self.bn0(self.conv0(x1))
            out1 = self.bn1(self.conv1(out1))
            c1, c2 = torch.chunk(out1, 2, 1)
            out1 = torch.cat([c2, x2], 1)
            out1 = self.SimAM(out1)
            out1 = F.relu(self.bn2(self.conv2(out1)))

            out2 = torch.cat([x3, c1], dim=1)

            out2 = self.bn3(self.conv3(out2))
            out2 = F.relu(self.bn4(self.conv4(out2)))
            # print(out2.size())
            out = torch.cat([out1, out2], dim=1)
            # print(out.size())
            out = channel_shuffle(out, 4)
            # print("一个2号block")
            # print(out.size())
        return out


class ShuffleNetV2_lite(nn.Module):
    def __init__(
            self,
            model_size="1.5x",
            out_stages=(2, 3, 4),
            with_last_conv=False,
            kernal_size=3,
            activation="ReLU",
            pretrain=True,
    ):
        super(ShuffleNetV2_lite, self).__init__()
        # out_stages can only be a subset of (2, 3, 4)
        assert set(out_stages).issubset((2, 3, 4))

        print("model size is ", model_size)
        self.split = SplitMidBlock(0.25)
        self.stage_repeats = [5, 15, 5]
        self.model_size = model_size
        self.out_stages = out_stages
        self.with_last_conv = with_last_conv
        self.kernal_size = kernal_size
        self.activation = activation
        if model_size == "0.5x":
            self._stage_out_channels = [24, 48, 96, 192, 1024]
        # elif model_size == "1.0x":
        #     self._stage_out_channels = [24, 116, 232, 464, 1024]
        elif model_size == "1.0x":
            self._stage_out_channels = [32, 128, 256, 512, 1024]
        elif model_size == "1.5x":
            self._stage_out_channels = [24, 176, 352, 704, 1024]
        elif model_size == "2.0x":
            self._stage_out_channels = [24, 244, 488, 976, 2048]
        else:
            raise NotImplementedError

        # building first layer
        input_channels = 3
        output_channels = self._stage_out_channels[0]
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, 2, 1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )
        input_channels = output_channels

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # print(input_channels)
        # self.SE = SEModule(input_channels)
        # self.pcaa = PCAA(input_channels)
        self.efem1 = FSASDFFN(input_channels)
        self.efem2 = FSASDFFN(self._stage_out_channels[-4])
        self.efem3 = FSASDFFN(self._stage_out_channels[-3])
        self.branch2 = nn.Sequential(
            BasicBlock(
                input_channels, self._stage_out_channels[-4], 2, split_ratio=3 / 8, activation=activation
            ),
            BasicBlock(
                self._stage_out_channels[-4], self._stage_out_channels[-4], 1, split_ratio=3 / 8, activation=activation
            ),
            BasicBlock(
                self._stage_out_channels[-4], self._stage_out_channels[-4], 1, split_ratio=3 / 8, activation=activation
            ),
            BasicBlock(
                self._stage_out_channels[-4], self._stage_out_channels[-4], 1, split_ratio=3 / 8, activation=activation
            ),

        )
        # self.SE = SEModule(self._stage_out_channels[-4])

        self.branch3 = nn.Sequential(
            BasicBlock(
                self._stage_out_channels[-4], self._stage_out_channels[-3], 2, split_ratio=3 / 8, activation=activation
            ),
            BasicBlock(
                self._stage_out_channels[-3], self._stage_out_channels[-3], 1, split_ratio=3 / 8, activation=activation
            ),
            BasicBlock(
                self._stage_out_channels[-3], self._stage_out_channels[-3], 1, split_ratio=3 / 8, activation=activation
            ),
            BasicBlock(
                self._stage_out_channels[-3], self._stage_out_channels[-3], 1, split_ratio=3 / 8, activation=activation
            ),
            BasicBlock(
                self._stage_out_channels[-3], self._stage_out_channels[-3], 1, split_ratio=3 / 8, activation=activation
            ),
            BasicBlock(
                self._stage_out_channels[-3], self._stage_out_channels[-3], 1, split_ratio=3 / 8, activation=activation
            ),
            BasicBlock(
                self._stage_out_channels[-3], self._stage_out_channels[-3], 1, split_ratio=3 / 8, activation=activation
            ),
            BasicBlock(
                self._stage_out_channels[-3], self._stage_out_channels[-3], 1, split_ratio=3 / 8, activation=activation
            ),

        )
        # self.SE = SEModule(self._stage_out_channels[-3])
        self.branch4 = nn.Sequential(
            BasicBlock(
                self._stage_out_channels[-3], self._stage_out_channels[-2], 2, split_ratio=3 / 8, activation=activation
            ),
            BasicBlock(
                self._stage_out_channels[-2], self._stage_out_channels[-2], 1, split_ratio=3 / 8, activation=activation
            ),
            BasicBlock(
                self._stage_out_channels[-2], self._stage_out_channels[-2], 1, split_ratio=3 / 8, activation=activation
            ),
            BasicBlock(
                self._stage_out_channels[-2], self._stage_out_channels[-2], 1, split_ratio=3 / 8, activation=activation
            ),

        )
        self.msffm = MSFFM(self._stage_out_channels[-2], self._stage_out_channels[-2])

        if self.with_last_conv:
            conv5 = nn.Sequential(
                nn.Conv2d(self._stage_out_channels[-2], self._stage_out_channels[-1], 1, 1, 0, bias=False),
                nn.BatchNorm2d(self._stage_out_channels[-1]),
                nn.ReLU(inplace=True),
            )
            self.stage4.add_module("conv5", conv5)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        output = []
        x = self.branch2(x)
        x = self.efem2(x)
        output.append(x)
        x = self.branch3(x)
        x = self.efem3(x)
        output.append(x)
        x = self.branch4(x)
        x = self.msffm(x)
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
            url = model_urls["shufflenetv2_{}".format(self.model_size)]
            if url is not None:
                pretrained_state_dict = model_zoo.load_url(url)
                print("=> loading pretrained model {}".format(url))
                self.load_state_dict(pretrained_state_dict, strict=False)


class SimAM(torch.nn.Module):
    def __init__(self, e_lambda=1e-4):
        super(SimAM, self).__init__()

        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda
        #print(e_lambda)
    def __repr__(self):
        s = self.__class__.__name__ + '('
        s += ('lambda=%f)' % self.e_lambda)
        return s

    @staticmethod
    def get_module_name():
        return "simam"

    def forward(self, x):
        b, c, h, w = x.size()

        n = w * h - 1

        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        # print(self.activaton(y))
        return x * self.activaton(y)



class TridentBlock(nn.Module):
    def __init__(self, c1, c2, stride=1, c=False, e=0.5, padding=[1, 2, 3], dilate=[1, 2, 3], bias=False):
        super(TridentBlock, self).__init__()
        self.stride = stride
        self.c = c
        c_ = int(c2 * e)
        self.padding = padding
        self.dilate = dilate
        self.share_weightconv1 = nn.Parameter(torch.Tensor(c_, c1, 1, 1))
        self.share_weightconv2 = nn.Parameter(torch.Tensor(c2, c_, 3, 3))

        self.bn1 = nn.BatchNorm2d(c_)
        self.bn2 = nn.BatchNorm2d(c2)

        self.act = nn.SiLU()

        nn.init.kaiming_uniform_(self.share_weightconv1, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.share_weightconv2, nonlinearity="relu")

        if bias:
            self.bias = nn.Parameter(torch.Tensor(c2))
        else:
            self.bias = None

        if self.bias is not None:
            nn.init.constant_(self.bias, 0)

    def forward_for_small(self, x):
        residual = x
        out = nn.functional.conv2d(x, self.share_weightconv1, bias=self.bias)
        out = self.bn1(out)
        out = self.act(out)

        out = nn.functional.conv2d(out, self.share_weightconv2, bias=self.bias, stride=self.stride, padding=self.padding[0],
                                   dilation=self.dilate[0])
        out = self.bn2(out)
        out += residual
        out = self.act(out)

        return out

    def forward_for_middle(self, x):
        residual = x
        out = nn.functional.conv2d(x, self.share_weightconv1, bias=self.bias)
        out = self.bn1(out)
        out = self.act(out)

        out = nn.functional.conv2d(out, self.share_weightconv2, bias=self.bias, stride=self.stride, padding=self.padding[1],
                                   dilation=self.dilate[1])
        out = self.bn2(out)
        out += residual
        out = self.act(out)

        return out

    def forward_for_big(self, x):
        residual = x
        out = nn.functional.conv2d(x, self.share_weightconv1, bias=self.bias)
        out = self.bn1(out)
        out = self.act(out)

        out = nn.functional.conv2d(out, self.share_weightconv2, bias=self.bias, stride=self.stride, padding=self.padding[2],
                                   dilation=self.dilate[2])
        out = self.bn2(out)
        out += residual
        out = self.act(out)

        return out

    def forward(self, x):
        xm = x
        base_feat = []
        if self.c is not False:
            x1 = self.forward_for_small(x)
            x2 = self.forward_for_middle(x)
            x3 = self.forward_for_big(x)
        else:
            x1 = self.forward_for_small(xm[0])
            x2 = self.forward_for_middle(xm[1])
            x3 = self.forward_for_big(xm[2])

        base_feat.append(x1)
        base_feat.append(x2)
        base_feat.append(x3)

        return base_feat

class MSFFM(nn.Module):
    def __init__(self, c1, c2, n=1, e=0.5, stride=1):
        super(MSFFM, self).__init__()
        c = True
        layers = []
        layers.append(TridentBlock(c1, c2, stride=stride, c=c, e=e))
        c1 = c2
        c_ = c1 // 16
        for i in range(1, n):
            layers.append(TridentBlock(c1, c2))
        self.layer = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

        self.mean = nn.AdaptiveAvgPool2d((1, 1))  # (1,1)means ouput_dim
        self.conv1 = DOConv2d(c1, c_, 1, 1)
        self.conv2 = DOConv2d(c_, c2, 1, 1)
    def forward(self, x):
        out = self.layer(x)
        size = x.shape[2:]
        image_features = self.mean(x)
        image_features = self.conv1(image_features)
        image_features = F.upsample(image_features, size=size, mode='bilinear')
        image_features = self.conv2(image_features)
        out = out[0] + out[1] + out[2] + image_features + x
        out = self.act(self.bn(out))
        return out

class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

def patch_split(input, bin_size):
    """
    b c (bh rh) (bw rw) -> b (bh bw) rh rw c
    """
    B, C, H, W = input.size()
    bin_num_h = bin_size[0]
    bin_num_w = bin_size[1]
    rH = H // bin_num_h
    rW = W // bin_num_w
    out = input.view(B, C, bin_num_h, rH, bin_num_w, rW)
    out = out.permute(0, 2, 4, 3, 5, 1).contiguous()  # [B, bin_num_h, bin_num_w, rH, rW, C]
    out = out.view(B, -1, rH, rW, C)  # [B, bin_num_h * bin_num_w, rH, rW, C]
    return out


def patch_recover(input, bin_size):
    """
    b (bh bw) rh rw c -> b c (bh rh) (bw rw)
    """
    B, N, rH, rW, C = input.size()
    bin_num_h = bin_size[0]
    bin_num_w = bin_size[1]
    H = rH * bin_num_h
    W = rW * bin_num_w
    out = input.view(B, bin_num_h, bin_num_w, rH, rW, C)
    out = out.permute(0, 5, 1, 3, 2, 4).contiguous()  # [B, C, bin_num_h, rH, bin_num_w, rW]
    out = out.view(B, C, H, W)  # [B, C, H, W]
    return out


class ConvBNR(nn.Module):
    def __init__(self, inplanes, planes, kernel_size=3, stride=1, dilation=1, bias=False):
        super(ConvBNR, self).__init__()

        self.block = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size, stride=stride, padding=dilation, dilation=dilation, bias=bias),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class Conv1x1(nn.Module):
    def __init__(self, inplanes, planes):
        super(Conv1x1, self).__init__()
        self.conv = nn.Conv2d(inplanes, planes, 1)
        self.bn = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        return x



import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers
from einops import rearrange

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)#如果是整数（如 64），转换为元组形式（如 (64,)）
        normalized_shape = torch.Size(normalized_shape)#确保形状是PyTorch的Size类型

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))#创建全1的张量，将其注册为可训练参数
        self.normalized_shape = normalized_shape#保存供前向传播使用

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)#计算输入张量最后一个维度的方差，保持维度
        return x / torch.sqrt(sigma + 1e-5) * self.weight#执行无偏置的层归一化操作。应用可学习的缩放参数
class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias
class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)
class DFFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):

        super(DFFN, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.patch_size = 6

        self.dim = dim
        #投影层，将输入特征维度扩展为两倍，为双路径处理做准备
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=bias)
        #！！！！频域处理路径
        # 对应: [通道数, 1, 1, 频率高度, 频率宽度]
        # 对于 patch_size=6:
        # 频率维度: 6 × (6//2+1) = 6 × 4 = 24个频率分量
        self.fft = nn.Parameter(torch.ones((hidden_features * 2, 1, 1, self.patch_size, self.patch_size // 2 + 1)))
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

        #self.clomsfm = CloMSFM(dim, 8, [4, 4], [3], 7)
        #self.mixer_local = TokenMixer_For_Local(dim=hidden_features * 2)
        self.ctx_conv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=4)#大核卷积捕获更大上下文信息
        # self.mixer_out = nn.Conv2d(hidden_features * 2, dim, kernel_size=1, bias=bias)
        self.model = MDAF(dim=dim)
    def forward(self, x):
        x_mixer = self.ctx_conv(x)
        x = self.project_in(x)
        x_patch = rearrange(x, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size,
                            patch2=self.patch_size)
        x_patch_fft = torch.fft.rfft2(x_patch.float())
        # print(x_patch_fft.size())
        # print(self.fft.size())
        x_patch_fft = x_patch_fft * self.fft
        x_patch = torch.fft.irfft2(x_patch_fft, s=(self.patch_size, self.patch_size))
        x = rearrange(x_patch, 'b c h w patch1 patch2 -> b c (h patch1) (w patch2)', patch1=self.patch_size,
                      patch2=self.patch_size)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)

        x = F.gelu(x1) * x2
        # x_mixer = self.mixer_out(x_mixer)
        x =self.model(self.project_out(x), x_mixer)

        return x
class FSAS(nn.Module):
    def __init__(self, dim, bias):
        super(FSAS, self).__init__()

        self.to_hidden = nn.Conv2d(dim, dim * 6, kernel_size=1, bias=bias)
        self.to_hidden_dw = nn.Conv2d(dim * 6, dim * 6, kernel_size=3, stride=1, padding=1, groups=dim * 6, bias=bias)

        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)

        self.norm = LayerNorm(dim * 2, LayerNorm_type='WithBias')

        self.patch_size = 8

    def forward(self, x):
        hidden = self.to_hidden(x)

        q, k, v = self.to_hidden_dw(hidden).chunk(3, dim=1)

        q_patch = rearrange(q, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size,
                            patch2=self.patch_size)
        k_patch = rearrange(k, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size,
                            patch2=self.patch_size)
        q_fft = torch.fft.rfft2(q_patch.float())
        k_fft = torch.fft.rfft2(k_patch.float())

        out = q_fft * k_fft
        out = torch.fft.irfft2(out, s=(self.patch_size, self.patch_size))
        out = rearrange(out, 'b c h w patch1 patch2 -> b c (h patch1) (w patch2)', patch1=self.patch_size,
                        patch2=self.patch_size)

        out = self.norm(out)

        output = v * out
        output = self.project_out(output)

        return output
##########################################################################
class TransformerBlock(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias', att=False):
        super(TransformerBlock, self).__init__()

        self.att = att
        if self.att:
            self.norm1 = LayerNorm(dim, LayerNorm_type)
            self.attn = FSAS(dim, bias)

        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = DFFN(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        if self.att:
            x = x + self.attn(self.norm1(x))

        x = x + self.ffn(self.norm2(x))

        return x
class FSASDFFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias', att=False):
        super(FSASDFFN, self).__init__()

        self.att = att
        if self.att:
            self.norm1 = LayerNorm(dim, LayerNorm_type)
            self.attn = FSAS(dim, bias)

        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = DFFN(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        if self.att:
            x = x + self.attn(self.norm1(x))

        x = x + self.ffn(self.norm2(x))

        return x
class Fuse(nn.Module):
    def __init__(self, n_feat):
        super(Fuse, self).__init__()
        self.n_feat = n_feat
        self.att_channel = TransformerBlock(dim=n_feat * 2)

        self.conv = nn.Conv2d(n_feat * 2, n_feat * 2, 1, 1, 0)
        self.conv2 = nn.Conv2d(n_feat * 2, n_feat * 2, 1, 1, 0)

    def forward(self, enc, dnc):
        x = self.conv(torch.cat((enc, dnc), dim=1))
        x = self.att_channel(x)
        x = self.conv2(x)
        e, d = torch.split(x, [self.n_feat, self.n_feat], dim=1)
        output = e + d

        return output
##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)

        return x

class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
                                  nn.Conv2d(n_feat, n_feat * 2, 3, stride=1, padding=1, bias=False))

    def forward(self, x):
        return self.body(x)
class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                  nn.Conv2d(n_feat, n_feat // 2, 3, stride=1, padding=1, bias=False))

    def forward(self, x):
        return self.body(x)


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')
def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class MDAF(nn.Module):
    def __init__(self, dim, num_heads=8,LayerNorm_type = 'WithBias' ):
        super(MDAF, self).__init__()
        self.num_heads = num_heads

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1)
        self.conv1_1_1 = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.conv1_1_2 = nn.Conv2d(dim, dim, (1, 11), padding=(0, 5), groups=dim)
        self.conv1_1_3 = nn.Conv2d(
            dim, dim, (1, 21), padding=(0, 10), groups=dim)
        self.conv1_2_1 = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)
        self.conv1_2_2 = nn.Conv2d(dim, dim, (11, 1), padding=(5, 0), groups=dim)
        self.conv1_2_3 = nn.Conv2d(
            dim, dim, (21, 1), padding=(10, 0), groups=dim)

        self.conv2_1_1 = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.conv2_1_2 = nn.Conv2d(dim, dim, (1, 11), padding=(0, 5), groups=dim)
        self.conv2_1_3 = nn.Conv2d(
            dim, dim, (1, 21), padding=(0, 10), groups=dim)
        self.conv2_2_1 = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)
        self.conv2_2_2 = nn.Conv2d(dim, dim, (11, 1), padding=(5, 0), groups=dim)
        self.conv2_2_3 = nn.Conv2d(
            dim, dim, (21, 1), padding=(10, 0), groups=dim)



    def forward(self, x1,x2):
        b, c, h, w = x1.shape
        x1 = self.norm1(x1)
        x2 = self.norm2(x2)
        attn_111 = self.conv1_1_1(x1)
        attn_112 = self.conv1_1_2(x1)
        attn_113 = self.conv1_1_3(x1)
        attn_121 = self.conv1_2_1(x1)
        attn_122 = self.conv1_2_2(x1)
        attn_123 = self.conv1_2_3(x1)

        attn_211 = self.conv2_1_1(x2)
        attn_212 = self.conv2_1_2(x2)
        attn_213 = self.conv2_1_3(x2)
        attn_221 = self.conv2_2_1(x2)
        attn_222 = self.conv2_2_2(x2)
        attn_223 = self.conv2_2_3(x2)

#多尺度特征融合
        out1 = attn_111 + attn_112 + attn_113 +attn_121 + attn_122 + attn_123
        out2 = attn_211 + attn_212 + attn_213 +attn_221 + attn_222 + attn_223

        out1 = self.project_out(out1)
        out2 = self.project_out(out2)
        k1 = rearrange(out1, 'b (head c) h w -> b head h (w c)', head=self.num_heads)
        v1 = rearrange(out1, 'b (head c) h w -> b head h (w c)',
                        head=self.num_heads)
        k2 = rearrange(out2, 'b (head c) h w -> b head w (h c)', head=self.num_heads)
        v2 = rearrange(out2, 'b (head c) h w -> b head w (h c)', head=self.num_heads)
        #交叉查询
        q2 = rearrange(out1, 'b (head c) h w -> b head w (h c)', head=self.num_heads)
        q1 = rearrange(out2, 'b (head c) h w -> b head h (w c)', head=self.num_heads)

        q1 = torch.nn.functional.normalize(q1, dim=-1)
        q2 = torch.nn.functional.normalize(q2, dim=-1)
        k1 = torch.nn.functional.normalize(k1, dim=-1)
        k2 = torch.nn.functional.normalize(k2, dim=-1)
        attn1 = (q1 @ k1.transpose(-2, -1))
        attn1 = attn1.softmax(dim=-1)
        out3 = (attn1 @ v1) + q1
        attn2 = (q2 @ k2.transpose(-2, -1))
        attn2 = attn2.softmax(dim=-1)
        out4 = (attn2 @ v2) + q2
        out3 = rearrange(out3, 'b head h (w c) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out4 = rearrange(out4, 'b head w (h c) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out3) + self.project_out(out4) + x1+x2

        return out

