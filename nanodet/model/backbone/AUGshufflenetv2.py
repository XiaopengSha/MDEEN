import torch
import torch.nn as nn
import torch.nn.functional as F


class ShuffleBlock(nn.Module):
    def __init__(self, groups=4):
        super(ShuffleBlock, self).__init__()
        self.groups = groups

    def forward(self, x):
        '''Channel shuffle: [N,C,H,W] -> [N,g,C/g,H,W] -> [N,C/g,g,H,w] -> [N,C,H,W]'''
        N, C, H, W = x.size()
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


class BasicBlock(nn.Module):
    def __init__(self, in_channels, split_ratio=(3 / 8)):

        super(BasicBlock, self).__init__()
        self.split_ratio = split_ratio
        self.split = SplitBlock(split_ratio)
        cin = int(in_channels * split_ratio)

        self.conv0 = nn.Conv2d(cin, cin, kernel_size=1, bias=False)
        self.bn0 = nn.BatchNorm2d(cin)

        self.conv1 = nn.Conv2d(cin, cin,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               groups=cin,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(cin)

        self.conv2 = nn.Conv2d(int(0.5 * in_channels), int(0.5 * in_channels), kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(int(0.5 * in_channels))
        self.shuffle = ShuffleBlock(4)
        self.shuffle = ShuffleBlock(4) if self.split_ratio < 0.5 else ShuffleBlock(2)


    def forward(self, x):
        ## Augmented Shuffle Block in AugShuffleNet
        if self.split_ratio != 0.5:
            assert self.split_ratio < 0.5

            x1, x2, x3 = self.split(x)
            out = self.bn0(self.conv0(x1))

            out = self.bn1(self.conv1(out))
            c1, c2 = torch.chunk(out, 2, 1)
            out = torch.cat([c2, x2], 1)

            out = F.relu(self.bn2(self.conv2(out)))
            out = torch.cat([out, x3, c1], dim=1)
            out = self.shuffle(out)

        ## Shuffle Block in ShuffleNetV2
        else:

            x1, x2 = self.split(x)
            out = F.relu(self.bn0(self.conv0(x1)))
            out = self.bn1(self.conv1(out))

            out = F.relu(self.bn2(self.conv2(out)))
            out = torch.cat([out, x2], dim=1)
            out = self.shuffle(out)

        return out