# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Block modules."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.torch_utils import fuse_conv_and_bn

from .conv import Conv, DWConv, GhostConv, LightConv, RepConv, autopad
from .transformer import TransformerBlock
"""
名称	作用	分类
C3、C2f、C1	特征提取模块	✅常见Backbone组件
SPP, SPPF, SPPELAN	空间金字塔池化模块	Neck
HGStem, HGBlock	High-Resolution 模块	高分辨率主干
Bottleneck, BottleneckCSP	残差结构（YOLOv5/YOLOv4常用）	Backbone
GhostBottleneck, C3Ghost	GhostNet 风格模块	轻量化Backbone
ImagePoolingAttn, Attention, PSA	注意力机制	提升特征聚焦
ContrastiveHead, BNContrastiveHead	对比学习用的Head	Head部分
ResNetLayer	ResNet 结构块	可用于Backbone替换
RepC3, RepNCSPELAN4	Rep-style模块	推理时结构重参数化
CBFuse, CBLinear, CIB, C2fCIB	多模态或注意力结构	高级结构模块
"""
__all__ = (
    "DFL",
    "HGBlock",
    "HGStem",
    "SPP",
    "SPPF",
    "C1",
    "C2",
    "C3",
    "C2f",
    "C2fAttn",
    "ImagePoolingAttn",
    "ContrastiveHead",
    "BNContrastiveHead",
    "C3x",
    "C3TR",
    "C3Ghost",
    "GhostBottleneck",
    "Bottleneck",
    "BottleneckCSP",
    "Proto",
    "RepC3",
    "ResNetLayer",
    "RepNCSPELAN4",
    "ELAN1",
    "ADown",
    "AConv",
    "SPPELAN",
    "CBFuse",
    "CBLinear",
    "RepVGGDW",
    "CIB",
    "C2fCIB",
    "Attention",
    "PSA",
    "SCDown",
)


class DFL(nn.Module):
    """
    Integral module of Distribution Focal Loss (DFL).

    Proposed in Generalized Focal Loss https://ieeexplore.ieee.org/document/9792391
    """

    def __init__(self, c1=16):
        """Initialize a convolutional layer with a given number of input channels."""
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        #  1×1 卷积层的权重 赋值为 [0, 1, 2, ..., c1-1]，用于后续做 softmax 分布的加权求和（也就是计算期望）
        # n.Parameter(...).view(...) 是为了给卷积核赋一个固定的、不可训练的、代表位置索引的权重，用于 softmax 概率分布的期望值计算
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        """Applies a transformer layer on input tensor 'x' and returns a tensor.
        b 是 batch size

        4 表示 4 个坐标（x1, y1, x2, y2）

        c1 = reg_max + 1，是每个坐标的分布长度

        a 是 anchor 数量或特征图上的位置数（比如 840）

        原来是 logits，做完 softmax 后是概率分布 Pi

        这个 1×1 的卷积层会：用 [0, 1, ..., c1-1] 权重，对每个坐标的概率分布做 加权和（即期望）

        conv 是为了避免手动写 sum(p * i)，GPU 上效率更高

        输出 [4 × a] 的预测坐标值（连续值）
        """
        b, _, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)
        # return self.conv(x.view(b, self.c1, 4, a).softmax(1)).view(b, 4, a)


class Proto(nn.Module):
    """YOLOv8 mask Proto module for segmentation models."""

    def __init__(self, c1, c_=256, c2=32):
        """
        Initializes the YOLOv8 mask Proto module with specified number of protos and masks.

        Input arguments are ch_in, number of protos, number of masks.

        c1	输入通道数
        c_	中间特征通道数（默认 256）
        c2	输出原型数量（默认 32 个原型）

        一个封装了 卷积 + BatchNorm + 激活（默认SiLU） 的模块
        """
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)  # nn.Upsample(scale_factor=2, mode='nearest')
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x):
        """Performs a forward pass through layers using an upsampled input image."""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class HGStem(nn.Module):
    """
    StemBlock of PPHGNetV2 with 5 convolutions and one maxpool2d.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2):
        """Initialize the SPP layer with input/output channels and specified kernel sizes for max pooling."""
        super().__init__()
        self.stem1 = Conv(c1, cm, 3, 2, act=nn.ReLU())
        self.stem2a = Conv(cm, cm // 2, 2, 1, 0, act=nn.ReLU())
        self.stem2b = Conv(cm // 2, cm, 2, 1, 0, act=nn.ReLU())
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU())
        self.stem4 = Conv(cm, c2, 1, 1, act=nn.ReLU())
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class HGBlock(nn.Module):
    """
    HG_Block of PPHGNetV2 with 2 convolutions and LightConv.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2, k=3, n=6, lightconv=False, shortcut=False, act=nn.ReLU()):
        """Initializes a CSP Bottleneck with 1 convolution using specified input and output channels."""
        super().__init__()
        block = LightConv if lightconv else Conv
        self.m = nn.ModuleList(block(c1 if i == 0 else cm, cm, k=k, act=act) for i in range(n))
        self.sc = Conv(c1 + n * cm, c2 // 2, 1, 1, act=act)  # squeeze conv
        self.ec = Conv(c2 // 2, c2, 1, 1, act=act)  # excitation conv
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        y = [x]
        y.extend(m(y[-1]) for m in self.m)
        y = self.ec(self.sc(torch.cat(y, 1)))
        return y + x if self.add else y


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729."""

    def __init__(self, c1, c2, k=(5, 9, 13)):
        """Initialize the SPP layer with input/output channels and pooling kernel sizes."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        """Forward pass of the SPP layer, performing spatial pyramid pooling."""
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1, c2, k=5):
        """
        Initializes the SPPF layer with given input/output channels and kernel size.

        This module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        """Forward pass through Ghost Convolution block."""
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        return self.cv2(torch.cat(y, 1))


class C1(nn.Module):
    """CSP Bottleneck with 1 convolution."""

    def __init__(self, c1, c2, n=1):
        """Initializes the CSP Bottleneck with configurations for 1 convolution with arguments ch_in, ch_out, number."""
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        # 构建了一个连续的 n 层 3×3 卷积模块，用于在不改变特征图大小的前提下提取更丰富的局部特征，并结合残差连接 m(y) + y，实现信息融合。
        self.m = nn.Sequential(*(Conv(c2, c2, 3) for _ in range(n)))

    def forward(self, x):
        """Applies cross-convolutions to input in the C3 module."""
        y = self.cv1(x) # 降低通道数，减少后续计算量，或是，增加通道数，提升特征表达能力
        return self.m(y) + y


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions.
    C2 是一个经典的 Cross Stage Partial（CSP）结构，
    通过对特征图一分为二，一部分走残差块（self.m），另一部分保留原样，
    最后再通道拼接 + 1×1卷积融合，实现 特征重用、信息保留、计算高效。

    C2 是一个典型的 CSP 模块实现 —— 它通过通道分流 + 残差处理 + 拼接融合，
    在保证语义表达力的同时，也提升了效率、降低了参数量。
    """

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes a CSP Bottleneck with 2 convolutions and optional shortcut connection.
        c1: 输入通道数

        c2: 输出通道数

        self.c: 中间通道数（默认是 c2 * 0.5）

        n: Bottleneck 数量

        shortcut: 是否用 residual 路径

        g: group conv 分组参数

        e: expansion ratio，默认 0.5（即先降再升）
        
        """
        """
        优势	原因
        ✔ 提升表达能力	升通道后每条路径的维度更高，能学更多特征
        ✔ 控制模型复杂度	拼接后通过 cv2 再压缩，不会让通道数失控
        ✔ 灵活性高	可以通过调整 e（expansion ratio）控制中间规模
        ✔ 模块解耦性强	分支更对称，适合多路处理、注意力引入等

        torch.chunk(input, chunks, dim=0)，将一个张量沿指定维度等分成若干份。
        input	要拆分的张量
        chunks	要拆分成的份数（尽可能等分）
        dim	指定在哪个维度上拆分（比如通道是 dim=1）
        如果不能整除，.chunk() 默认把前面的 chunk 分多一点。
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)  # optional act=FReLU(c2)
        # self.attention = ChannelAttention(2 * self.c)  # or SpatialAttention()
        self.m = nn.Sequential(*(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
    """
    PyTorch 的模块（nn.Module）内部只认 forward() 作为默认前向函数。
    可以加 forward_split()、forward_debug()、forward_stage2() 等任意辅助函数，但必须手动调用。
    model(x)	自动调用 .forward(x)	✅ 推荐方式（标准用法）
    model.forward(x)	手动调用 .forward()	✅ 但一般不这么用（除非调试）
    model.forward_split(x)	手动调用备用函数	✅ 合法，但你得手写函数名
    """
    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

"""
模块名	拼接结构	Bottleneck 分布	通道增长	表达能力	加速优化
C1	无拼接	全部走	无	⭐⭐	✅ 轻量
C2	对半切拼接	一半走	固定 2c	⭐⭐⭐	✅ 高效
C2f	动态扩展拼接	串联式	2 + n 倍 c	⭐⭐⭐⭐	✅✅ 非常快
C3	对半切拼接	并联式	固定 2c	⭐⭐⭐⭐	❌ 相对慢

"""
class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions."""
    """
    
    k=((1, 3), (3, 1))：这是 YOLO 中 Bottleneck 的一种特殊写法，表示将传统 3×3 卷积拆成两个方向的卷积组合：

    先 1×3 卷积

    再 3×1 卷积

    这就叫 Cross Convolution。

    优点	说明
    更少参数	一个 3×3 卷积需要 9 个参数，而 1×3 + 3×1 只需 6 个参数（33% 减少）
    更大感受野	可以在两个方向上更远地传播特征（类似 dilated）
    更深模型结构	通过多个交叉卷积堆叠，增强深度、非线性表达
    更快推理速度	分解卷积在硬件上更友好，利于部署优化（尤其是 TensorRT）
    """

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3TR instance and set default parameters."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(self.c_, self.c_, shortcut, g, k=((1, 3), (3, 1)), e=1) for _ in range(n)))


class RepC3(nn.Module):
    """Rep C3."""

    def __init__(self, c1, c2, n=3, e=1.0):
        """Initialize CSP Bottleneck with a single convolution using input channels, output channels, and number."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()

    def forward(self, x):
        """Forward pass of RT-DETR neck layer."""
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class C3TR(C3):
    """C3 module with TransformerBlock()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3Ghost module with GhostBottleneck()."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize 'SPP' module with various pooling sizes for spatial pyramid pooling."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck https://github.com/huawei-noah/ghostnet."""

    def __init__(self, c1, c2, k=3, s=1):
        """Initializes GhostBottleneck module with arguments ch_in, ch_out, kernel, stride."""
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw 	类似于 1×1 卷积的降维 + Ghost 特征
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw 	深度卷积用于下采样（只有 stride=2 时才启用）
            GhostConv(c_, c2, 1, 1, act=False),  # pw-linear 	恢复到 c2 维度（线性层，通常不加激活）
        )
        self.shortcut = (
            nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1, act=False)) if s == 2 else nn.Identity()
        )

    def forward(self, x):
        """Applies skip connection and concatenation to input tensor."""
        return self.conv(x) + self.shortcut(x)


class Bottleneck(nn.Module):
    """Standard bottleneck.
    这是一个包含两层卷积 + 可选残差连接的 Bottleneck 模块，用于高效提取局部特征，减少计算量，并增强信息流动。
    通过残差连接提升模型深度的可训练性，同时利用卷积通道压缩+扩展来降低参数量并保留特征表达能力。
    """

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    """CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes the CSP Bottleneck given arguments for ch_in, ch_out, number, shortcut, groups, expansion."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1) # 给 m 分支降维
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)  # shortcut 分支降维
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False) # m 分支升维（拼接前）# m 分支升维（拼接前）,给主分支增加非线性映射能力，提供一种可学习的线性变换或特征调整。
        self.cv4 = Conv(2 * c_, c2, 1, 1)  # 合并分支后的输出
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3) # 拼接后归一化
        self.act = nn.SiLU()
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        """Applies a CSP bottleneck with 3 convolutions."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))


class ResNetBlock(nn.Module):
    """ResNet block with standard convolution layers.
    ResNet Bottleneck 模块，采用 1×1 → 3×3 → 1×1 卷积结构，配合 shortcut（可能是 Identity 或 Conv1x1），加上最终的 ReLU 激活，适用于深层网络构建。
    """

    def __init__(self, c1, c2, s=1, e=4):
        """Initialize convolution with given parameters."""
        super().__init__()
        c3 = e * c2
        self.cv1 = Conv(c1, c2, k=1, s=1, act=True)
        self.cv2 = Conv(c2, c2, k=3, s=s, p=1, act=True)
        self.cv3 = Conv(c2, c3, k=1, act=False)
        self.shortcut = nn.Sequential(Conv(c1, c3, k=1, s=s, act=False)) if s != 1 or c1 != c3 else nn.Identity()

    def forward(self, x):
        """Forward pass through the ResNet block."""
        return F.relu(self.cv3(self.cv2(self.cv1(x))) + self.shortcut(x))


class ResNetLayer(nn.Module):
    """ResNet layer with multiple ResNet blocks."""

    def __init__(self, c1, c2, s=1, is_first=False, n=1, e=4):
        """Initializes the ResNetLayer given arguments."""
        super().__init__()
        self.is_first = is_first

        if self.is_first:
            self.layer = nn.Sequential(
                Conv(c1, c2, k=7, s=2, p=3, act=True), nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )
        else:
            blocks = [ResNetBlock(c1, c2, s, e=e)]
            blocks.extend([ResNetBlock(e * c2, c2, 1, e=e) for _ in range(n - 1)])
            self.layer = nn.Sequential(*blocks)

    def forward(self, x):
        """Forward pass through the ResNet layer."""
        return self.layer(x)


class MaxSigmoidAttnBlock(nn.Module):
    """Max Sigmoid attention block.
    一种基于 guide 向量生成通道注意力的模块，结合 多头划分 + 最大值选择 + Sigmoid 激活 的思想，对特征图 x 进行加权增强。
    """

    def __init__(self, c1, c2, nh=1, ec=128, gc=512, scale=False):
        """Initializes MaxSigmoidAttnBlock with specified arguments.
        参数	说明
        c1	输入特征图通道数（x 的通道）
        c2	输出通道数
        nh	number of heads，类似于多头注意力中 head 数
        ec	embed channel：投影维度，用于将 x 映射到 guide 空间
        gc	guide 向量维度
        scale	是否对注意力乘以可学习缩放因子
        
        """
        super().__init__()
        self.nh = nh
        self.hc = c2 // nh #每个头要分配的通道数。
        self.ec = Conv(c1, ec, k=1, act=False) if c1 != ec else None # 如果输入维度不等于 ec，用 1×1 conv 投影 x 到 ec 维度
        self.gl = nn.Linear(gc, ec) # 把 guide（如文本嵌入、图像 token）映射到 ec 维度
        self.bias = nn.Parameter(torch.zeros(nh)) # 每个 head 加一个 bias，类似 multi-head attention 中的偏移量
        self.proj_conv = Conv(c1, c2, k=3, s=1, act=False) # 主分支卷积，得到后续输出 x'
        self.scale = nn.Parameter(torch.ones(1, nh, 1, 1)) if scale else 1.0 # 如果开启 scale，就使用可学习的缩放因子（防止注意力过激）

    def forward(self, x, guide):
        """Forward process.
        例如：
        image_feature: x      # shape = [B, C, H, W]
        text_feature: guide   # shape = [B, D]  ← 输入进来
        """
        bs, _, h, w = x.shape

        guide = self.gl(guide) # [bs, ec]
        guide = guide.view(bs, -1, self.nh, self.hc) #  # [bs, 1, nh, hc]，把 guide 向量映射到 [bs, nh, hc] 的多头形式，用于和 x 做注意力
        embed = self.ec(x) if self.ec is not None else x  # [bs, ec, h, w]
        embed = embed.view(bs, self.nh, self.hc, h, w) # 分为 nh 个 head，把 x 映射成 [bs, nh, hc, h, w]，为每个 head 分配独立空间

        """
        embed.shape = [B, nh, hc, H, W]：图像特征（已经分了头）
        guide.shape = [B, n, nh, hc]：文本 guide 特征（投影后）

        输入部分 "bmchw,bnmc"
        字母	含义
        b	batch size
        m	multi-head 中的 head id（对应 nh）
        c	channel per head (hc)
        h,w	spatial dims of image
        n	token 数（可以是 1 个）
        两者对齐的维度是 b, m, c，也就是 batch、head 和通道

        输出部分 "bmhwn",对于每个位置 (h, w) 的图像特征 [hc]，和每个 guide token [hc] 做内积，结果是 [n] 个匹配分数。

        即：计算每个 spatial 位置和 guide token 之间的相关性分数。

        """
        aw = torch.einsum("bmchw,bnmc->bmhwn", embed, guide) # 类似于 dot-product attention，这里是通道维度乘法bmchw × bnmhc → bmhwn
        aw = aw.max(dim=-1)[0] # 取 guide token 方向的最大值
        aw = aw / (self.hc**0.5) # scale，类似 transformer
        aw = aw + self.bias[None, :, None, None]  # 加上每个 head 的 bias
        aw = aw.sigmoid() * self.scale  # 通过 sigmoid 得到权重，最后 aw 是 [bs, nh, h, w]，每个 head 的注意力权重图

        x = self.proj_conv(x)   # 卷积主分支 [bs, c2, h, w]，通常作用是调整通道数（比如原始输入通道为 256，转成 512）
        x = x.view(bs, self.nh, -1, h, w)  # 分成 head， 把 x 的通道维度按多头数量 nh 拆分，这就是多头注意力分组（Multi-head grouping）
        # 注意力图 aw 被复制到 3 个通道上，每个通道乘上相同的权重图。
        #x 的通道维 hc 和aw 的 1 维，因为 aw 的维度是 [bs, nh, 1, h, w]，它会在 通道维（第 2 维）上广播，把同一个注意力图 aw[b, nh, :, :] 应用到所有通道上。
        # 乘法发生在 [hc, h, w] × [1, h, w] 上 —— PyTorch 自动广播 1 到 hc
        x = x * aw.unsqueeze(2)  # 应用注意力， aw 是 attention 权重，shape 是 [bs, nh, h, w]，aw.unsqueeze(2) → [bs, nh, 1, h, w],广播乘法：每个 head 的通道都乘一个权重图（作用在空间维度上）,“每个 head 的每个通道特征图，按照它的注意力图逐点缩放”
        return x.view(bs, -1, h, w)  # reshape 回输出


class C2fAttn(nn.Module):
    """C2f module with an additional attn module."""

    def __init__(self, c1, c2, n=1, ec=128, nh=1, gc=512, shortcut=False, g=1, e=0.5):
        """Initializes C2f module with attention mechanism for enhanced feature extraction and processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((3 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        self.attn = MaxSigmoidAttnBlock(self.c, self.c, gc=gc, ec=ec, nh=nh)

    def forward(self, x, guide):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x, guide):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))


class ImagePoolingAttn(nn.Module):
    """ImagePoolingAttn: Enhance the text embeddings with image-aware information.
    图文融合模块（多模态注意力），用于用图像增强文本特征 
    用图像池化特征作为 Key 和 Value，
    文本嵌入作为 Query，
    对文本进行“图像感知增强”
    （即：文本 → 受图像引导 → 输出增强文本特征）
    """

    def __init__(self, ec=256, ch=(), ct=512, nh=8, k=3, scale=False):
        """Initializes ImagePoolingAttn with specified arguments.
        参数名	作用
        ec	embedding channel，统一维度（QKV 输出维度）
        ch	图像特征的通道数，例如 (64, 128, 320)
        ct	文本输入通道（input dim of text）
        nh	注意力头数（num heads）
        k	池化后的空间尺寸（k×k patch）
        scale	是否引入可学习缩放系数（残差控制）
        ch`: 是一个 tuple，比如 `(64, 128, 256)` 表示有 3 层不同通道的图像特征，每层都做投影和池化
        Q 来自文本：text: [bs, seq_len, ct] → [bs, seq_len, ec]
        K, V 来自图像特征（后面拼接多个 feature map 并 reshape）
        """
        super().__init__()

        nf = len(ch)
        self.query = nn.Sequential(nn.LayerNorm(ct), nn.Linear(ct, ec)) # 文本特征 -> ec
        self.key = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))  # 图像池化后
        self.value = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))  # 图像池化后
        self.proj = nn.Linear(ec, ct)
        self.scale = nn.Parameter(torch.tensor([0.0]), requires_grad=True) if scale else 1.0
        self.projections = nn.ModuleList([nn.Conv2d(in_channels, ec, kernel_size=1) for in_channels in ch])
        self.im_pools = nn.ModuleList([nn.AdaptiveMaxPool2d((k, k)) for _ in range(nf)])
        self.ec = ec
        self.nh = nh
        self.nf = nf
        self.hc = ec // nh
        self.k = k

    def forward(self, x, text):
        """Executes attention mechanism on input tensor x and guide tensor."""
        bs = x[0].shape[0]
        assert len(x) == self.nf
        num_patches = self.k**2
        # 图像特征池化 + 通道统一（变成 key/value）
        x = [pool(proj(x)).view(bs, -1, num_patches) for (x, proj, pool) in zip(x, self.projections, self.im_pools)]
        x = torch.cat(x, dim=-1).transpose(1, 2)
        q = self.query(text)
        k = self.key(x)
        v = self.value(x)

        # q = q.reshape(1, text.shape[1], self.nh, self.hc).repeat(bs, 1, 1, 1)
        q = q.reshape(bs, -1, self.nh, self.hc)
        k = k.reshape(bs, -1, self.nh, self.hc)
        v = v.reshape(bs, -1, self.nh, self.hc)

        aw = torch.einsum("bnmc,bkmc->bmnk", q, k)
        aw = aw / (self.hc**0.5)
        aw = F.softmax(aw, dim=-1)

        x = torch.einsum("bmnk,bkmc->bnmc", aw, v)
        x = self.proj(x.reshape(bs, -1, self.ec))
        return x * self.scale + text


class ContrastiveHead(nn.Module):
    """Implements contrastive learning head for region-text similarity in vision-language models.
    视觉-语言对比学习头（contrastive head），用于衡量图像区域（region）与文本嵌入之间的相似性。
    输入图像区域特征 x 与文本嵌入 w，
    计算它们之间的点乘相似度分数（用于对比学习、匹配任务）。

    最终输出是每个图像区域对每个文本 token（或句子）的一组对比分数。


    """

    def __init__(self):
        """Initializes ContrastiveHead with specified region-text similarity parameters."""
        super().__init__()
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses，
        # 一个可学习的偏置项，初始为 -10.0（让相似度得分偏低），一般用于 对比损失中 "logits" 偏置统一处理
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        # 可学习的对比温度因子（logit scale），初始为 $\log(\frac{1}{0.07}) ≈ 2.66$，在 forward 中通过 .exp() 转换为 1/温度，如同 CLIP 中那样
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.tensor(1 / 0.07).log())

    def forward(self, x, w):
        """Forward function of contrastive learning."""
        # 特征归一化（单位向量），这是点积之前常规操作，使其变为余弦相似度（值域 -1~1）
        x = F.normalize(x, dim=1, p=2)
        w = F.normalize(w, dim=-1, p=2)
        # 对 batch 中每个样本，计算所有文本 token（K） 与每个图像位置（H×W）的 dot product 相似度。
        # x[b, k, h, w] = 第 b 个样本中，第 k 个文本 token 与图像的第 (h, w) 个位置的相似度
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        # logit_scale.exp() 相当于 Softmax 温度的倒数：常用于控制对比损失中的 sharpness,bias 用于偏移 logits，控制训练初期数值范围
        return x * self.logit_scale.exp() + self.bias


class BNContrastiveHead(nn.Module):
    """
    Batch Norm Contrastive Head for YOLO-World using batch norm instead of l2-normalization.

    Args:
        embed_dims (int): Embed dimensions of text and image features.
    改良版对比学习头，区别于经典的用 L2-normalization 的 ContrastiveHead，它使用了 BatchNorm（BN） 来替代对图像特征的归一化处理
    计算图像区域特征 x ∈ [B, C, H, W] 和文本嵌入 w ∈ [B, K, C] 之间的相似度分数（用于对比损失或图文对齐任务）。
    """

    def __init__(self, embed_dims: int):
        """Initialize ContrastiveHead with region-text similarity parameters."""
        super().__init__()
        # 对输入图像特征 x 进行 通道维度标准化,替代 F.normalize(x, dim=1, p=2)，并具有可学习的均值/方差、缩放/偏移（γ/β）
        self.norm = nn.BatchNorm2d(embed_dims)
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses
        #可学习偏置项，控制输出 logits 的值域（初始值为 -10）
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        # use -1.0 is more stable
        # 可学习的缩放因子（温度），初始值 log(1/e) = -1，实际就是 exp(-1)=0.3679,用来控制 logits 的 sharpness（越大越激进，越小越平滑）
        self.logit_scale = nn.Parameter(-1.0 * torch.ones([]))

    def forward(self, x, w):
        """Forward function of contrastive learning."""
        x = self.norm(x) # 用 BatchNorm2d 对每个通道进行归一化处理（更稳定于 L2-norm，特别是小 batch 时）
        w = F.normalize(w, dim=-1, p=2) # 将 w 沿通道维度 C 做 L2 归一化，使其成为单位向量,避免不同 token 的 norm 差异影响对比分数
        """
        对 batch 中每个样本：

        取出第 k 个文本 token 向量 w[b, k, :]

        与图像特征图中每个空间位置的向量 x[b, :, h, w] 做 dot product

        表示：每个文本 token 对每个图像位置的匹配分数
        """
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        # logit_scale.exp() 将 log 形式转回比例系数（类似温度调节）,bias 控制整体的 logits 偏移
        return x * self.logit_scale.exp() + self.bias


class RepBottleneck(Bottleneck):
    """Rep bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a RepBottleneck module with customizable in/out channels, shortcuts, groups and expansion."""
        super().__init__(c1, c2, shortcut, g, k, e)
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = RepConv(c1, c_, k[0], 1)


class RepCSP(C3):
    """Repeatable Cross Stage Partial Network (RepCSP) module for efficient feature extraction."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes RepCSP layer with given channels, repetitions, shortcut, groups and expansion ratio."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))


class RepNCSPELAN4(nn.Module):
    """CSP-ELAN.
    一个融合了 CSP（Cross Stage Partial）+ ELAN（Efficient Layer Aggregation Network）+ Rep（结构重参数化） 的高级模块
    """

    def __init__(self, c1, c2, c3, c4, n=1):
        """Initializes CSP-ELAN layer with specified channel sizes, repetitions, and convolutions."""
        super().__init__()
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepCSP(c3 // 2, c4, n), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepCSP(c4, c4, n), Conv(c4, c4, 3, 1))
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)

    def forward(self, x):
        """Forward pass through RepNCSPELAN4 layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend((m(y[-1])) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))


class ELAN1(RepNCSPELAN4):
    """ELAN1 module with 4 convolutions.
    
    参数名	含义	作用
    c1	输入通道数	输入张量的通道数，x.shape = [B, c1, H, W]
    c2	最终输出通道数	整个模块最后 cv4 输出的通道数（目标维度）
    c3	中间通道数（降维维度）	cv1 把 c1 → c3，然后切成两部分
    c4	中间处理分支通道数	cv2 和 cv3 的输出通道数（特征加工阶段）
    """

    def __init__(self, c1, c2, c3, c4):
        """Initializes ELAN1 layer with specified channel sizes."""
        super().__init__(c1, c2, c3, c4)
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = Conv(c3 // 2, c4, 3, 1)
        self.cv3 = Conv(c4, c4, 3, 1)
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)


class AConv(nn.Module):
    """AConv.
    它在卷积前加入了一个平均池化层（avg_pool2d）。这个模块可以看作是一个具有降采样和特征压缩能力的结构单元，
    实现一种前置池化 + 卷积结构，用于降低空间分辨率（降采样），同时提取更高层次的特征。
    """

    def __init__(self, c1, c2):
        """Initializes AConv module with convolution layers."""
        super().__init__()
        self.cv1 = Conv(c1, c2, 3, 2, 1)

    def forward(self, x):
        """Forward pass through AConv layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        return self.cv1(x)


class ADown(nn.Module):
    """ADown."""

    def __init__(self, c1, c2):
        """Initializes ADown module with convolution layers to downsample input from channels c1 to c2."""
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1 // 2, self.c, 3, 2, 1)
        self.cv2 = Conv(c1 // 2, self.c, 1, 1, 0)

    def forward(self, x):
        """Forward pass through ADown layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        x1, x2 = x.chunk(2, 1)
        x1 = self.cv1(x1)
        x2 = torch.nn.functional.max_pool2d(x2, 3, 2, 1)
        x2 = self.cv2(x2)
        return torch.cat((x1, x2), 1)


class SPPELAN(nn.Module):
    """SPP-ELAN."""

    def __init__(self, c1, c2, c3, k=5):
        """Initializes SPP-ELAN block with convolution and max pooling layers for spatial pyramid pooling."""
        super().__init__()
        self.c = c3
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv3 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv4 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv5 = Conv(4 * c3, c2, 1, 1)

    def forward(self, x):
        """Forward pass through SPPELAN layer."""
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3, self.cv4])
        return self.cv5(torch.cat(y, 1))


class CBLinear(nn.Module):
    """CBLinear."""

    def __init__(self, c1, c2s, k=1, s=1, p=None, g=1):
        """Initializes the CBLinear module, passing inputs unchanged."""
        super().__init__()
        self.c2s = c2s
        self.conv = nn.Conv2d(c1, sum(c2s), k, s, autopad(k, p), groups=g, bias=True)

    def forward(self, x):
        """Forward pass through CBLinear layer."""
        return self.conv(x).split(self.c2s, dim=1)


class CBFuse(nn.Module):
    """CBFuse."""

    def __init__(self, idx):
        """Initializes CBFuse module with layer index for selective feature fusion."""
        super().__init__()
        self.idx = idx

    def forward(self, xs):
        """Forward pass through CBFuse layer."""
        target_size = xs[-1].shape[2:]
        res = [F.interpolate(x[self.idx[i]], size=target_size, mode="nearest") for i, x in enumerate(xs[:-1])]
        return torch.sum(torch.stack(res + xs[-1:]), dim=0)


class RepVGGDW(torch.nn.Module):
    """RepVGGDW is a class that represents a depth wise separable convolutional block in RepVGG architecture."""

    def __init__(self, ed) -> None:
        """Initializes RepVGGDW with depthwise separable convolutional layers for efficient processing."""
        super().__init__()
        self.conv = Conv(ed, ed, 7, 1, 3, g=ed, act=False)
        self.conv1 = Conv(ed, ed, 3, 1, 1, g=ed, act=False)
        self.dim = ed
        self.act = nn.SiLU()

    def forward(self, x):
        """
        Performs a forward pass of the RepVGGDW block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth wise separable convolution.
        """
        return self.act(self.conv(x) + self.conv1(x))

    def forward_fuse(self, x):
        """
        Performs a forward pass of the RepVGGDW block without fusing the convolutions.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth wise separable convolution.
        """
        return self.act(self.conv(x))

    @torch.no_grad()
    def fuse(self):
        """
        Fuses the convolutional layers in the RepVGGDW block.

        This method fuses the convolutional layers and updates the weights and biases accordingly.
        """
        conv = fuse_conv_and_bn(self.conv.conv, self.conv.bn)
        conv1 = fuse_conv_and_bn(self.conv1.conv, self.conv1.bn)

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias

        conv1_w = torch.nn.functional.pad(conv1_w, [2, 2, 2, 2])

        final_conv_w = conv_w + conv1_w
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)

        self.conv = conv
        del self.conv1


class CIB(nn.Module):
    """
    Conditional Identity Block (CIB) module.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        shortcut (bool, optional): Whether to add a shortcut connection. Defaults to True.
        e (float, optional): Scaling factor for the hidden channels. Defaults to 0.5.
        lk (bool, optional): Whether to use RepVGGDW for the third convolutional layer. Defaults to False.
    """

    def __init__(self, c1, c2, shortcut=True, e=0.5, lk=False):
        """Initializes the custom model with optional shortcut, scaling factor, and RepVGGDW layer."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = nn.Sequential(
            Conv(c1, c1, 3, g=c1),
            Conv(c1, 2 * c_, 1),
            RepVGGDW(2 * c_) if lk else Conv(2 * c_, 2 * c_, 3, g=2 * c_),
            Conv(2 * c_, c2, 1),
            Conv(c2, c2, 3, g=c2),
        )

        self.add = shortcut and c1 == c2

    def forward(self, x):
        """
        Forward pass of the CIB module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return x + self.cv1(x) if self.add else self.cv1(x)


class C2fCIB(C2f):
    """
    C2fCIB class represents a convolutional block with C2f and CIB modules.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        n (int, optional): Number of CIB modules to stack. Defaults to 1.
        shortcut (bool, optional): Whether to use shortcut connection. Defaults to False.
        lk (bool, optional): Whether to use local key connection. Defaults to False.
        g (int, optional): Number of groups for grouped convolution. Defaults to 1.
        e (float, optional): Expansion ratio for CIB modules. Defaults to 0.5.
    """

    def __init__(self, c1, c2, n=1, shortcut=False, lk=False, g=1, e=0.5):
        """Initializes the module with specified parameters for channel, shortcut, local key, groups, and expansion."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(CIB(self.c, self.c, shortcut, e=1.0, lk=lk) for _ in range(n))


class Attention(nn.Module):
    """
    Attention module that performs self-attention on the input tensor.

    Args:
        dim (int): The input tensor dimension.
        num_heads (int): The number of attention heads.
        attn_ratio (float): The ratio of the attention key dimension to the head dimension.

    Attributes:
        num_heads (int): The number of attention heads.
        head_dim (int): The dimension of each attention head.
        key_dim (int): The dimension of the attention key.
        scale (float): The scaling factor for the attention scores.
        qkv (Conv): Convolutional layer for computing the query, key, and value.
        proj (Conv): Convolutional layer for projecting the attended values.
        pe (Conv): Convolutional layer for positional encoding.
    """

    def __init__(self, dim, num_heads=8, attn_ratio=0.5):
        """Initializes multi-head attention module with query, key, and value convolutions and positional encoding."""
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        """
        Forward pass of the Attention module.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            (torch.Tensor): The output tensor after self-attention.
        """
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )

        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        x = self.proj(x)
        return x


class PSA(nn.Module):
    """
    Position-wise Spatial Attention module.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        e (float): Expansion factor for the intermediate channels. Default is 0.5.

    Attributes:
        c (int): Number of intermediate channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        attn (Attention): Attention module for spatial attention.
        ffn (nn.Sequential): Feed-forward network module.
    """

    def __init__(self, c1, c2, e=0.5):
        """Initializes convolution layers, attention module, and feed-forward network with channel reduction."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.attn = Attention(self.c, attn_ratio=0.5, num_heads=self.c // 64)
        self.ffn = nn.Sequential(Conv(self.c, self.c * 2, 1), Conv(self.c * 2, self.c, 1, act=False))

    def forward(self, x):
        """
        Forward pass of the PSA module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))


class SCDown(nn.Module):
    """Spatial Channel Downsample (SCDown) module for reducing spatial and channel dimensions."""

    def __init__(self, c1, c2, k, s):
        """
        Spatial Channel Downsample (SCDown) module.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size for the convolutional layer.
            s (int): Stride for the convolutional layer.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)

    def forward(self, x):
        """
        Forward pass of the SCDown module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the SCDown module.
        """
        return self.cv2(self.cv1(x))
