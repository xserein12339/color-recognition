import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    """
    深度可分离卷积模块 (DW + PW)
    """

    def __init__(self, in_channels, out_channels, stride=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(
            in_channels=in_channels, out_channels=in_channels,
            kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu6_1 = nn.ReLU6()

        self.pointwise = nn.Conv2d(
            in_channels=in_channels, out_channels=out_channels,
            kernel_size=1, stride=1, padding=0, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu6_2 = nn.ReLU6()

    def forward(self, x):
        x = self.relu6_1(self.bn1(self.depthwise(x)))
        x = self.relu6_2(self.bn2(self.pointwise(x)))
        return x


class ColorNet(nn.Module):
    """
    轻量化颜色识别模型
    目标：INT8量化后模型大小 接近 100KB (总参数量逼近 102,400)
    """

    def __init__(self, num_classes=10):
        super(ColorNet, self).__init__()

        # Stem: 3 -> 32
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6()
        )

        # B1~B4: 深度可分离卷积堆叠 (扩大通道数以逼近100KB)
        self.b1 = DepthwiseSeparableConv(in_channels=32, out_channels=64, stride=2)
        self.b2 = DepthwiseSeparableConv(in_channels=64, out_channels=128, stride=2)
        self.b3 = DepthwiseSeparableConv(in_channels=128, out_channels=192, stride=2)
        self.b4 = DepthwiseSeparableConv(in_channels=192, out_channels=256, stride=1)

        # 分类头: GAP + Dense
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Linear(256, 32),
            nn.ReLU6(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)  # 48x48x32
        x = self.b1(x)  # 24x24x64
        x = self.b2(x)  # 12x12x128
        x = self.b3(x)  # 6x6x192
        x = self.b4(x)  # 6x6x256

        x = self.gap(x)  # 1x1x256
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# ================= 测试与参数量统计 =================
if __name__ == "__main__":
    model = ColorNet(num_classes=10)

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f" 总参数量: {total_params:,}")

    # 估算 INT8 量化后大小 (1 Byte/参数)
    int8_size_kb = total_params / 1024
    print(f" 预估 INT8 量化后大小: ~{int8_size_kb:.2f} KB")

    # 验证输入输出尺寸
    dummy_input = torch.randn(1, 3, 96, 96)
    with torch.no_grad():
        model.eval()
        output = model(dummy_input)
    print(f" 输入尺寸: {dummy_input.shape}")
    print(f" 输出尺寸: {output.shape}")