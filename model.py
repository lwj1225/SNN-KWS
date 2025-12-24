# model.py
# Paper-aligned implementation of:
# "Global-Local Convolution with Spiking Neural Networks for KWS"
# 70K params / GLSC + Bottleneck-PLIF / STBP
import torch
import torch.nn as nn
from spikingjelly.clock_driven import neuron, functional
from torchsummary import summary

class PLIF(neuron.ParametricLIFNode):
    def __init__(self):
        super().__init__(
            init_tau=2.0,
            surrogate_function=neuron.surrogate.Sigmoid(),
            detach_reset=True
        )


def conv1d(c1, c2, k, s=1, p=0, d=1):
    return nn.Sequential(
        nn.Conv1d(
            c1, c2, k,
            stride=s,
            padding=p,
            dilation=d,
            bias=False
        ),
        nn.GroupNorm(8, c2)
    )


class GLSC(nn.Module):
    def __init__(self, c1, c2, d_global, stride):
        super().__init__()
        self.local = conv1d(
            c1, c2,
            k=3, s=stride, p=1
        )
        self.global_ = conv1d(
            c1, c2,
            k=3, s=stride,
            p=d_global, d=d_global
        )
        self.sn = PLIF()

    def forward(self, x):
        return self.sn(self.local(x) + self.global_(x))

class BottleneckPLIF(nn.Module):
    def __init__(self, c):
        super().__init__()
        c4 = c // 4

        self.reduce = nn.Sequential(
            conv1d(c, c4, 1),
            PLIF()
        )

        self.conv = nn.Sequential(
            conv1d(c4, c4, 3, p=1),
            PLIF()
        )

        self.expand = conv1d(c4, c, 1)
        self.shortcut = conv1d(c, c, 1)
        self.sn = PLIF()

    def forward(self, x):
        out = self.reduce(x)
        out = self.conv(out)
        out = self.expand(out)
        return self.sn(out + self.shortcut(x))


class KWS_SNN(nn.Module):
    def __init__(self, n_class=12, T=8):
        super().__init__()
        self.T = T
        # -------- Feature extractor (GLSC × 4) --------
        self.features = nn.Sequential(
            GLSC(1, 16, d_global=1, stride=2),   # 16000 → 8000
            GLSC(16, 32, d_global=2, stride=2),  # 8000 → 4000
            GLSC(32, 64, d_global=4, stride=2),  # 4000 → 2000
            GLSC(64, 64, d_global=8, stride=2),  # 2000 → 1000
            nn.AdaptiveAvgPool1d(1)
        )
        # -------- Classifier --------
        self.classifier = nn.Sequential(
            BottleneckPLIF(64),
            BottleneckPLIF(64)
        )

        self.fc = nn.Linear(64, n_class)

    def forward(self, x):
        # x: (B, 1, L)
        x = x.unsqueeze(0).repeat(self.T, 1, 1, 1)   # (T,B,1,L)
        x = functional.seq_to_ann_forward(
            x, self.features
        )                                           # (T,B,64,1)
        x = functional.seq_to_ann_forward(
            x, self.classifier
        )                                           # (T,B,64,1)
        x = x.mean(0).squeeze(-1)                    # (B,64)
        return self.fc(x)


if __name__ == "__main__":
    net = KWS_SNN()
    summary(net, (1, 16000), device="cpu")
