from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SAFM(nn.Module):
    def __init__(self, channels: int = 66, levels: int = 3):
        super().__init__()
        self.levels = levels
        chunk = channels // levels
        self.mfr = nn.ModuleList(
            [nn.Conv2d(chunk, chunk, 3, padding=1, groups=chunk) for _ in range(levels)]
        )
        self.aggr = nn.Conv2d(channels, channels, 1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        out = []
        for i, group in enumerate(x.chunk(self.levels, dim=1)):
            size = (max(1, h // (2 ** (i + 2))), max(1, w // (2 ** (i + 2))))
            z = F.adaptive_max_pool2d(group, size)
            z = self.mfr[i](z)
            out.append(F.interpolate(z, size=(h, w), mode="nearest"))
        return self.act(self.aggr(torch.cat(out, dim=1))) * x


class SpatialExtraction(nn.Module):
    def __init__(self, in_channels: int, expand: int = 66):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, expand, 3, padding=1)
        self.safm = SAFM(expand)
        self.conv_out = nn.Conv2d(expand, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_out(self.safm(self.conv_in(x)))


class DilatedConv(nn.Sequential):
    def __init__(self, channels: int, dilation: int):
        super().__init__(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )


class MFEBlock(nn.Module):
    def __init__(self, in_channels: int, rates: tuple[int, int, int] = (2, 4, 8)):
        super().__init__()
        self.dilations = nn.ModuleList([DilatedConv(in_channels, r) for r in rates])
        self.spatial = SpatialExtraction(in_channels)
        self.se = nn.ModuleList([nn.Conv2d(in_channels, in_channels, 1, bias=False) for _ in range(4)])
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.dilations[0](x)
        y2 = self.dilations[1](y1 + x)
        y3 = self.dilations[2](y2 + x)
        branches = (self.spatial(x), y1, y2, y3)
        pooled = [F.adaptive_avg_pool2d(branch, 1) for branch in branches]
        logits = torch.cat([conv(p) for conv, p in zip(self.se, pooled)], dim=2)
        weights = torch.softmax(torch.sigmoid(logits), dim=2)
        fused = sum(weights[:, :, i : i + 1] * branches[i] for i in range(4))
        return self.project(fused + x)


class GMCFNet(nn.Module):
    def __init__(self, in_channels: int = 30, num_sources: int = 3):
        super().__init__()
        self.mfe = MFEBlock(in_channels)
        widths = (2048, 1024, 512, 256)
        layers: list[nn.Module] = []
        previous = in_channels * 16 * 16
        for width in widths:
            layers.extend((nn.Linear(previous, width), nn.ReLU(inplace=True)))
            previous = width
        layers.append(nn.Linear(previous, 2 * num_sources))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.mfe(x).flatten(1))


def load_weights(model: nn.Module, path: str, device: str | torch.device = "cpu") -> nn.Module:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    state = checkpoint.get("model", checkpoint.get("model_state_dict", checkpoint))
    model.load_state_dict(state, strict=True)
    model.station_order = checkpoint.get("station_order", "paper")
    return model.to(device).eval()


if __name__ == "__main__":
    net = GMCFNet()
    print(f"GMCF-Net parameters: {sum(p.numel() for p in net.parameters()):,}")
