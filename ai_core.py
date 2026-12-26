"""
DehazeNet (Cai et al., 2016) - estimates the transmission map t(x) of a hazy image.

The network layout below matches the weights in dehazenet.pth exactly:

    conv1  3 -> 16, 5x5 (no padding)  -> Maxout(4)  => 4 channels
    conv2  4 -> 16, 3x3 \
    conv3  4 -> 16, 5x5  } multi-scale, concatenated => 48 channels
    conv4  4 -> 16, 7x7 /
    MaxPool 7x7, stride 1 (no padding)
    conv5  48 -> 1, 6x6 (no padding)  -> BReLU (clamp to 0..1)

It was trained on 16x16 patches, so on a full image it produces one transmission value for
every 16x16 window (the output is 15 px smaller than the input; math_core pads to compensate).
"""
import os
import torch
import torch.nn as nn

try:                      # works inside Streamlit and also from plain scripts
    import streamlit as st
    _cache = st.cache_resource
except Exception:         # pragma: no cover
    from functools import lru_cache
    _cache = lru_cache(maxsize=None)


class Maxout(nn.Module):
    def __init__(self, groups=4):
        super().__init__()
        self.groups = groups

    def forward(self, x):
        n, c, h, w = x.shape
        # output channel g = max over input channels [g*k, g*k + k)   (k = c // groups)
        return x.view(n, self.groups, c // self.groups, h, w).max(dim=2)[0]


class DehazeNet(nn.Module):
    def __init__(self, features=16, groups=4):
        super().__init__()
        self.conv1 = nn.Conv2d(3, features, kernel_size=5)
        self.maxout = Maxout(groups)
        self.conv2 = nn.Conv2d(groups, 16, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(groups, 16, kernel_size=5, padding=2)
        self.conv4 = nn.Conv2d(groups, 16, kernel_size=7, padding=3)
        self.maxpool = nn.MaxPool2d(kernel_size=7, stride=1)
        self.conv5 = nn.Conv2d(48, 1, kernel_size=6)
        self.brelu = nn.Hardtanh(0.0, 1.0)

    def forward(self, x):
        # x: (N, 3, H, W) RGB with raw 0..255 values
        x1 = self.maxout(self.conv1(x))
        x2 = torch.cat((self.conv2(x1), self.conv3(x1), self.conv4(x1)), dim=1)
        x3 = self.maxpool(x2)
        return self.brelu(self.conv5(x3))


def _read_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # old-format checkpoint / old torch version: fall back (this is your own file)
        return torch.load(path, map_location="cpu", weights_only=False)


@_cache
def load_ai_model(weights_path=None):
    """Load DehazeNet. Raises a clear error instead of silently running with random weights."""
    if weights_path is None:
        weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dehazenet.pth")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"DehazeNet weights not found: {weights_path}")

    data = _read_checkpoint(weights_path)
    state = data.state_dict() if hasattr(data, "state_dict") else data

    model = DehazeNet()
    model.load_state_dict(state, strict=True)   # strict: any mismatch is an error, never ignored
    model.eval()
    return model
