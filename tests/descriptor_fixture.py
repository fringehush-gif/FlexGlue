import torch
from torch import nn


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 1)

    def forward(self, x):
        return [self.conv(x)]


class TinyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 8, 1)

    def forward(self, features):
        return self.conv(features[0])


def descriptor_state():
    torch.manual_seed(7)
    backbone = TinyBackbone()
    head = TinyHead()
    descriptor_head = nn.Linear(8, 4)
    return {
        **{"extractor.backbone." + k: v for k, v in backbone.state_dict().items()},
        **{"extractor.head." + k: v for k, v in head.state_dict().items()},
        **{
            "extractor.descriptor_head." + k: v
            for k, v in descriptor_head.state_dict().items()
        },
    }
