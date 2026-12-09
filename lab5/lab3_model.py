"""Load the speaker encoder trained in laboratory work 3."""

from pathlib import Path

import torch

from lab3.ResNetBlocks import BasicBlock
from lab3.exercises_blank import ResNet


CHECKPOINT_PATH = (
    Path(__file__).resolve().parent.parent
    / 'data' / 'lab3_models' / 'lab3_model_0039.pth'
)


def load_lab3_model(device):
    model = ResNet(
        BasicBlock,
        layers=[3, 4, 6, 3],
        activation=torch.nn.ReLU,
        num_filters=[32, 64, 128, 256],
        nOut=1211,
        encoder_type='SP',
        n_mels=40,
        log_input=True,
    )
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model_state = {
        name[6:]: value
        for name, value in checkpoint['model'].items()
        if name.startswith('__S__.')
    }
    model.load_state_dict(model_state)
    return model.to(device).eval()
