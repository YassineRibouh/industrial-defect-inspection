"""Training schedule for the EfficientAD runner."""

from typing import Literal, TypedDict

from torch.optim import Optimizer
from torch.optim.lr_scheduler import StepLR

DECAY_FRACTION = 0.95


class EfficientAdSchedule(TypedDict):
    scheduler: StepLR
    interval: Literal["step"]


def efficientad_lr_schedule(
    optimizer: Optimizer, max_steps: int
) -> EfficientAdSchedule:
    """Advance the learning rate schedule once per optimizer update."""
    return {
        "scheduler": StepLR(
            optimizer, step_size=int(DECAY_FRACTION * max_steps), gamma=0.1
        ),
        "interval": "step",
    }
