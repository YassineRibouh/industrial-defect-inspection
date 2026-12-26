import pytest
import torch

from defect_inspect.efficientad import efficientad_lr_schedule


def test_learning_rate_drops_after_update_1900_of_2000() -> None:
    weight = torch.nn.Parameter(torch.zeros(1))
    weight.grad = torch.ones_like(weight)
    optimizer = torch.optim.Adam([weight], lr=1e-4)
    config = efficientad_lr_schedule(optimizer, max_steps=2000)
    assert config["interval"] == "step"
    scheduler = config["scheduler"]

    for _ in range(1899):
        optimizer.step()
        scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([1e-4])

    optimizer.step()
    scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([1e-5])

    optimizer.step()
    scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([1e-5])
