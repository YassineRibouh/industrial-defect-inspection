import pytest
import torch

from defect_inspect.metrics import validation_metrics


def test_aupro_weights_each_defect_region_equally() -> None:
    masks = torch.tensor([[[1, 0, 1, 1]], [[0, 0, 0, 0]]], dtype=torch.bool)
    maps = torch.tensor([[[0.0, 1.0, 2.0, 2.0]], [[1.0, 1.0, 1.0, 1.0]]])
    result = validation_metrics(
        torch.tensor([1, 0]), torch.tensor([2.0, 1.0]), masks, maps
    )
    assert result["image_auroc"] == 1
    assert result["pixel_auroc"] == pytest.approx(2 / 3)
    assert result["aupro_30"] == pytest.approx(0.5)
