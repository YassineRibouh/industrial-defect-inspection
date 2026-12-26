import shutil
from pathlib import Path

import pytest
import torch
from PIL import Image

from defect_inspect.data import VisaDataset

ROOT = Path(__file__).parent / "fixtures/visa"


def test_length_and_split_filtering() -> None:
    assert len(VisaDataset(ROOT, ROOT / "1cls.csv", "board", split="train")) == 1
    assert len(VisaDataset(ROOT, ROOT / "1cls.csv", "board", split="test")) == 2
    assert len(VisaDataset(ROOT, ROOT / "val.csv", "board")) == 1
    with pytest.raises(ValueError, match="Choose train or test"):
        VisaDataset(ROOT, ROOT / "1cls.csv", "board")


def test_image_shape_and_normalization() -> None:
    image, _, _ = VisaDataset(ROOT, ROOT / "1cls.csv", "board", split="train")[0]
    assert image.shape == (3, 224, 224) and image.dtype == torch.float32
    expected = -torch.tensor([0.485, 0.456, 0.406]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )
    torch.testing.assert_close(image[:, 0, 0], expected)
    raw, _, _ = VisaDataset(
        ROOT, ROOT / "1cls.csv", "board", split="train", normalize=False
    )[0]
    assert raw.shape == image.shape and raw.dtype == image.dtype
    torch.testing.assert_close(raw, torch.zeros_like(raw))


def test_labels_and_normal_mask() -> None:
    data = VisaDataset(ROOT, ROOT / "1cls.csv", "board", split="test")
    assert [data[i][1] for i in range(len(data))] == [0, 1]
    assert not data[0][2].any()


def test_mask_alignment_in_both_layouts(tmp_path: Path) -> None:
    for source, dest in [
        ("test/bad", "Data/Images/Anomaly"),
        ("ground_truth/bad", "Data/Masks/Anomaly"),
    ]:
        target = tmp_path / "board" / dest / "003.png"
        target.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "board" / source / "003.png", target)
    for root in (ROOT, tmp_path):
        image, _, mask = VisaDataset(
            root, ROOT / "val.csv", "board", resize=16, crop=12
        )[0]
        assert image.shape[1:] == mask.shape == (12, 12)
        assert mask.dtype == torch.bool
        expected = torch.zeros_like(mask)
        expected[2:8, 4:8] = True
        assert torch.equal(mask, expected)
        assert torch.equal((image[0] * 0.229 + 0.485) > 0.5, mask)


def test_letterbox_keeps_an_edge_defect_and_pads_with_normalized_zero(
    tmp_path: Path,
) -> None:
    image = Image.new("RGB", (8, 4))
    mask = Image.new("L", (8, 4))
    image.putpixel((7, 0), (255, 255, 255))
    mask.putpixel((7, 0), 255)
    image.save(tmp_path / "test.png")
    mask.save(tmp_path / "mask.png")
    manifest = tmp_path / "val.csv"
    manifest.write_text("category,label,image,mask\nboard,anomaly,test.png,mask.png\n")

    tensor, label, target = VisaDataset(
        tmp_path, manifest, "board", resize=8, crop=8, letterbox=True
    )[0]
    assert tensor.shape == (3, 8, 8)
    assert label == 1
    assert not tensor[:, :2].any() and not tensor[:, 6:].any()
    assert target.nonzero().tolist() == [[2, 7]]
    assert (tensor[:, 2, 7] > 0).all()
