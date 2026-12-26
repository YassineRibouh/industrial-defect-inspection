import torch

from defect_inspect.patchcore import FeatureExtractor, score_patches, select_coreset


def test_extractor_shape_and_frozen_statistics() -> None:
    model = FeatureExtractor(pretrained=False)
    model.train()
    assert not model.backbone.training
    assert all(not p.requires_grad for p in model.parameters())
    output = model(torch.zeros(2, 3, 224, 224))
    assert output.shape == (2, 1536, 28, 28)
    assert torch.isfinite(output).all() and not output.requires_grad


def test_coreset_coverage_and_reproducibility() -> None:
    points = torch.tensor(
        [[0.0, 0.0], [0.0, 0.1], [0.0, 0.2], [0.0, 0.3], [10.0, 0.0], [20.0, 0.0]]
    )
    greedy = select_coreset(points, 3)
    random = select_coreset(points, 3, method="random")
    assert greedy.shape == random.shape == (3, 2)
    assert torch.equal(greedy, select_coreset(points, 3))
    assert (
        torch.cdist(points, greedy).amin(1).max()
        < torch.cdist(points, random).amin(1).max()
    )


def test_projection_preserves_original_vectors() -> None:
    points = torch.eye(12)
    chosen = select_coreset(points, 5, projection_dim=3)
    assert chosen.shape == (5, 12)
    assert len(set(chosen.argmax(dim=1).tolist())) == 5
    assert (torch.cdist(chosen, points).amin(1) == 0).all()


def test_black_square_scores_above_clean() -> None:
    # Identity descriptors isolate the scoring stage from backbone weights.
    images = torch.ones(2, 3, 32, 32)
    images[1, :, 10:22, 10:22] = 0
    scores, heat = score_patches(images, torch.ones(1, 3), (32, 32))
    assert scores[1] > scores[0]
    assert heat.shape == (2, 1, 32, 32)
    assert heat[1, 0, 16, 16] > heat[1, 0, 0, 0]
