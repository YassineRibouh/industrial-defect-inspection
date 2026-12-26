"""Frozen patch descriptors, coreset selection, and nearest-neighbor anomaly scores."""

import math

import timm
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class FeatureExtractor(nn.Module):
    """Extract aligned layer-2 and layer-3 descriptors from ImageNet WideResNet-50."""

    def __init__(self, *, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "wide_resnet50_2",
            pretrained=pretrained,
            features_only=True,
            out_indices=(2, 3),
        )
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "FeatureExtractor":
        """Keep the frozen backbone's batch-normalization statistics fixed."""
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, images: Tensor) -> Tensor:
        """Pool and align the two feature scales into one descriptor per patch."""
        fine, coarse = self.backbone(images)
        fine = F.avg_pool2d(fine, 3, stride=1, padding=1)
        coarse = F.avg_pool2d(coarse, 3, stride=1, padding=1)
        coarse = F.interpolate(
            coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False
        )
        return torch.cat((fine, coarse), dim=1)


@torch.no_grad()
def select_coreset(
    patches: Tensor,
    count: int,
    *,
    method: str = "greedy",
    seed: int = 42,
    projection_dim: int = 128,
    selection_device: torch.device | None = None,
) -> Tensor:
    """Select original descriptors; use projected distances only to choose centers."""
    if (
        patches.ndim != 2
        or not patches.is_floating_point()
        or not 0 < count <= len(patches)
    ):
        raise ValueError("Expected a floating [N,D] tensor and 1 <= count <= N")
    if method not in {"random", "greedy"} or projection_dim < 1 or patches.shape[1] < 1:
        raise ValueError("Expected random or greedy sampling and positive dimensions")
    if count == len(patches):
        return patches.clone()
    rng = torch.Generator(device=patches.device).manual_seed(seed)
    if method == "random":
        indices = torch.randperm(len(patches), device=patches.device, generator=rng)
        return patches[indices[:count]]

    device = selection_device or patches.device
    rng = torch.Generator(device=device).manual_seed(seed)
    if patches.shape[1] > projection_dim:
        projection = torch.randn(
            patches.shape[1], projection_dim, device=device, generator=rng
        ) / math.sqrt(projection_dim)
        features = torch.empty(len(patches), projection_dim, device=device)
        for start in range(0, len(patches), 4096):
            block = patches[start : start + 4096].to(device=device, dtype=torch.float32)
            features[start : start + len(block)] = block @ projection
    else:
        features = patches.to(device=device, dtype=torch.float32)
    norms = features.square().sum(dim=1)
    closest = torch.full_like(norms, float("inf"))
    indices = torch.empty(count, device=device, dtype=torch.long)
    center = torch.randint(len(patches), (1,), device=device, generator=rng)
    for i in range(count):
        indices[i] = center[0]
        vector = features.index_select(0, center)[0]
        distances = (
            norms + norms.index_select(0, center) - 2 * torch.mv(features, vector)
        ).clamp_min_(0)
        torch.minimum(closest, distances, out=closest)
        closest.index_fill_(0, center, -1)
        center = closest.argmax().reshape(1)
    return patches[indices.to(patches.device)]


@torch.no_grad()
def score_patches(
    descriptors: Tensor, bank: Tensor, image_size: tuple[int, int]
) -> tuple[Tensor, Tensor]:
    """Return maximum patch distances and image-sized, Gaussian-smoothed heatmaps."""
    if (
        descriptors.ndim != 4
        or bank.ndim != 2
        or not len(bank)
        or descriptors.shape[1] != bank.shape[1]
    ):
        raise ValueError("Expected [B,D,H,W] features and a nonempty [N,D] bank")
    b, d, h, w = descriptors.shape
    queries = descriptors.permute(0, 2, 3, 1).reshape(-1, d).float()
    bank = bank.float()
    nearest = []
    for start in range(0, len(queries), 512):
        query = queries[start : start + 512]
        best = query.new_full((len(query),), float("inf"))
        for offset in range(0, len(bank), 4096):
            chunk = bank[offset : offset + 4096]
            best = torch.minimum(best, torch.cdist(query, chunk).amin(dim=1))
        nearest.append(best)
    return score_patch_grid(torch.cat(nearest).reshape(b, 1, h, w), image_size)


def score_patch_grid(
    grid: Tensor, image_size: tuple[int, int]
) -> tuple[Tensor, Tensor]:
    """Reduce and smooth the grid of nearest-neighbor distances."""
    scores = grid.amax(dim=(1, 2, 3))
    heat = F.interpolate(grid, size=image_size, mode="bilinear", align_corners=False)
    radius = 16
    offsets = torch.arange(-radius, radius + 1, device=heat.device, dtype=heat.dtype)
    kernel = torch.softmax(-0.5 * (offsets / 4.0).square(), dim=0)
    heat = F.conv2d(
        F.pad(heat, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1)
    )
    heat = F.conv2d(
        F.pad(heat, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1)
    )
    return scores, heat
