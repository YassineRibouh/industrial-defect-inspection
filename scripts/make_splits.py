"""Freeze balanced validation and holdout manifests from official test metadata."""

import csv
import random
from collections import defaultdict
from pathlib import Path

SOURCE = Path("data/visa/split_csv/1cls.csv")


def make_splits(source: Path, destination: Path) -> None:
    """Write deterministic category- and label-stratified validation and holdout CSVs."""
    groups: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    seen: set[str] = set()
    with source.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "test":
                continue
            image = row["image"]
            if image in seen:
                raise ValueError(f"Duplicate official test image: {image}")
            seen.add(image)
            groups[row["object"], row["label"]].append((image, row["mask"]))
    if not groups:
        raise ValueError("Official manifest contains no test samples")

    partitions: dict[str, list[tuple[str, str, str, str]]] = {"val": [], "holdout": []}
    rng = random.Random(42)
    for (category, label), items in sorted(groups.items()):
        items.sort()
        rng.shuffle(items)
        middle = len(items) // 2
        print(f"{category:12} {label:9} val={middle} holdout={len(items) - middle}")
        for name, subset in (("val", items[:middle]), ("holdout", items[middle:])):
            partitions[name].extend(
                (category, label, img, mask) for img, mask in subset
            )

    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in partitions.items():
        with (destination / f"{name}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(("category", "label", "image", "mask"))
            writer.writerows(sorted(rows))


if __name__ == "__main__":
    make_splits(SOURCE, Path("splits"))
