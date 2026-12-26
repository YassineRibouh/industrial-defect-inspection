# VisA defect inspection

**How much manual inspection does it take to catch nearly every defect?** Across 12 product categories, a PatchCore detector caught **587 of 600 defects** on the holdout. It also sent **224 of 482 good parts** to an operator.

![PCB3 validation example showing the original board, 224 × 224 model crop, anomaly heatmap and Review decision](docs/inspection.png)

**Why this board went to review.** The strongest response is near the component at the lower right. The score of **76.86** exceeded the PCB3 cutoff of **33.43**. The validation label confirms a defective part. The heatmap shows where the model responded, and each image has its own color scale.

*Validation image from [VisA, Zou et al.](docs/attribution.md), resized, cropped and overlaid in the local app. The displayed time is for this request.*

## Explore the results

Download [the interactive report](docs/validation.html) using GitHub’s **Download raw file** button and open it in a browser. It works offline without Python, model weights or a dataset download. Select **Holdout** to compare products.

| Independent holdout · 1,082 images | Sent to review | No flag |
|---|---:|---:|
| Defective | 587 | 13 |
| Good | 224 | 258 |
| **Total** | **811** | **271** |

The detector reached **97.83% recall** at a **46.47% false alarm rate**. Nine of the 13 misses came from two products, capsules and macaroni 2. With 13 defective parts among the 271 unflagged images, I would keep an operator in the loop and avoid automatic acceptance.

[Per-product results and evaluation protocol](docs/p5.md) · [Model selection](docs/selection.md) · [Aggregate data](results/p5_holdout.json)

## How the inspection works

1. **Learn normal appearance.** A WideResNet-50 extracts patch features from good parts. Each product has its own memory bank containing a 1% sample selected for coverage.
2. **Score a new image.** Resize the short edge to 256 pixels and take a 224 × 224 center crop. Compare each patch with its nearest stored example. The largest distance sets the image score.
3. **Decide.** Flag scores at or above the lowest validation defect score for that product. This caught every validation defect by construction. The cutoffs stayed fixed for the holdout.

The crop excluded 18 entire validation defect annotations and clipped 43 more. Even a strong heatmap inside the crop cannot establish coverage of the whole part.

## What changed during development

| Stage | Finding |
|---|---|
| M1 | The ResNet-18 baseline flagged 334 of 480 good validation parts. |
| M2 | Custom PatchCore reduced that count to 225 at the same validation recall. |
| M2b | Changing input geometry added 6.71 image AUROC points in the ablation. Several input properties changed together. |
| M3 | EfficientAD-S ranked images better but flagged more good parts. |
| V2 | No candidate met both selection targets. I froze the PatchCore fallback for evaluation. |

## Code and tests

[PatchCore](src/defect_inspect/patchcore.py) · [ONNX inference](src/defect_inspect/inference.py) · [FastAPI](src/defect_inspect/api/main.py) · [Gradio interface](demo/ui/app.py)

Linux CPU inference matched all 1,080 reference validation scores. Warm median inference ranged from 62.54 to 85.40 ms across products. Switching products took up to 3.10 seconds.

Run the API and preprocessing tests in a fresh Python 3.12 environment from the repository root.

```sh
python -m pip install -e . -r requirements/api-test.txt
python -m pytest -q tests/test_smoke.py tests/test_local_inference.py tests/test_api.py
```

The live Docker demo requires separately prepared model files and examples. The offline report contains recorded results and runs without those assets.

**Yassine Ribouh** · [MIT license for code](LICENSE) · [Dataset and method credits](docs/attribution.md)
