# VisA defect inspection

[![CI](https://github.com/YassineRibouh/industrial-defect-inspection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/YassineRibouh/industrial-defect-inspection/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch training](https://img.shields.io/badge/PyTorch-training-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![ONNX Runtime CPU](https://img.shields.io/badge/ONNX%20Runtime-CPU-335C81?style=flat&logo=onnx&logoColor=white)
![FastAPI API](https://img.shields.io/badge/FastAPI-API-009688?style=flat&logo=fastapi&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat&logo=docker&logoColor=white)
![License MIT](https://img.shields.io/badge/License-MIT-485767?style=flat)

**How much manual inspection does it take to catch nearly every defect?** Across 12 product categories, a PatchCore detector caught **587 of 600 defects** on the holdout. It also flagged **224 of 482 good parts** for review.

![PCB3 validation example showing the original board, 224 × 224 model crop, anomaly heatmap and Review decision](docs/inspection.png)

**Why this board went to review.** The strongest response is near the component at the lower right. The score of **76.86** exceeded the PCB3 cutoff of **33.43**. The validation label confirms a defective part.

*Validation image from [VisA, Zou et al.](docs/attribution.md), resized, cropped and overlaid in the local app. The displayed time is for this request.*

## When a good board triggers an alarm

![Normal PCB4 validation board, model crop and archived anomaly overlay with a peak near the upper-left mounting hole](docs/pcb4-false-alarm.jpg)

**PCB4 · False positive.** This board is labeled good. The strongest response falls near the upper-left mounting hole. At **38.01**, its score exceeded the PCB4 cutoff of **31.14**. I chose the highest-scoring good PCB4 validation image to show an extreme case. The overlay alone cannot tell us why that area looked unusual.

Scores measure distance from familiar patches. Compare each score with its product cutoff. The colors are scaled separately for each image.

*Image from [VisA, Zou et al.](docs/attribution.md). The overlay uses the recorded 28 × 28 validation map.*

## Results

**[Open the interactive evaluation report](https://yassineribouh.github.io/industrial-defect-inspection/validation.html)** to compare all 12 products. Switch between **Holdout**, **Validation** and **Engineering** to explore the results and design decisions. No installation is required.

I split the VisA test partition into validation and holdout sets. I used validation to compare models and set cutoffs, then froze both before evaluating the holdout.

| Metric | Validation | Independent holdout |
|---|---:|---:|
| Image AUROC | 93.61% | **92.91%** |
| Pixel AUROC | 97.50% | **97.54%** |
| AUPRO up to 30% false positive rate | 83.66% | **85.14%** |
| Defect recall | 100% | **97.83%** |
| Good parts flagged | 46.25% | **46.47%** |

AUROC and AUPRO give each product equal weight. Recall and false alarms pool individual images. The table below shows what those rates mean for the holdout workload.

| Independent holdout · 1,082 images | Sent to review | No flag |
|---|---:|---:|
| Defective | 587 | 13 |
| Good | 224 | 258 |
| **Total** | **811** | **271** |

An operator would review **811 of 1,082 images** in this sample. Nine of the 13 misses came from two products, capsules and macaroni 2. With 13 defective parts among the 271 unflagged images, I would keep an operator in the loop and avoid automatic acceptance.

[Per-product results and evaluation protocol](docs/p5.md) · [Model selection](docs/selection.md) · [Aggregate data](results/p5_holdout.json)

## Speed vs accuracy

**PatchCore 1% FP16 flagged the fewest good parts.** EfficientAD-S FP16 ranked images best, but sent 22 more good parts to review. Each export used its own per-product cutoff to catch all 600 validation defects. Only the [frozen fallback](docs/selection.md) went to the holdout.

| Model | Storage | Val image AUROC | Good flagged / 480 | CPU median (ms) | GPU median (ms) | MB / product |
|---|---|---:|---:|---:|---:|---:|
| PatchCore 1% | FP32 | 0.9362 | 223 | 89.48 | 18.80 | 135.57 |
| **PatchCore 1%** | **FP16** | 0.9361 | **222** | 97.23 | 18.89 | 85.93 |
| PatchCore 1% | INT8 | 0.9325 | 259 | **64.24** | N/M | 60.06 |
| PatchCore 5% | FP32 | 0.9347 | 244 | 266.24 | 37.06 | 274.98 |
| PatchCore 5% | FP16 | 0.9346 | 243 | 262.99 | 37.02 | 225.34 |
| PatchCore 5% | INT8 | 0.9283 | 303 | 238.83 | N/M | 199.47 |
| PatchCore 10% | FP32 | 0.9300 | 250 | 459.92 | 60.13 | 449.24 |
| PatchCore 10% | FP16 | 0.9300 | 250 | 435.91 | 59.78 | 399.60 |
| PatchCore 10% | INT8 | 0.9224 | 283 | 462.36 | N/M | 373.71 |
| EfficientAD-S | FP32 | 0.9464 | 243 | 199.76 | 21.94 | 32.62 |
| EfficientAD-S | FP16 | **0.9465** | 244 | 201.65 | 22.48 | 16.52 |
| EfficientAD-S | INT8 | 0.8829 | 304 | 217.40 | N/M | 8.26 |

[Validation metrics](results/exported_val_mean.csv) average AUROC and file size across 12 products. [Benchmarks](results/benchmark_exported.csv) report one median per product. The table takes the median of those 12 timings on an i7-14700HX (four threads) and an RTX 4060 Laptop GPU. **N/M** means unmeasured because profiling found no CUDA INT8 convolution.

- **FP16 saved space.** EfficientAD-S nearly halved in size. PatchCore 1% shrank by 37% because its bank stayed FP32. Both ran in FP32 on CPU and GPU.
- **The fastest CPU export cost more reviews.** PatchCore 1% INT8 flagged 37 more good parts than its FP16 counterpart.
- **EfficientAD-S lost accuracy in INT8.** Only 7 of 22 convolutions ran in INT8. Map normalization retained FP32-derived quantiles. Their contribution to the drop remains untested.
- **Larger banks cost more.** Moving from 1% to 5% or 10% increased latency and memory use without improving image AUROC or reducing false alarms.

All **48/48 FP32 exports** passed scale-aware score and heatmap tolerances with matching validation AUROC and rejection counts. Disabling cuDNN TF32 reduced the maximum PyTorch GPU vs ONNX score gap on PCB3 from 0.187973 to 0.000168.

## System architecture

```mermaid
flowchart TD
    A[VisA training and validation] --> B[PatchCore]
    A --> C[EfficientAD-S]
    B --> D[Compare 12 export configurations]
    C --> D
    D --> E[Freeze PatchCore and product cutoffs]
    E --> F[ONNX Runtime on CPU]
    F --> G[Holdout evaluation]
    F --> H[FastAPI]
    H --> I[Gradio inspection view]
```

### How the inspection works

1. **Learn normal appearance.** A WideResNet-50 extracts patch features from good parts. Each product has its own memory bank containing a 1% sample selected for coverage.
2. **Score a new image.** Resize the short edge to 256 pixels and take a 224 × 224 center crop. Compare each patch with its nearest stored example. The largest distance sets the image score.
3. **Decide.** Flag scores at or above the lowest validation defect score for that product. This caught every validation defect by construction. The cutoffs stayed fixed for the holdout.

The crop excluded 18 entire validation defect annotations and clipped 43 more. Even a strong heatmap inside the crop cannot establish coverage of the whole part.

## Engineering contributions

- Implemented [PatchCore feature extraction and coreset selection](src/defect_inspect/patchcore.py) and compared backbone and input changes in controlled runs.
- Built the [ONNX export](scripts/export_patchcore.py) and checked score and decision agreement across CPU environments.
- Packaged the [inspection API](src/defect_inspect/api/main.py) and [Gradio interface](demo/ui/app.py) as separate Docker services.
- Evaluated the frozen model on the holdout and [documented the recovery of 34 missing maps](docs/p5.md#execution-and-interruption-record). Each image contributed one decision.

### What changed during development

| Stage | Finding |
|---|---|
| M1 | The ResNet-18 baseline flagged 334 of 480 good validation parts. |
| M2 | Custom PatchCore reduced that count to 225 at the same validation recall. |
| M2b | Changing input geometry added 6.71 image AUROC points in the ablation. Several input properties changed together. |
| M3 | EfficientAD-S ranked images better but flagged more good parts. |
| V2 | No candidate met both selection targets. I froze the PatchCore fallback for evaluation. |

## CPU deployment

I tested the [inference pipeline](src/defect_inspect/inference.py) in a Linux container with a four-CPU quota. Timings describe this setup and workload.

| Measurement | Result |
|---|---:|
| Runtime | ONNX Runtime CPU |
| Warm median inference by product | 62.54 to 85.40 ms |
| Warm p90 inference by product | 63.93 to 93.05 ms |
| Exact matches against Windows validation scores | 1,080 / 1,080 |
| Changed review decisions | 0 |
| Slowest measured product switch over HTTP | 3.10 s |

Switching products loads a different model. For a line inspecting one product at a time, warm inference is the more useful measurement. A mixed-product line would need a separate throughput test.

## Run the tests

Run the API and preprocessing tests in a fresh Python 3.12 environment from the repository root.

```sh
python -m pip install -e . -r requirements/api-test.txt
python -m pytest -q tests/test_smoke.py tests/test_local_inference.py tests/test_api.py
```

The live Docker demo requires separately prepared model files and examples. The [interactive report](https://yassineribouh.github.io/industrial-defect-inspection/validation.html) displays recorded results and runs without those assets.

**Yassine Ribouh** · [MIT license for code](LICENSE) · [Dataset and method credits](docs/attribution.md)
