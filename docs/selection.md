# Model selection

The experiment compared 12 export configurations across 12 products. A candidate had to come within one percentage point of the best mean image AUROC and five percentage points of the lowest mean false-reject rate. Each product had equal weight.

| Export | Mean image AUROC | Mean good parts flagged |
|---|---:|---:|
| Required | ≥ 93.6456% | ≤ 52.8333% |
| PatchCore 1% FP16 | 93.6122% | 47.8333% |
| EfficientAD-S FP16 | 94.6456% | 53.2222% |

No export passed both tests. PatchCore had the lowest mean false-reject rate and missed the AUROC requirement by 0.0333 percentage points. The fallback rule selected it for a supervised demonstration. The custom model's 225 validation false alarms fell to 222 for the exported version at its own validation cutoff.

![Validation review workload by product](review_load.svg)

## Evaluation design

The VisA test partition was split into validation and holdout sets. Validation determined the model and product cutoffs. The final CPU evaluation used the frozen ONNX graphs with FP16 backbone storage and FP32 execution. All 1,080 validation scores were checked against the reference before scoring the holdout.

A visual check found similar candle images. Different image IDs cannot rule out repeated captures of the same physical part. Localization metrics cover the center crop only.

[Final evaluation and interruption record](p5.md) · [CPU implementation](../src/defect_inspect/inference.py)
