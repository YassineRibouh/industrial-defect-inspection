# Credits

## Sources

- **Code.** Yassine Ribouh, 2026. See the [MIT license](../LICENSE). The project license covers original code. Third-party material has its own terms.
- **Dataset.** Visual Anomaly (VisA), Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer, 2022. [AWS dataset record](https://registry.opendata.aws/visa/) · [Paper](https://arxiv.org/abs/2207.14315) · [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The validation split, metrics and charts are derived analyses. The [PCB3 example](inspection.png) is a cropped screenshot of the validation interface. It shows the resized photograph, a center crop and an anomaly overlay with the model decision. The [PCB4 false positive](pcb4-false-alarm.jpg) shows validation image PCB4 Normal 0026, resized and cropped alongside its archived PatchCore map. The overlay scales the 28 × 28 patch scores to the range of this image. No endorsement is implied.
- **Methods.** [PatchCore](https://arxiv.org/abs/2106.08265) and [EfficientAD](https://arxiv.org/abs/2303.14535).
- **Backbone.** [Pinned timm WideResNet-50 checkpoint](https://huggingface.co/timm/wide_resnet50_2.racm_in1k/tree/30f73aceaaa1911830a9795b83ab1908dba18719). Model weights and memory banks are excluded from the source distribution.
