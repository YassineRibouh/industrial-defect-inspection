# V3 pre-registration | Frozen visual features for VisA

29 December 2026 | C2 | baseline commit `e7d6a1e` | amendment 2, pending C3 approval

This document fixes the comparison before any candidate fit or score. C1 timed only
a frozen small encoder on synthetic input. No new candidate accuracy was inspected.
The only authorized deliverable at this stage is this plan. Keep v1 as the public
fallback. No deployment, weight distribution or release is implied.

## Amendment 2 | Before scoring

Publish this plan on GitHub before any candidate experiment. C3 still needs
owner approval. Full validation recall defines the operating point. V1 stays
the product if no v3 candidate clears all product requirements. Freeze both
winner assignments together before any final scoring. No new scores informed
this amendment.

## Experiment set and expectation

29 December 2026, before model fitting or scoring. Include A672 alongside A448 and B. Select
the best native accuracy result independently of deployment qualification.
The primary question is whether any full-frame model reduces unnecessary
reviews at full validation recall while improving ranking and localization.
Separately, which qualifying model can serve an occasional live demo?

I expect A448 to be the easiest to serve and B to rank defects best.
A672 may improve small-defect localization over A448. At a fixed bank
fraction it uses 2.25 times as many patches and about 5.06 times the
pairwise comparisons. Full coverage can add background and square
resizing can distort parts. The worst-case defect cutoff may remain
difficult even if average image AUROC improves. No winner is assumed.

## Fixed inputs and reference

Use the existing seed-42 split. Check the SHA-256 of the official split manifest
`a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995` and
the validation manifest `7ec3a951ebb69119120d2217f3157bb39b762e0d043f42086c9a67fb57f49de8`.
Read only the 8,659 official training normals and the 1,080 registered validation
images (480 normal, 600 anomalous, 50 anomalies per product). Fit each product
independently. No validation labels in feature fitting, bank selection, learning,
normalization or checkpoint selection. Reuse validation exclusively for the
registered comparisons and decision thresholds. Prior v1 use makes this a
development set. No unbiased generalization claim.

The [frozen v1 fallback](selection.md) is PatchCore 1% with FP16 weights and
FP32 execution. [Validation source](../results/exported_val_mean.csv).
At its unchanged cutoffs the macro false-reject rate (FRR) is 47.833333%,
while pooled FRR is 222/480 = 46.25%. Keep these denominators distinct.
The v1 image AUROC floor across products is 76.80%. Do not refit v1.

## Registered candidates

Use RGB, direct bicubic square resize with antialiasing of the entire image,
ImageNet mean and standard deviation, no crop, masking, test augmentation,
synthetic anomalies or backbone updates. No self-supervised pretraining.
Run seeds 0, 1, 2 independently. Use FP32 for the reference, with TF32 off.
Record exact revisions and file hashes before loading. Pin one dependency
environment per stage. Stop on missing licensing evidence.

**A448 and A672. AnomalyDINO-style retrieval at 448 and 672 px.** Frozen
[facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small),
ViT-S/14 without registers, revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`,
SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.
Use the last normalized block output, discard CLS, L2-normalize the
384-dimensional descriptors. A448 uses 448 x 448 inputs and 1,024 patches.
A672 uses 672 x 672 inputs and 2,304 patches. Keep all other choices fixed. Sort training paths, then use row-major
patch order. Draw floor(0.01 x number of patches) unique descriptors uniformly
with NumPy PCG64 per seed and product. Reuse deterministic frozen features.
Store FP32 descriptors. For each query patch use 1 minus maximum cosine
similarity with the product bank. Exact search in chunks of at most 4,096
reference patches, retaining running maxima. No approximate index.
The one-percent sample and absence of foreground masking are deliberate
adaptations of the [full-shot protocol](https://openaccess.thecvf.com/content/WACV2025/supplemental/Damm_AnomalyDINO_Boosting_Patch-Based_WACV_2025_supplemental.pdf).
Build the banks independently at each resolution. Do not select a
different resolution by product or sweep bank sizes.

**B. Class-specific Dinomaly, 392 x 392.** Frozen
[DINOv2 ViT-B/14 with registers](https://huggingface.co/facebook/dinov2-with-registers-base),
768 channels, 28 x 28 patch grid. This is the Base encoder in the
[VisA script](https://github.com/guojiajeremy/Dinomaly/blob/main/dinomaly_visa_sep.py)
(script blob `ab771b636c9a00b51f797f6a963baa50a2b4abad`).
Replace its 448-to-392 center crop with a direct full-frame resize to 392.
Extract zero-based blocks 2 through 9 inclusive. Exclude CLS and register
tokens from spatial maps. Use the reference noisy MLP bottleneck (dropout
0.2), eight linear-attention decoder blocks and two groups of four layers.
Train only bottleneck and decoder for 5,000 optimizer steps per product and
seed, effective batch 16, shuffled training normals, no early stopping.
Follow the reference stable AdamW with AMSGrad, betas (0.9, 0.999), epsilon
1e-8, weight decay 1e-4, 100-step warmup, cosine decay from 0.002 to 0.0002.
Use the reference global cosine hard-mining loss with factor 0.1 and p
increasing linearly from 0 to 0.9 over 1,000 steps. Evaluate only the last
checkpoint. Average the two groupwise spatial cosine-distance maps.
No ViT-S substitution if B is expensive.

**Shared scoring.** Image score is the mean of the largest ceil(1% of grid
cells) raw anomaly values, 11 for A448, 24 for A672 and 8 for B. Bilinear upsampling with
align_corners false, no smoothing or per-image min-max scaling. Evaluate
full-frame localization on a common 448 x 448 grid with nearest-neighbor
binary masks. Log any vanished positive masks and stop for review if any
are lost. Keep the primary full-frame metrics separate from historical
v1 crop metrics. Additionally evaluate all three candidates on the original v1
field of view by mapping scores back to source coordinates and applying
the v1 resize and center crop to 224 alongside the same masks. Use this
matched view only for the localization non-regression check.

## Separate success gates

All percentages below are absolute levels. Use unrounded values, equal
product weights and the arithmetic mean across the three seeds. For each
product compute each metric per seed first. Never pool category score scales.

| Validation metric | Frozen v1 | Mandatory v3 gate |
|---|---:|---:|
| Macro image AUROC | 93.6122% | >= 96.50% |
| Lowest product image AUROC, after seed averaging | 76.80% | >= 85.00% |
| Macro pixel AUROC, full frame for v3 | 97.5033% crop | >= 98.00% |
| Macro AUPRO to 30% FPR, full frame for v3 | 83.6632% crop | >= 88.00% |
| Macro FRR at full validation recall | 47.8333% | <= 35.00% |
| Pooled good parts flagged, mean count | 222 of 480 | <= 168 of 480 |

On the matched crop require pixel AUROC and AUPRO at least the original
unrounded v1 values from the CSV. Use [the existing metric implementation](../src/defect_inspect/metrics.py)
with eight-connected regions and normalized AUPRO through 0.30 FPR.
Within each product, pixel AUROC pools all pixels including good images.
A higher image AUROC cannot compensate for a failed pixel gate or vice versa.

The image target is 0.70 percentage points below the 97.2% full-shot
AnomalyDINO-S 448 result and 2.40 below the 98.9% class-specific
[Dinomaly result, Table 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Dinomaly_The_Less_Is_More_Philosophy_in_Multi-Class_Unsupervised_Anomaly_CVPR_2025_paper.pdf).
The pixel target is 0.70 and 0.90 points below their respective pixel
AUROCs. These gaps motivate engineering targets across different protocols.
At 672 px the same image and pixel gates are 1.10 and 0.80 points below
the respective full-shot paper results. The FRR gate requires a 12.83-point reduction and the pooled gate saves at
least 54 reviews. Do not select by published scores.

## Thresholds and reuse safeguards

**Operating rule, not a performance target.** For every product, seed and
native or exported model, set the review threshold to the minimum validation
anomaly score and flag ties. This fixes validation recall at 100% by
construction (50/50 per product, 600/600 overall per seed). A miss at that
operating point invalidates the run and triggers an audit. Never use recall
as a ranking metric or infer future recall from this rule.

Report a supplementary five-fold threshold check per
product and label, assigning sorted image paths cyclically to folds 0 to 4.
Recompute the threshold on the other four folds and count held-out fold
misses and false rejects. This diagnostic never changes the selection.

At freeze, accept below the review threshold. Set the reject boundary to
the larger of the review threshold and the next representable FP32 value
above the highest normal validation score. Review the interval between
boundaries and recommend rejection at or above the upper boundary.
An empty review interval is allowed. Report all zone counts. Human review
remains required for adverse decisions. The binary FRR includes both flagged
zones. Do not infer a future guarantee from zero observed errors.

No threshold tuning after freeze. No extra candidates, best-seed selection,
validation-driven optimizer changes, repeated checkpoint searches or use of
the official test set for model development. Preserve failed runs. Any
material change needs a dated amendment and approval before new runs.

## Deployment benchmarks and resource limits

Target Linux amd64 Azure Container Apps Consumption with one replica,
one active product, batch one and one API worker. Cap the **whole replica**
including Gradio at the [documented CPU/memory combinations](https://learn.microsoft.com/en-us/azure/container-apps/containers).
The older four-vCPU deployment sketch is superseded for v3. No cloud
resource is authorized. Apply the limits only to the deployment distinction.
The two-vCPU profile is the primary deployment test. Report one-vCPU
qualification separately. Failed or missing performance measurements never
remove a candidate from the accuracy comparison or prevent training.

| Replica budget | API quota | UI quota | ORT intra-op | Warm p50 / p95 | API peak RSS | Switch p95 |
|---|---|---|---:|---:|---:|---:|
| 2 vCPU, 4 GiB | 1.5 vCPU, 3 GiB | 0.5 vCPU, 1 GiB | 2 | <= 1.5 / 2.5 s | <= 2.4 GiB | <= 8 s |
| 1 vCPU, 2 GiB | 0.75 vCPU, 1.5 GiB | 0.25 vCPU, 0.5 GiB | 1 | <= 3 / 5 s | <= 1.2 GiB | <= 12 s |

Keep total replica peak memory below 90% of allocation, zero OOMs,
timeouts or request errors, and cold first result within 60 seconds
on each of five cold starts. These are portfolio demo targets. One
product switch includes unloading, checksum verification, loading and
inference. Allow only one active session. Measure memory during switches
and startup as well as steady state. Use ORT CPUExecutionProvider,
inter-op 1, TF32 inapplicable and flush-to-zero enabled. Keep v1's
original thread settings and artifacts intact for its reference measurements.

**Latency definition.** Time sequential HTTP requests from a same-replica
client through the local API, including JPEG decoding, preprocessing,
backbone, bank search or decoder, upsampling, verdict and heatmap encoding.
Exclude WAN, UI rendering and queue wait. Also report raw model time,
CPU throttling and queue wait separately. Fix the request set to the first
ten lexicographically sorted normal validation paths per product. Per
product and seed, warm five requests then time 50, cycling the ten inputs.
Use median and nearest-rank p95 per product. Apply both limits to the worst
product after averaging each percentile across seeds. Run two complete
alphabetical switch cycles across all products after priming the last
product, and report nearest-rank p95 over 24 switches per seed. Average
switch p95 across seeds. Apply safety and memory limits to every run.

First screen in CPU-quota-limited Linux containers with the same resource
split, measuring the UI alongside the API. A laptop thread count is not
a CPU quota. A local pass gives provisional eligibility only. Confirm on
the actual Azure profiles after explicit cloud approval and before claiming
deployment qualification. Until then label Azure performance unverified.
Until the owner requests a demo, keep the static report available and the
live service offline. Prefer a local Docker demo over screen sharing.
Azure is optional and requires separate approval. No standing registry or
always-on service is planned. Keep model distribution deferred.

**Dinomaly latency estimate, not a measurement.** C1 timed only ViT-S/14
at 448 in PyTorch FP32, median 258.07 ms with four CPU threads. Approximate
one transformer block by 12nd² + 2n²d multiply-accumulates for n spatial
tokens and width d. Model B as ten Base encoder blocks to the last tapped
layer plus eight decoder blocks at 12nd² each and one 8nd² bottleneck.
Ignoring special tokens and linear-attention overhead gives about 3.60
times the C1 work at n=784, d=768 versus twelve Small blocks at n=1024,
d=384. This projects 0.93 s on the C1 setup. Scaling inversely with the
API CPU quota gives **2.48 s at 1.5 vCPU** and **4.95 s at 0.75 vCPU**
for model work alone. The same projection for A448 gives 0.69 s and
1.38 s before search. A672's measured 725.63 ms on four threads projects
to 1.94 s and 3.87 s before search. These are rough estimates. CPU type,
contention, memory bandwidth and ONNX optimization can dominate.

Report CPU and GPU latency, peak RSS and VRAM, artifact bytes, cold load
and switching costs beside quality. After explicit GPU approval, benchmark
batch-one inference on the chosen device with five warmups and 50 timed
calls per product and seed using the same ten inputs. Synchronize before
and after timing, report model-only p50 and p95 including retrieval or
decoder, and label the device and precision. Keep host and device timings
separate. Record unavailable measurements as pending. GPU speed is descriptive.

## Pilot, compute and stop rules

1. C3 pilot, fixed in advance. Use candle (easy), capsules and macaroni2
   (weakest v1 products). Frozen v1 image AUROCs are 99.20%, 78.27% and
   76.80% respectively. The corresponding good parts flagged are 6/50,
   24/30 and 40/50. Reuse these product references, not the overall mean.
   Run A448, then A672, then B on the same three products. The former
   Dinomaly latency pre-screen is removed. Slow inference, a failed
   deployment profile or lack of an Azure account cannot stop B training.
   Actual training resource failures still require review.
2. Run all three pilot seeds for each viable candidate. Stop and report
   before C4 if a candidate has nonfinite outputs, missing scores, violates
   the operating rule, averages below 80% image AUROC across pilot products,
   or has both lower macro image AUROC and higher macro FRR than v1 on
   those three products. A stopped candidate cannot advance without an
   approved amendment. No pilot-based retuning. Reuse the original pilot
   scores and fits unchanged in C4. Stop after every phase for approval.
3. Full budget including pilot. Each A resolution gets one feature pass
   over 8,659 training normals and up to 1,080 validation images with
   caching. Build 36 banks per resolution, 72 total. Stream one product
   and resolution at a time. B gets 45,000 pilot updates
   and 135,000 further updates, totaling 180,000 or 2.88 million sample
   presentations. Allow at most 24 aggregate GPU-hours and 48 CPU
   wall-hours of experiments before review. No automatic retries or
   extra seeds. **Before any GPU use** obtain owner choice of RTX 4060
   or A100 after reporting expected runtime, VRAM and output for both.
   The compute ceiling itself grants no permission.
4. Save each run's device, TF32, flush-to-zero, threads, versions, seed,
   source and weight hashes, inputs, elapsed time and peak memory.
   Save every image score, product, split, label, decision and threshold
   with map provenance. Use relative identifiers. Report mean and sample
   standard deviation across seeds per product and overall. Keep raw
   data and models outside Git. No new scores are generated in C2.

## A100 planning estimate

Estimate for one A100, FP32 with TF32 disabled, all three candidates and
all products. These are scheduling assumptions, not measured throughput or
permission to run. Count pilot fits once. Assume B recomputes frozen
features per batch, effective batch 16 and 0.6 to 1.2 seconds per optimizer
step including data loading, encoder forward, decoder training and update.

| Work | Basis | A100-hours |
|---|---|---:|
| B pilot | 3 seeds x 3 products x 5,000 steps | 7.5 to 15 |
| B remaining | 3 seeds x 9 products x 5,000 steps | 22.5 to 45 |
| A448 and A672 | 19,478 cached forward inputs, 72 banks and validation searches | 1 to 3 |
| B validation and checkpoint overhead | 36 fits, 3,240 validation predictions | 2 to 5 |
| GPU parity, timing and final scoring allowance | All eligible exports and up to two distinct winners | 1 to 2 |
| **Full schedule** | **36 B fits plus both A resolutions and overhead** | **34 to 70** |

B alone requires 180,000 steps (2.88 million sample presentations).
At 0.9 seconds per step this is 45 hours, or about 52 hours including
midpoint allowances. Each 0.1 second change per step moves the total by
five hours. Queue delays and CPU-only work are excluded. Allowances are
rough and depend on caching, I/O and which stages run on the GPU.
After a separately approved pilot, substitute observed throughput and
overhead before requesting the remaining budget. The 24 GPU-hour review
stop still applies across devices. Do not start a job that would exceed
the remaining allowance without an approved extension.

## Two independent decisions

**Accuracy winner.** At C4, filter native candidates by every mandatory
quality gate above, including the matched crop, under the operating rule. Rank on
unrounded three-seed means by highest image AUROC, then lowest macro FRR,
highest pixel AUROC, highest AUPRO and finally fixed order A448, A672, B.
No timing, memory, export or cloud condition affects this ranking. Report every candidate and seed.

**Deployment winner.** At C5, assess every quality-qualified candidate,
including those that did not win accuracy. Require native and exported
quality gates, export parity and the two-vCPU resource checks. Rank
qualifying exports by the same rule using exported metrics. Report the
one-vCPU result separately. Use the label provisional for a local proxy
pass. If tests are missing, mark deployment unverified. If none pass, name
no new deployment winner. A local demo can still show the accuracy winner
with its actual resource needs disclosed. Keep the existing public demo
materials unchanged until separately approved.

C5 exports FP32 and FP16-storage versions of eligible models. Preserve FP32 bank and scoring arithmetic.
Exclude INT8 from this selection. Require the existing scale-aware
[export checks](../scripts/export_patchcore.py) for every product and seed
at FP32, including score and map agreement, unchanged ranking metrics and
review counts. Pin the gate to commit `e7d6a1e`. Maximum relative score
error and maximum absolute map error divided by the peak reference map
magnitude must each be <= 1e-5. A zero denominator requires exact agreement.
Reject an unverified port. For FP16 require absolute macro image and pixel AUROC
losses each <= 0.10 percentage point, AUPRO loss <= 0.25 point and
macro FRR increase <= 1 point relative to the same candidate's FP32
seed mean. Recompute the registered validation thresholds for each export.
Prefer FP16 storage only when it passes parity, quality and the relevant
deployment profile and reduces storage. Otherwise consider qualifying
FP32. For deployment, seed 0 must also pass the absolute quality and
resource gates individually. Failure removes only that export from the
deployment shortlist. Do not substitute another seed.

**Product fallback.** If no v3 candidate meets every product requirement
(quality, export parity and confirmed deployment qualification), v1 stays
the product. Report the highest-ranked complete, protocol-valid v3 result
as an experiment with a table of missed gates and gaps. Apply the accuracy
ordering above without the gate filter only for this descriptive ranking.
If no run is complete and valid, report the failures without naming a best
experiment. No experimental result qualifies for final evaluation merely
by topping that ranking. A qualified accuracy winner can still be evaluated
when there is no deployment winner. No automatic product switch.

## Joint freeze and one final pass per winner

At C5, before opening either test partition, commit a single freeze record
in `docs/selection_v3.md` for both roles. List the accuracy winner (native
seed 0) and deployment winner (selected seed-0 export), or explicitly
record an unfilled role. The accuracy representative must also satisfy
the absolute quality gates individually. If it fails, pause for review
without seed substitution. A proxy-only deployment winner must be marked
provisional and cannot be advertised as Azure-qualified. Resolve the
role assignments before C6. No adding a winner after looking at results.

For each role freeze the decision evidence, model and bank hashes,
preprocessing, precision, runtime, scoring, product thresholds, split
identifiers and evaluation code revision. Verify both entries together.
If neither role qualifies, skip C6. Never rescore the existing v1 fallback.

Only after separate written **go** for C6, score each distinct frozen
winner exactly once on the same 1,082 holdout images. Label each role's
holdout numbers **second look** in every table and report. If the two
roles use the identical artifact, runtime and decision pipeline, run once
and reuse that result for both. Distinct native and exported pipelines
each get one pass even if their backbone is shared. Seal both prediction
sets before inspecting aggregate results. No reranking, threshold changes,
replacement, repeated evaluation or model selection from these scores.

Also report the official VisA 1cls test partition for each frozen winner,
labelled **comparison only** in every table. Reuse identical frozen
per-image outputs for the overlapping holdout and validation images,
checking image identifiers, coverage and hashes. Score only missing
non-holdout images. Stop on any mismatch. The official test is not an
independent confirmation.

## License boundary

[AnomalyDINO](https://github.com/dammsi/AnomalyDINO),
[Dinomaly](https://github.com/guojiajeremy/Dinomaly) and the two linked
DINOv2 checkpoints declare Apache-2.0. Preserve attribution, verify the
exact revisions and audit transitive method code before use. A repository
license does not automatically cover every bundled dependency.

[ProCon](https://github.com/jw-chae/Procon) is excluded. No explicit
permissive code license was established. Reconsider only after verifying
one and obtaining a prospective amendment. All [DINOv3 variants](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)
are excluded unless the owner explicitly approves the custom license and
a new amendment. Neither may enter the current runs. The 99.01% and
99.15% results in [Appendix B](https://arxiv.org/pdf/2603.02974) are
pixel AUROCs and are excluded from image target setting.
