# RT-DETR-L exclusion decision

**Decision date:** 2026-11-22  
**Decision:** RT-DETR-L is excluded from the default pipeline by the project
owner. Its registry entry, detector implementation, weight loader, and direct
tests remain available. No threshold was changed to rescue or retune it.

The two enabled YOLO sizes expose sensitivity to model capacity; they do not
provide architectural independence. **Excluded by owner decision; the pilot data
does not show a significant difference** that can be generalized beyond these
small samples. The evaluation RT-DETR-L estimate is higher, but is based on only
two images from one scene; development intervals overlap the YOLO intervals.

## Provenance

- Frozen settings SHA-256:
  `0c73720e5ee97e9a83ef6a654440226f367f3ebcc47e17bcce12ce4a37ea670e`
- `configs/pipeline_models.json` SHA-256:
  `1c33448132e2840160c7a32e7728e4ebb0376ba90bbaaa8d9ee6a26a42696d9d`
- Enabled default models: YOLOv8n and YOLOv8s.
- Excluded model: RT-DETR-L.
- Evaluation source: verified first-pass covered totals and matching frozen-settings
  cache entries only. Error is prediction minus covered total; intervals are
  deterministic 95% scene-level bootstrap intervals with 2,000 resamples.
- The evaluation subset and development subset are reported separately. Development
  settings were tuned on that subset, so its results are descriptive and optimistic.

## Audited-set error evidence

### Evaluation subset

| Model | n images | n scenes | Mean absolute error (95% scene interval) | Mean signed error (95% scene interval) |
|---|---:|---:|---:|---:|
| YOLOv8n | 13 | 7 | 4.00 (2.70 to 5.31) | -3.6923 (-5.31 to -1.70) |
| YOLOv8s | 13 | 7 | 3.00 (1.40 to 4.50) | -2.5385 (-4.31 to -0.50) |
| RT-DETR-L | 2 | 1 | 9.50 (9.50 to 9.50) | 2.50 (2.50 to 2.50) |

The RT-DETR-L point estimate is higher on this small evaluation sample. Its
interval is based on one scene and two images, so the degenerate interval should
not be read as precise evidence of population performance. The individual
evaluation intervals are separated, but they are not a paired test of model
differences; the development intervals overlap. No formal significance claim is
made from these sparse pilot samples.

### Development subset

| Model | n images | n scenes | Mean absolute error (95% scene interval) | Mean signed error (95% scene interval) |
|---|---:|---:|---:|---:|
| YOLOv8n | 10 | 8 | 5.20 (1.50 to 9.64) | -5.00 (-9.50 to -1.00) |
| YOLOv8s | 10 | 8 | 3.50 (1.38 to 5.82) | -2.70 (-5.42 to 0.13) |
| RT-DETR-L | 4 | 3 | 4.00 (1.00 to 9.00) | 3.00 (1.00 to 9.00) |

The development intervals overlap. Because settings were tuned on development
images, these values are not an independent comparison.

## Frozen-confidence cache workload

Mean raw boxes per image counts all cached detector boxes at or above the
model's frozen confidence. Mean inference time is the per-image timing recorded
in the existing cache. Each split is restricted to audited first-pass images
with matching cache entries; no inference was run for this record.

| Model | Evaluation n | Mean raw boxes | Mean inference (ms) | Development n | Mean raw boxes | Mean inference (ms) |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 13 | 7.923 | 327.625 | 10 | 7.800 | 220.424 |
| YOLOv8s | 13 | 9.462 | 1194.629 | 10 | 10.200 | 716.813 |
| RT-DETR-L | 2 | 28.500 | 3575.219 | 4 | 23.250 | 2017.140 |

These are cached pilot measurements, not controlled throughput benchmarks.
The evaluation table and summary were regenerated from the existing frozen
cache under the two-model configuration; no model inference or setting changes
were performed.

## What changed when the third model was removed

To keep the comparison paired, the figures below use only items with audited
labels and cached standard results for all three models. “Mean count range” is
the average per-item max-minus-min count range. Agreement is mean class-aware
box agreement. Removing the cross-family model mechanically changes both
signals; the changes are not evidence of improved accuracy or reliability.

| Split | Common items / scenes | Three-model mean range | Two-model mean range | Three-model mean pair agreement | YOLOv8n/YOLOv8s agreement |
|---|---:|---:|---:|---:|---:|
| Evaluation | 2 / 1 | 10.000 | 0.500 | 0.5729 | 0.8333 |
| Development | 4 / 3 | 5.750 | 1.250 | 0.4938 | 0.6062 |

The regenerated pilot output is [`../results/week3_summary.md`](../results/week3_summary.md);
the evaluator output is `../results/summary.json` and
`../results/evaluation_table.csv`. The prior three-model result files were copied
before regeneration to [`../results/archive_three_model/`](../results/archive_three_model/).
The archive note records the source settings hash and verifies the copied files.
Raw detections and RT-DETR-L cache entries were not changed or removed. No
predictor report or predictor-predictions file existed to archive.

## Consequences

- Default app comparisons, benchmark/evaluation, reliability features, history
  comparisons, and video model selection use the enabled list in
  `configs/pipeline_models.json`.
- RT-DETR-L is not shown in the Image, Reliability, Evaluation, or Video
  interface and is not included in default analysis or exports.
- The cross-family agreement fields are undefined: the interface displays
  “not available (single family)” and JSON stores `null`, never zero.
- H2 is “not testable with the current models.” The needs-review rule remains,
  but its available inputs are limited to within-family agreement and
  image/detection features.
- The RT-DETR-L code, weights loader, registry entry, tests, and cached
  detections are retained for auditability. The archived reports are historical
  three-model results, not current default-pipeline outputs.

## Verification limits

Verified: current evaluation rows, enabled model names, pipeline/settings hashes,
pilot aggregate tables, aggregate cache workload, and the archive hashes.
Not verified: model behavior on new or real-world clips, performance beyond the
small audited pilot, and a statistically reliable generalization of the
RT-DETR-L versus YOLO difference. `scripts/warm_cache.py` is not present in the
repository. The current H3 box-confusion output was not regenerated: its runner
performs fresh inference rather than reading the existing cache, so running it
would violate the no-new-inference constraint. No cache-warming or inference
command was run.
