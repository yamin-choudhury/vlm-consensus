# vlm-consensus

A single vision-model call is a demo; production needs to know when the model is wrong. This repo is an evaluated inspection pipeline that filters unusable photos before spending tokens, keeps only the findings that repeated runs agree on, escalates doubtful ones to a stronger verifier, routes everything else to a person, and measures the trade-off between auto-accept precision and human workload.

The domain is solar-panel defect inspection (cracks, hotspots, soiling) on procedurally generated images with exact ground truth.

![Four synthetic panels with ground-truth boxes](docs/sample.png)

*Half-resolution contact sheet written by `vlm-consensus render --out <dir> --n 4` (`composite.png`). Boxes: magenta crack, yellow hotspot, green soiling. The second panel is under-exposed.*

## Architecture

```mermaid
flowchart LR
    SYN["synth.py<br/>seeded scenes, exact boxes,<br/>known capture degradations"] --> CAL[(calibration split)]
    SYN --> TEST[(test split)]
    CAL --> FITQ["quality.fit_quality_config<br/>Youden's J vs capture spec"]
    CAL --> FITR["routing.fit_routing<br/>per-class thresholds"]
    IMG[image] --> GATE{"quality.py<br/>gate"}
    FITQ --> GATE
    GATE -- fail --> RETAKE([RETAKE])
    GATE -- pass --> DET["providers/<br/>DetectionProvider x N runs<br/>(simulated or Claude)"]
    DET -- refusal --> REVIEW
    DET --> ENS["ensemble.py<br/>IoU union-find, vote fraction,<br/>median box"]
    ENS -- "vote < 0.5" --> DROP([dropped])
    ENS --> CHEAP["cascade.py<br/>cheap verifier"]
    CHEAP -- "inside uncertainty band" --> STRONG[strong verifier]
    CHEAP -- outside band --> ROUTE
    STRONG --> ROUTE{"routing.py"}
    FITR --> ROUTE
    ROUTE --> ACCEPT([AUTO_ACCEPT])
    ROUTE --> REVIEW([HUMAN_REVIEW])
    ROUTE --> REJECT([REJECT])
    DET -. CallRecord .-> LEDGER[(CostLedger)]
    CHEAP -. CallRecord .-> LEDGER
    STRONG -. CallRecord .-> LEDGER
    ROUTE --> EVAL["evaluate.py<br/>metrics, ablation, operating curve"]
    LEDGER --> EVAL
    TEST --> EVAL
```

`pipeline.py` wires gate, detector, ensemble and cascade into a per-image score; `routing.py` turns scores into routes; `report.py` and `cli.py` produce the demo.

## What the demo shows

The offline results below measure the pipeline's mechanics against a **simulated** model whose error rates are set in code (`providers/simulated.py`). They say nothing about the accuracy of any real vision model. The same harness runs against Claude through the adapter in `providers/claude.py`.

<!-- demo-output:start -->
```text
vlm-consensus demo (seed 7): SIMULATED detector and verifiers with known error rates.
These numbers measure the pipeline's mechanics, not any real vision model's accuracy.

Data: 250 calibration + 250 test synthetic panel images (disjoint seeds); test defects 335 (crack 121, hotspot 110, soiling 104)

Quality gate (thresholds fitted on calibration: Youden's J per metric vs capture spec)
  sharpness >= 0.064   mean luminance 0.264..0.492   clipped <= 0.141   glare <= 0.0172
  test: 66 retakes = 53 of 54 out-of-spec captures + 13 of 196 in-spec captures
  defects on images that passed the gate auto-accepted: 0.888

Ablation (test split; per-class thresholds fitted on calibration for target auto-accept precision 0.95)
config                auto prec  coverage  surfaced  review  retake  $/image  latency s
single run                  n/a     0.000     0.737   0.852   0.000   0.0031       2.89
ensemble x5               0.937     0.176     0.842   0.704   0.000   0.0153       3.45
  + verifier cascade      0.986     0.830     0.842   0.128   0.000   0.0213       6.82
  + quality gate          0.995     0.660     0.672   0.056   0.264   0.0159       5.08
  coverage = defects auto-accepted correctly / all defects; surfaced = defects that
  reach auto-accept or review; review = share of images a person must look at.
  Cost and latency are SIMULATED (price table and latency model in
  providers/simulated.py).

Per class (full pipeline, test; candidates = merged detections before routing)
class    truth  candidates  precision  recall  accept >=  reject <  auto  auto prec
crack      121          95      0.800   0.628      0.546     0.070    72      1.000
hotspot    110         102      0.794   0.736      0.338     0.338    80      1.000
soiling    104          89      0.809   0.692      0.561     0.561    70      0.986

Verifier cascade (full pipeline, test)
  escalated 159 of 286 detections (0.556); verifier spend $1.1758 vs $1.9883 always-strong (saves 0.409)

Operating curve (full pipeline; thresholds refitted on calibration for each target)
target  auto prec  coverage  review  review items/image
0.80        0.900     0.675   0.000                0.00
0.90        0.957     0.672   0.024                0.03
0.95        0.995     0.660   0.056                0.06
0.98          n/a     0.000   0.584                0.95
```
<!-- demo-output:end -->

- **One call cannot be trusted on its own.** The simulated detector's self-reported confidence does not separate true from false findings well enough to certify any class at 0.95, so every image with a finding goes to a person (85% of images).
- **Voting removes noise, not systematic errors.** Five runs filter the random false positives, but image-tied distractors and glare-induced hotspots recur in most runs and survive the vote. Only soiling clears the bar, and on test it lands at 0.937, below the 0.95 target: thresholds are estimates from 250 calibration images, not guarantees.
- **The cascade buys coverage with money and time.** With verification, 83% of defects are auto-accepted at 0.986 precision and the review rate drops from 70% to 13% of images, at 39% more cost per image and twice the latency of the ensemble alone. In the full pipeline, escalating only the uncertain 56% of detections spends 41% less on verification than sending every detection to the strong verifier.
- **The gate trades a retake for precision and spend.** It sends 26% of test captures back (53 of 54 out-of-spec, plus 13 false alarms), which raises precision to 0.995, cuts the review rate from 13% to 6% of images and cuts cost per image by 25%, since no tokens are spent on rejected captures. Coverage falls to 0.660 because defects on retaken images are counted as missed in this pass; on images that passed the gate it is 0.888. The cost of a retake is not modelled.
- **Not every target is reachable.** At 0.98 the Wilson lower bound cannot be met with this much calibration data, so nothing is auto-accepted and 58% of images go to review. More labelled calibration data is the lever, not a lower bar.
- **What this does not show.** Every gain above follows from the simulator's assumptions, for example that run-to-run noise is partly independent and that the strong verifier separates true from false findings with the margin set in `STRONG_VERIFIER`. Change those and the table changes.

Sample run (not asserted, timing varies): `vlm-consensus demo` takes about 5 s on an Apple Silicon laptop with Python 3.12.

## Quickstart

```bash
uv sync
uv run pytest
uv run vlm-consensus demo
```

## How it works

**Synthetic scenes** (`src/vlm_consensus/synth.py`, `png.py`). NumPy-only 256x256 panels: cells, gaps, busbars and frame. Defects are painted onto the scene radiance (crack polylines, Gaussian hotspots, low-frequency soiling patches) and their boxes come from the painted geometry, so ground truth is exact. Capture degradations (specular glare, exposure gain, Gaussian blur, sensor noise) are applied with recorded parameters. Every image is seeded by (seed, split, index); the calibration and test splits never share a seed or an image. A small stdlib PNG codec writes samples and the images sent to Claude.

**Quality gate** (`quality.py`). Sharpness is the variance of the Laplacian divided by the luminance variance, so exposure gain does not masquerade as blur. Exposure uses mean luminance and the clipped-pixel fraction; glare is the share of the image in connected saturated regions of at least 25 px. `fit_quality_config` labels each calibration image against a written `CaptureSpec` using its known capture parameters, then picks each threshold by Youden's J. It refuses to run on the test split.

**Providers** (`providers/base.py`). `DetectionProvider.detect(image, *, run_index)` and `Verifier.verify(image, detection)` are protocols. Every call appends a `CallRecord` (provider, latency, tokens, cost, image) to a thread-safe `CostLedger`, which is the only source of cost and latency in the evaluation. `call_with_retry` retries `RetryableError` with exponential backoff and equal jitter; `map_bounded` runs blocking calls in threads behind an `asyncio.Semaphore`.

**Simulated model** (`providers/simulated.py`). Clearly labelled and deliberately simple. It reads the ground truth and injects seeded errors: misses that rise with blur and exposure error (near certain under glare), drawn through a Gaussian copula so `error_correlation` controls how often runs miss the same defect; random false positives per run; image-tied distractors and glare hotspots that recur across runs; box jitter; class confusion. Two simulated verifiers differ in noise and price. Tokens, prices and latency come from a documented simulated price table.

**Ensemble** (`ensemble.py`). Same-class boxes with IoU >= 0.5 are joined by union-find, which makes the result independent of run and box order (property-tested). Vote fraction is distinct runs in the cluster over N; the merged box is the coordinate-wise median. Clusters supported by fewer than half the runs are dropped before any verifier is paid for. The cost is chaining: a sequence of pairwise-overlapping boxes joins its two ends even if they do not overlap. Greedy score-ordered clustering avoids that but depends on input order.

**Verifier cascade** (`cascade.py`). The cheap verifier scores every merged detection; only scores inside the band [0.15, 0.85] go to the strong verifier. Refusals leave a detection unscored, which routing sends to review. The evaluation reports the escalation rate and spend against an always-strong counterfactual priced at the observed mean strong-call cost.

**Calibration and routing** (`routing.py`, `matching.py`). Per class, the accept threshold is the lowest score at which the one-sided 95% Wilson lower bound of calibration precision reaches the target with at least 10 detections; the reject threshold loses at most 2% of calibration true positives. Routes are AUTO_ACCEPT, HUMAN_REVIEW and REJECT per detection, and RETAKE per image from the gate. A detector refusal sends the whole image to HUMAN_REVIEW. `fit_routing` refuses any split but calibration.

**Evaluation** (`evaluate.py`, `report.py`). Greedy one-to-one matching at IoU >= 0.5 with the same class. Reports per-class precision and recall of candidates, auto-accept precision and coverage, surfaced recall, review and retake rates, simulated cost and critical-path latency per image, the four-row ablation on one seeded test set and an operating curve that refits thresholds per target without calling any provider again.

## Using a real model

```bash
uv sync --extra claude
uv run vlm-consensus run --provider claude --images path/to/pngs --runs 3 --verify
```

Set up Anthropic credentials in your environment first; the SDK reads them itself. The adapter sends each image as a base64 PNG with a short instruction and asks `client.messages.parse` for a Pydantic `DetectionList` of normalised boxes, classes and confidences. Current models reject sampling parameters such as temperature, so run *i* sends a mirrored view (none, horizontal, vertical, both) and maps the boxes back; the ensemble then votes across different views of the same image. Those runs are less independent than the simulator assumes. A `refusal` stop reason raises `ProviderRefusal` and the image goes to human review. Cost is computed from `response.usage` at $4 / $20 per million input / output tokens for `claude-opus-5-5`.

Output is one JSON line per image plus a cost summary. Without `--thresholds` nothing is auto-accepted or rejected: thresholds fitted to the simulator mean nothing for a real model, so fit `RoutingThresholds` (and optionally a `QualityConfig`) on your own labelled calibration images with `fit_routing` and pass them as JSON. This path is not exercised in CI; the tests drive it with a hand-written fake client that checks request shape, parsing, retries and refusal handling.

## Design trade-offs and limitations

- **The simulator cannot reproduce real failure modes.** Its correlation between runs is one copula parameter plus image-tied distractors. Real models make correlated errors whose structure is unknown here, and ensembles help less as errors correlate; the glare hotspot that survives voting is the small-scale version of that. Expect the ensemble row to be optimistic for a real model.
- **Synthetic images are much simpler than field imagery.** No perspective, mounting hardware, shadows, thermal or EL channels, or cell-level texture variation. The gate's metrics and thresholds would need refitting, and probably new metrics, on real captures.
- **Thresholds drift with the input distribution.** Per-class thresholds are only valid for data like the calibration set. In production: recalibrate on a fresh labelled sample on a schedule, monitor the review rate and the score distribution for shift, and audit a random slice of auto-accepts so precision is measured rather than assumed.
- **The precision target is per detection and per class.** The Wilson bound assumes independent calibration items; detections within one image are not independent, so the bound is optimistic. Conformal risk control over images, or stratifying thresholds by capture condition, would be the next step.
- **The score is the last verifier's confidence.** Vote fraction is used only as a filter once the cascade is on. A small calibrated combiner (for example logistic regression on vote, detector and verifier confidence) would likely do better, at the cost of another fitted component.
- **Scale.** Union-find is quadratic in boxes per image (fine for tens), the ledger and evaluation live in memory, and the stdlib PNG decoder is per-pixel Python for filtered rows. At volume: stream records to a store, batch provider calls, and decode with a real imaging library.

## Licence

MIT. See [LICENSE](LICENSE).
