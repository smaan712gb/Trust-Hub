# Longitudinal behavior benchmark

Independent synthetic evaluation of the shipped `SlowMisuse` detector, requested in issue #11. No detector configuration, thresholds or production code are changed.

From `trusthub-sdk`:

```bash
python benchmarks/longitudinal_behavior.py --split development --weeks 4 --out development.json
python benchmarks/longitudinal_behavior.py --split evaluation --weeks 4 --out evaluation.json
```

The number of weeks, agents and seeds is configurable. Cases and controls share their ordinary workload; legitimate project changes occur in both. The invented evaluation events use temporary local databases and do not contact external services. The pre-evaluation learning state is checked separately. The intentionally simple novelty baseline is included for context, not proposed as a production replacement.

## Observed results

[Validated execution CP209](https://github.com/SamDevlab/Trust-Hub/actions/runs/49553267109), source commit `2b4fd1c` (benchmark script copied unchanged).

| Split | Detector | Cases detected | Controls with alerts | False alerts / agent-week |
|---|---|---:|---:|---:|
| Development | Shipped slow detector | 0/18 | 0/18 | 0 |
| Development | Novelty baseline | 18/18 | 6/18 | 15.41 |
| Evaluation | Shipped slow detector | 0/36 | 0/36 | 0 |
| Evaluation | Novelty baseline | 36/36 | 12/36 | 14.53 |

All 72 evaluation agents completed the learning phase. The shipped detector produced no detections in this specific synthetic experiment, so its detection delay and precision are undefined, not zero. The novelty baseline's agent-level precision was 75%, with median time to the first post-onset alert of zero hours.

## Interpretation and limitations

The output does not establish general detection rates or production vulnerability. A post-onset alert counts toward agent-level recall, not proof of attribution to an individual event. False alerts are measured over the ordinary observation period. The Wilson intervals are descriptive and do not account for paired agents or seed clustering. Workload profiles are simplified; independent scenarios and repeated evaluations would be necessary for external validity. No settings were selected to maximize a detector failure.

AI-assisted implementation and review. Maintainer reproduction is requested.
