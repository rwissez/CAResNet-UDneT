# Experiment 003 final comparison

All values below come from the independent test and OOD splits; no calibration-split score is substituted.

| model | split | accuracy | macro-F1 | ECE | AURC |
|---|---|---:|---:|---:|---:|
| Stage A CAResNet | test | 0.7687 | 0.7201 | 0.1556 | 0.0816 |
| Stage A CAResNet | ood | 0.4407 | 0.3724 | 0.4269 | 0.5061 |
| Stage D staged UDNet | test | 0.6167 | 0.5732 | 0.2515 | 0.1539 |
| Stage D staged UDNet | ood | 0.5900 | 0.5036 | 0.2725 | 0.1991 |

- Stage D minus Stage A test macro-F1: -0.1469
- Stage D minus Stage A OOD macro-F1: +0.1312
- Acceptance rule (both deltas > 0): FAIL
