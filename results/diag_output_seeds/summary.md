# Fold 04, network alone: output form x synthetic paths, 5 seeds

Pass = completed path 01 AND path 03 (no abort).

| Data | Output | Seeds passing both extra paths | Aborted runs (of 10) | Median max abs e_y on 01 / 03 (m) |
|---|---|---|---|---|
| real only | change | 3/5 | 3 | 2.830 / 2.757 |
| real only | command | 3/5 | 3 | 1.047 / 0.066 |
| synthetic | change | 5/5 | 0 | 0.082 / 0.024 |
| synthetic | command | 5/5 | 0 | 0.128 / 0.035 |

Test drive 04 completed: real only/change: 5/5, real only/command: 5/5, synthetic/change: 5/5, synthetic/command: 5/5

| Data | Output | Seed | Path | Completed | Aborted | Progress % | Max abs e_y (m) |
|---|---|---|---|---|---|---|---|
| real only | change | 0 | 01 | False | True | 3.2 | 3.014 |
| real only | change | 0 | 03 | False | True | 39.3 | 3.053 |
| real only | change | 0 | 04 | True | False | 100.0 | 0.011 |
| real only | change | 1 | 01 | True | False | 100.0 | 2.830 |
| real only | change | 1 | 03 | True | False | 100.0 | 2.757 |
| real only | change | 1 | 04 | True | False | 100.0 | 0.012 |
| real only | change | 2 | 01 | True | False | 100.0 | 2.537 |
| real only | change | 2 | 03 | True | False | 100.0 | 2.607 |
| real only | change | 2 | 04 | True | False | 100.0 | 0.011 |
| real only | change | 3 | 01 | True | False | 100.0 | 2.828 |
| real only | change | 3 | 03 | True | False | 100.0 | 2.797 |
| real only | change | 3 | 04 | True | False | 100.0 | 0.011 |
| real only | change | 4 | 01 | False | True | 47.2 | 3.020 |
| real only | change | 4 | 03 | True | False | 100.0 | 0.047 |
| real only | change | 4 | 04 | True | False | 100.0 | 0.011 |
| real only | command | 0 | 01 | True | False | 100.0 | 0.473 |
| real only | command | 0 | 03 | True | False | 100.0 | 0.070 |
| real only | command | 0 | 04 | True | False | 100.0 | 0.011 |
| real only | command | 1 | 01 | True | False | 100.0 | 0.938 |
| real only | command | 1 | 03 | True | False | 100.0 | 0.051 |
| real only | command | 1 | 04 | True | False | 100.0 | 0.013 |
| real only | command | 2 | 01 | False | True | 5.1 | 3.027 |
| real only | command | 2 | 03 | True | False | 100.0 | 0.051 |
| real only | command | 2 | 04 | True | False | 100.0 | 0.013 |
| real only | command | 3 | 01 | True | False | 100.0 | 1.047 |
| real only | command | 3 | 03 | True | False | 100.0 | 0.066 |
| real only | command | 3 | 04 | True | False | 100.0 | 0.011 |
| real only | command | 4 | 01 | False | True | 3.9 | 3.043 |
| real only | command | 4 | 03 | False | True | 40.2 | 3.070 |
| real only | command | 4 | 04 | True | False | 100.0 | 0.012 |
| synthetic | change | 0 | 01 | True | False | 100.0 | 0.033 |
| synthetic | change | 0 | 03 | True | False | 100.0 | 0.028 |
| synthetic | change | 0 | 04 | True | False | 100.0 | 0.011 |
| synthetic | change | 1 | 01 | True | False | 100.0 | 0.054 |
| synthetic | change | 1 | 03 | True | False | 100.0 | 0.024 |
| synthetic | change | 1 | 04 | True | False | 100.0 | 0.011 |
| synthetic | change | 2 | 01 | True | False | 100.0 | 0.760 |
| synthetic | change | 2 | 03 | True | False | 100.0 | 0.026 |
| synthetic | change | 2 | 04 | True | False | 100.0 | 0.011 |
| synthetic | change | 3 | 01 | True | False | 100.0 | 0.082 |
| synthetic | change | 3 | 03 | True | False | 100.0 | 0.021 |
| synthetic | change | 3 | 04 | True | False | 100.0 | 0.012 |
| synthetic | change | 4 | 01 | True | False | 100.0 | 2.843 |
| synthetic | change | 4 | 03 | True | False | 100.0 | 0.018 |
| synthetic | change | 4 | 04 | True | False | 100.0 | 0.011 |
| synthetic | command | 0 | 01 | True | False | 100.0 | 0.183 |
| synthetic | command | 0 | 03 | True | False | 100.0 | 0.039 |
| synthetic | command | 0 | 04 | True | False | 100.0 | 0.012 |
| synthetic | command | 1 | 01 | True | False | 100.0 | 0.105 |
| synthetic | command | 1 | 03 | True | False | 100.0 | 0.029 |
| synthetic | command | 1 | 04 | True | False | 100.0 | 0.011 |
| synthetic | command | 2 | 01 | True | False | 100.0 | 0.093 |
| synthetic | command | 2 | 03 | True | False | 100.0 | 0.034 |
| synthetic | command | 2 | 04 | True | False | 100.0 | 0.014 |
| synthetic | command | 3 | 01 | True | False | 100.0 | 0.128 |
| synthetic | command | 3 | 03 | True | False | 100.0 | 0.038 |
| synthetic | command | 3 | 04 | True | False | 100.0 | 0.013 |
| synthetic | command | 4 | 01 | True | False | 100.0 | 0.226 |
| synthetic | command | 4 | 03 | True | False | 100.0 | 0.035 |
| synthetic | command | 4 | 04 | True | False | 100.0 | 0.013 |
