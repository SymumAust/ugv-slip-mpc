# Fold 04 diagnostic: synthetic paths vs output type vs filter

| Model | Filter | Path | Completed | Aborted | Progress % | Max abs e_y (m) | at s (m) | Max excess (m) | Filter changed % |
|---|---|---|---|---|---|---|---|---|---|
| A DAgger, no synthetic | no | 01 | True | False | 100.0 | 0.473 | 46.5 | 0.000 |  |
| A DAgger, no synthetic | no | 03 | True | False | 100.0 | 0.070 | 763.0 | 0.000 |  |
| A DAgger, no synthetic | no | 04 | True | False | 100.0 | 0.011 | 310.1 | 0.000 |  |
| A DAgger, no synthetic | yes | 01 | True | False | 100.0 | 1.016 | 44.0 | 0.017 | 1.23 |
| A DAgger, no synthetic | yes | 03 | True | False | 100.0 | 0.207 | 765.9 | 0.000 | 0.21 |
| A DAgger, no synthetic | yes | 04 | True | False | 100.0 | 0.011 | 310.2 | 0.000 | 0.28 |
| B DAgger, synthetic (Table 1 'DAgger') | no | 01 | True | False | 100.0 | 0.183 | 45.0 | 0.000 |  |
| B DAgger, synthetic (Table 1 'DAgger') | no | 03 | True | False | 100.0 | 0.039 | 762.9 | 0.000 |  |
| B DAgger, synthetic (Table 1 'DAgger') | no | 04 | True | False | 100.0 | 0.012 | 329.6 | 0.000 |  |
| B DAgger, synthetic (Table 1 'DAgger') | yes | 01 | True | False | 100.0 | 0.189 | 44.9 | 0.000 | 0.7 |
| B DAgger, synthetic (Table 1 'DAgger') | yes | 03 | True | False | 100.0 | 0.096 | 764.7 | 0.000 | 0.3 |
| B DAgger, synthetic (Table 1 'DAgger') | yes | 04 | True | False | 100.0 | 0.043 | 331.1 | 0.000 | 0.31 |
| C Filter-DAgger, no synthetic (Table 1 'real paths') | no | 01 | False | True | 3.1 | 3.020 | 47.6 | 2.020 |  |
| C Filter-DAgger, no synthetic (Table 1 'real paths') | no | 03 | False | True | 38.5 | 3.026 | 768.8 | 2.026 |  |
| C Filter-DAgger, no synthetic (Table 1 'real paths') | no | 04 | True | False | 100.0 | 0.011 | 310.2 | 0.000 |  |
| C Filter-DAgger, no synthetic (Table 1 'real paths') | yes | 01 | False | False | 21.3 | 2.001 | 320.6 | 0.841 | 97.59 |
| C Filter-DAgger, no synthetic (Table 1 'real paths') | yes | 03 | False | False | 48.8 | 2.004 | 972.0 | 0.414 | 94.38 |
| C Filter-DAgger, no synthetic (Table 1 'real paths') | yes | 04 | True | False | 100.0 | 0.011 | 310.2 | 0.000 | 0.0 |
| D Filter-DAgger, synthetic (Table 1 '+ synthetic') | no | 01 | True | False | 100.0 | 0.037 | 44.3 | 0.000 |  |
| D Filter-DAgger, synthetic (Table 1 '+ synthetic') | no | 03 | True | False | 100.0 | 0.022 | 762.8 | 0.000 |  |
| D Filter-DAgger, synthetic (Table 1 '+ synthetic') | no | 04 | True | False | 100.0 | 0.011 | 310.1 | 0.000 |  |
| D Filter-DAgger, synthetic (Table 1 '+ synthetic') | yes | 01 | True | False | 100.0 | 0.037 | 44.3 | 0.000 | 0.0 |
| D Filter-DAgger, synthetic (Table 1 '+ synthetic') | yes | 03 | True | False | 100.0 | 0.022 | 762.8 | 0.000 | 0.0 |
| D Filter-DAgger, synthetic (Table 1 '+ synthetic') | yes | 04 | True | False | 100.0 | 0.011 | 310.1 | 0.000 | 0.0 |
