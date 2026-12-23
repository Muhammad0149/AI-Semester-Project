**T3 Exact inference (pgmpy) vs own rejection sampling (mean ± 95% CI over 30 runs)**

_Muhammad Bin Aaqil (000000466455) | BESE 29 C | CS-370 AI_

| query | exact (VE) | RS n=1,000 | sd one run n=1,000 | |err| n=1,000 | accepted n=1,000 | RS n=100,000 | sd one run n=100,000 | |err| n=100,000 | accepted n=100,000 |
|---|---|---|---|---|---|---|---|---|---|
| Q1 P(Delay=yes | rain, rush hour) | 0.844 | 0.8446 ± 0.0104 | 0.0279 | 0.0195 | 115 | 0.8436 ± 0.0012 | 0.0033 | 0.0024 | 11500 |
| Q2 P(Delay=yes | public event) | 0.6266 | 0.6315 ± 0.0149 | 0.04 | 0.0299 | 159 | 0.6267 ± 0.0014 | 0.0038 | 0.0031 | 16058 |
| Q3a P(Vehicle=poor | Delay=yes) | 0.2981 | 0.3000 ± 0.0080 | 0.0214 | 0.0179 | 395 | 0.2983 ± 0.0008 | 0.0022 | 0.0018 | 39491 |
| Q3b P(Vehicle=poor | Delay=yes, Congestion=high) | 0.2172 | 0.2218 ± 0.0082 | 0.022 | 0.018 | 348 | 0.2174 ± 0.0008 | 0.0021 | 0.0017 | 34698 |
| Q4a P(Event=yes | Congestion=high) | 0.29 | 0.2873 ± 0.0083 | 0.0221 | 0.0185 | 405 | 0.2901 ± 0.0008 | 0.0021 | 0.0018 | 40587 |
| Q4b P(Event=yes | Congestion=high, rush hour) | 0.2145 | 0.2082 ± 0.0093 | 0.0249 | 0.0197 | 282 | 0.2147 ± 0.0008 | 0.0021 | 0.0017 | 28215 |
| Q5 P(Congestion=high | Delay=yes, clear) | 0.8097 | 0.8143 ± 0.0119 | 0.0318 | 0.0271 | 145 | 0.8104 ± 0.0011 | 0.0029 | 0.0024 | 14406 |
