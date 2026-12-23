**T2 Solvers on the daily and stress-test instances**

_Muhammad Bin Aaqil (000000466455) | BESE 29 C | CS-370 AI_

| instance | parcels | toll_budget/vehicle | method | assignments_tried | backtracks/steps | time_s | solved | violated_constraints |
|---|---|---|---|---|---|---|---|---|
| daily | 46 | 56 | backtracking + MRV + FC | 46 | 0 | 0.003 | True | 0 |
| daily | 46 | 56 | plain backtracking (no MRV, no FC) | 5732 | 5686 | 0.032 | True | 0 |
| daily | 46 | 56 | min-conflicts | 58 | 12 | 0.002 | True | 0 |
| stress | 122 | 135 | backtracking + MRV + FC | 122 | 0 | 0.021 | True | 0 |
| stress | 122 | 135 | min-conflicts | 917 | 795 | 0.154 | True | 0 |
| daily (tight toll budget) | 46 | 47 | backtracking + MRV + FC | 200001 | 200001 | 3.89 | False | - |
| daily (tight toll budget) | 46 | 47 | min-conflicts | 50046 | 50000 | 3.857 | False | 3 |
| stress (tight toll budget) | 122 | 113 | backtracking + MRV + FC | 200000 | 200000 | 5.57 | False | - |
| stress (tight toll budget) | 122 | 113 | min-conflicts | 50122 | 50000 | 10.727 | False | 19 |
