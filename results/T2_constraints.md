**T2 CSP constraints**

_Muhammad Bin Aaqil (000000466455) | BESE 29 C | CS-370 AI_

| id | rule | scope | check | type |
|---|---|---|---|---|
| a | time window | X_p | t_p in [e_p, l_p] | unary |
| b | special class | X_p | class_p in caps(v_p) | unary |
| c | capacity | all p with X_p=(v,t) | count <= 7 | n-ary |
| d | travel time | all p with X_p=(v,t) | NN-tour cost(OEL cost(a,b)) + 4/stop <= 450 | n-ary |
| e | depot dock | all p with t_p=t | #vehicles active in t <= 3 | n-ary |
| f | toll budget (twist) | all p with v_p=v | sum toll_p <= 56 | n-ary |
