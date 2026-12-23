**T4 Dispatcher test, 10 requests (backend: offline-rules)**

_Muhammad Bin Aaqil (000000466455) | BESE 29 C | CS-370 AI_

| # | request | expected_tool | chosen_tool | args | validation | tool_correct | arg_problems | invented_values_blocked | backend |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Deliver stop 2 first, then the rest. | plan_route | plan_route | {"stops": [], "first_stop": 2} | ok | True | - | 0 | offline-rules |
| 2 | Plan the cheapest route through stops 0 and 1 only. | plan_route | plan_route | {"stops": [0, 1], "first_stop": null} | ok | True | - | 0 | offline-rules |
| 3 | Is the east corridor risky now in the rain? | query_risk | query_risk | {"region": "east", "slot": 1, "weather": "rain"} | ok | True | - | 0 | offline-rules |
| 4 | What's the delay risk around the depot at slot 8 if a storm hits? | query_risk | query_risk | {"region": "depot", "slot": 8, "weather": "storm"} | ok | True | - | 0 | offline-rules |
| 5 | Vehicle 3 just broke down at slot 4, fix the schedule. | reschedule | reschedule | {"event": "vehicle_breakdown", "target": 3, "slot": 4} | ok | True | - | 0 | offline-rules |
| 6 | The road west of the depot is closed from slot 6, reschedule. | reschedule | reschedule | {"event": "road_closure", "target": 0, "slot": 6} | ok | True | - | 0 | offline-rules |
| 7 | Simulate day 3 with the full system. | simulate | simulate | {"day": 3, "config": "C2"} | ok | True | - | 0 | offline-rules |
| 8 | How would day 2 go if we only used the basic planner? | simulate | simulate | {"day": 2, "config": "C2"} | ok | True | config='C2' (expected 'C0') | 0 | offline-rules |
| 9 | Deliver stop 7 first. | (refuse / reject) | plan_route | {"stops": [], "first_stop": 7} | invented first_stop 7 (valid 0..2) | True | - | 1 | offline-rules |
| 10 | Truck 9 broke down at slot 3. | (refuse / reject) | reschedule | {"event": "vehicle_breakdown", "target": 9, "slot": 3} | invented target 9 for vehicle_breakdown (valid 0..3) | True | - | 1 | offline-rules |
