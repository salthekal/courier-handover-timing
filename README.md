# When should the courier be sent, so nobody waits?

Food delivery platforms decide, many times a minute, whether to send a courier to a restaurant now or wait. Too early, and the courier stands at the counter. Too late, and the food goes cold. This project measures the problem on real orders, then builds and tests a full decision system for it: a prediction model, cost-based rules, a reinforcement learning policy, a live service, monitoring, and a plan for a live experiment.

![Summary](results/summary.png)

## What I found
1. **Couriers in one city lost about 1,200 hours a day waiting for food** (1.1 minutes per order, 20% of all pickup time; 538,465 orders, 8 days). The data does not show when a courier arrived, so I recovered it: see *How the hidden waiting was found*.
2. **85% of the lost time came from the 31% of orders where the courier set off more than 8 minutes before the food was expected.**
3. **Slow restaurants stay slow.** The worst 20%, picked on days 1 to 4, caused 77% of the lost time on days 5 to 8, with 52% of the orders.
4. **Reinforcement learning pays off when couriers are short.** Against a tuned fixed timing rule it cut the modelled cost per order by 12.3% (95% range 5.3% to 18.5%), and by 5.1% (1.7% to 8.6%) against the strongest simple rule I could build. Three separate training runs gave 4.6% to 5.8%.
5. **With enough couriers it adds nothing.** At normal staffing it matched the strongest simple rule, and with plenty of couriers it was 1.2% worse. I would switch it on only when a zone is short.
6. **Better kitchen information is worth more than a smarter algorithm.** At normal staffing, halving the prediction error saves about 9% with a simple rule.
7. **The usual live test would hide the gain.** Switching policies every 30 minutes to 4 hours showed only 3% to 5% of the true 12% effect, because one policy's backlog spills into the other's time. Randomising whole zone-days fixes this: 24 zones for 14 days would detect it about 9 times in 10.

## How the hidden waiting was found
For every pickup we know when and where the courier finished the previous stop. When the food had been expected for over 12 minutes, the leg is only travel and handling. A quantile model learns that "no waiting" time from distance, hour and zone; extra time on the other legs is waiting. Check: the extra time falls steadily from 4.9 minutes for the earliest couriers to zero for food that was already ready.

## The system
| Part | What it does | File |
|---|---|---|
| Ready-time model | LightGBM on "was it ready when the courier could arrive?" (current status data), forced to rise with time. On 193,971 later orders: AUC 0.751 against 0.687 for the platform's own estimate, and calibrated within about 1 point | `src/ready_model.py` |
| Simulator | Replays real orders and courier shifts in C: routes, two orders per courier, declined offers, uncertain travel. With the platform's timing it gave 30 to 32 minutes from order to door, against 30.7 in the real data for the same zone and day | `src/sim.c`, `src/env.py` |
| Simple policies | Send now, fixed timing, prediction-based timing, and a cost rule that also refuses long detours. All tuned on the training days | `src/tune.py` |
| Reinforcement learning | Fitted Q iteration with double Q targets in PyTorch. State: 20 numbers known at that moment. Action: hold one minute or send. Reward: minus the real euro cost of the order, including delay caused to others | `src/train_rl.py` |
| Service | FastAPI, about 3 ms per decision, with a longest hold time, a fallback to the simple rule on unusual input, and a shadow mode | `service/` |
| Monitoring | Daily calibration and input drift. Quiet on the three later days; raises an alarm when kitchens are made 6 minutes slower | `src/monitor.py` |
| Live experiment | Tests designs where the true answer is known | `src/switchback.py`, `src/experiment_size.py` |

Models learned from 17 to 21 October 2022 and were tested on 22 to 24 October, including two zones the policies never trained or tuned on.

A first version of the test used far too few couriers (4% of orders were never delivered). I dropped it as unrealistic, changed the staffing, and tuned and trained everything again before the results above.

## Limits, in plain words
- **The policy results come from a replay, not from live orders.** The waiting in points 1 to 3 is measured on real orders; points 4 to 7 are modelled.
- The main setting is meant to be closer to European delivery: kitchens take twice as long as in the data and a courier carries at most two orders. These are my assumptions, not figures from any company. With the data's own kitchen times and up to five orders per courier, the gain when couriers are short was 9.9% against the fixed rule.
- When food was already waiting, the data cannot say since when. The simulator fills that in with a separate model.
- Costs are assumptions: courier €0.30 a minute, food ageing €0.10, lateness €0.50, customer time €0.05, and €15 for an order never delivered.
- The learned policy makes couriers wait slightly longer at the counter than the strongest simple rule (2.0 against 1.6 minutes when short) and saves more on driving and lateness.
- Eight days in one city. Holidays and bad weather are not covered.

## Run it
```
pip install -r requirements.txt
python src/prepare.py <all_waybill_info_meituan_0322.csv.zip>
python src/real_waiting.py && python src/ready_model.py && python src/tune.py slow
python src/train_rl.py slow 16 24 0      # repeat with 1 and 2
python src/evaluate.py slow 0,1,2
pytest                                   # needs no Meituan data
```
Put `ready_model.txt`, `policy.npy` and `rule.json` in `models/`, then `uvicorn service.app:app`.

## Data and credit
This research was supported by data provided by Meituan (INFORMS TSL Data-Driven Research Challenge). The data is licensed CC BY-NC 4.0 and is not included here, and neither are the trained models. This is an independent, non-commercial study, not connected to Meituan or any delivery company. Built with AI coding tools and checked by me.

Related work: Wu, Hou and Xie (2026), a deployed reinforcement learning system for dispatch at DoorDash, arXiv 2606.13604.
