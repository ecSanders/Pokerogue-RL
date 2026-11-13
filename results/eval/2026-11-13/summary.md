# Evaluation 2026-11-13

200 episodes per agent on seeds eval-0..eval-199, wave 1 starts, max wave 1001, sampled (seeded per episode) actions. CIs are 95% (bootstrap for waves, Wilson for clear rates).

| Agent | Steps | Mean wave [95% CI] | Median | p90 | Max | Ball throws | Wave 50 clear (reached) | Wave 100 clear (reached) | Wave 150 clear (reached) | Wave 200 clear (reached) | Wave 250 clear (reached) | Wave 300 clear (reached) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave-base-v1 | 454M | 59.4 [55.5, 63.5] | 50 | 100 | 230 | 44% | 55% (140) | 57% (23) | 50% (4) | 100% (1) | — | — |
| wave-deaths-curr | 150M | 59.0 [54.8, 63.5] | 50 | 100 | 200 | 46% | 49% (134) | 65% (23) | 43% (7) | 0% (2) | — | — |
| wave-deaths-ctrl | 50M | 55.0 [51.7, 58.6] | 50 | 89 | 150 | 44% | 47% (136) | 62% (16) | 0% (1) | — | — | — |
| wave-base-ctrl | 141M | 51.9 [49.1, 54.9] | 50 | 80 | 120 | 50% | 40% (129) | 27% (15) | — | — | — | — |
| wave-v1-curr | 30M | 42.2 [40.4, 44.2] | 40 | 53 | 100 | 40% | 32% (71) | 0% (2) | — | — | — | — |
| wave-v1-ctrl | 30M | 41.2 [39.1, 43.5] | 43 | 50 | 100 | 37% | 20% (83) | 0% (2) | — | — | — | — |
| exp-raw-norm-v1 | 10M | 40.8 [38.3, 43.2] | 40 | 55 | 100 | 52% | 34% (77) | 0% (3) | — | — | — | — |
| exp-all-v1 | 10M | 30.1 [28.7, 31.6] | 30 | 44 | 50 | 39% | 0% (7) | — | — | — | — | — |
| exp-v1 | 10M | 22.5 [21.2, 23.7] | 20 | 36 | 49 | 0% | — | — | — | — | — | — |
| heuristic | — | 20.1 [18.8, 21.5] | 18 | 35 | 60 | 13% | 25% (4) | — | — | — | — | — |
| random | — | 5.6 [5.2, 5.9] | 5 | 8 | 17 | 11% | — | — | — | — | — | — |

Paired comparisons (same seeds): mean wave difference A - B [95% CI], seeds where each is ahead.

| A vs B | Mean difference [95% CI] | A ahead | B ahead |
|---|---|---|---|
| wave-deaths-curr vs wave-deaths-ctrl | +3.9 [-0.3, +8.3] | 68 | 64 |
| wave-deaths-curr vs wave-base-v1 | -0.4 [-5.3, +4.5] | 63 | 74 |
| wave-base-v1 vs wave-base-ctrl | +7.4 [+3.2, +11.5] | 83 | 54 |
| wave-v1-curr vs wave-v1-ctrl | +1.0 [-1.7, +3.8] | 72 | 72 |
| exp-raw-norm-v1 vs exp-v1 | +18.3 [+15.8, +20.9] | 168 | 25 |
| wave-base-v1 vs heuristic | +39.2 [+35.1, +43.5] | 192 | 2 |
