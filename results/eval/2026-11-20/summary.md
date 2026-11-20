# Evaluation 2026-11-20

200 episodes per agent on seeds eval-0..eval-199, wave 1 starts, max wave 1001, sampled (seeded per episode) actions. CIs are 95% (bootstrap for waves, Wilson for clear rates).

| Agent | Steps | Mean wave [95% CI] | Median | p90 | Max | Ball throws | Wave 50 clear (reached) | Wave 100 clear (reached) | Wave 150 clear (reached) | Wave 200 clear (reached) | Wave 250 clear (reached) | Wave 300 clear (reached) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave-deaths-eter | 150M | 62.1 [57.0, 67.4] | 50 | 108 | 250 | 40% | 49% (138) | 66% (32) | 71% (7) | 50% (4) | 0% (2) | — |
| runs/_init/wave-base-v1-637652400.pt | 638M | 61.4 [57.3, 65.8] | 50 | 100 | 250 | 41% | 54% (155) | 62% (26) | 60% (5) | 100% (2) | 0% (1) | — |
| wave-deaths-curr | 150M | 58.5 [54.5, 63.0] | 50 | 100 | 200 | 47% | 49% (134) | 67% (21) | 50% (6) | 0% (2) | — | — |
| runs/_init/wave-exp-v1-485377200.pt | 485M | 56.1 [52.2, 60.2] | 50 | 100 | 200 | 44% | 52% (129) | 62% (21) | 100% (1) | 0% (1) | — | — |
| wave-base-ctrl | 141M | 51.5 [48.8, 54.3] | 50 | 75 | 117 | 50% | 40% (131) | 29% (14) | — | — | — | — |
| heuristic | — | 20.1 [18.7, 21.4] | 18 | 35 | 60 | 13% | 25% (4) | — | — | — | — | — |

Paired comparisons (same seeds): mean wave difference A - B [95% CI], seeds where each is ahead.

| A vs B | Mean difference [95% CI] | A ahead | B ahead |
|---|---|---|---|
| runs/_init/wave-exp-v1-485377200.pt vs runs/_init/wave-base-v1-637652400.pt | -5.3 [-10.9, +0.2] | 60 | 83 |
| runs/_init/wave-exp-v1-485377200.pt vs wave-base-ctrl | +4.6 [+0.4, +9.0] | 72 | 65 |
| wave-deaths-eter vs wave-deaths-curr | +3.6 [-2.4, +9.4] | 81 | 56 |
| wave-deaths-eter vs runs/_init/wave-base-v1-637652400.pt | +0.7 [-5.6, +7.2] | 76 | 74 |
