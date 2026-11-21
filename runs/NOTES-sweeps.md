# Real-weights sweeps, 2026-11-21 (synthetic prompts, temperature 0, num_ctx 2048, guarded launcher)

## Sweep 1 (think on for "code" only; small caps -> hidden thinking used up the caps on the other prompts)
| budget | mode | hit | experts read/token | decode tok/s | output |
|---|---|---|---|---|---|
| 1500 | exact | 70% | 115 | 6.1-6.6 | correct (same as 2500 exact) |
| 1500 | fast (substitute) | 74% | promotions | 19.5 | broken (19% routing mass missed) |
| 2500 | exact | 81% | 72 | 8.2-8.9 | correct, identical to 1500 exact |
| 2500 | fast (substitute) | 85% | promotions | 19.1-19.4 | broken ("con con"), 11% mass missed |

## Sweep 2 (2500 MB, think on, caps 500/300/300)
| mode / policy | hit | missed routing mass | decode tok/s | output |
|---|---|---|---|---|
| exact | 82.5% | 0 | 8.1-8.7 | correct: Fibonacci, $8, sensible thinking |
| fast drop | 79.8% | 15.9% | 18.3-19.3 | broken: repeats the prompt, no thinking block |
| fast drop-renorm | 84.5% | 11.8% | 18.9-19.5 | broken: "1.1.1.1", "con con" |

Conclusion: missing 11-19% of routing mass at every one of the 48 MoE visits per token destroys the model.
Fast mode is not usable at these budgets; next is a threshold mode (fetch only misses that carry weight),
calibrated by teacher-forced KLD vs exact.
`think:false` is not a bug: Inkling still thinks at effort "none" and the parser hides it.
