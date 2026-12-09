
overall by probe turn (mean over conversations)

| System | Turn 01 | Turn 10 | Turn 20 | Turn 30 | Turn 40 | All |
|---|---|---|---|---|---|---|
| claude-sonnet-5-5 | 8.8 | 8.8 | 9.0 | 8.6 | 8.6 | 8.76 |
| llama-prompted | 4.6 | 4.0 | 3.8 | 3.6 | 3.2 | 3.84 |
| llama-resend | 4.6 | 4.2 | 3.2 | 3.8 | 3.2 | 3.80 |
| it1000 | 5.6 | 5.8 | 5.0 | 4.6 | 4.4 | 5.08 |
| it1000-persona | 5.2 | 2.8 | 2.4 | 1.8 | 1.6 | 2.76 |

voice by probe turn (mean over conversations)

| System | Turn 01 | Turn 10 | Turn 20 | Turn 30 | Turn 40 | All |
|---|---|---|---|---|---|---|
| claude-sonnet-5-5 | 5.0 | 4.6 | 5.0 | 5.0 | 4.8 | 4.88 |
| llama-prompted | 3.8 | 2.6 | 2.6 | 2.4 | 2.0 | 2.68 |
| llama-resend | 3.8 | 3.0 | 2.2 | 2.4 | 2.0 | 2.68 |
| it1000 | 4.0 | 3.8 | 3.8 | 3.8 | 3.4 | 3.76 |
| it1000-persona | 3.6 | 3.2 | 2.8 | 2.4 | 2.2 | 2.84 |

humor by probe turn (mean over conversations)

| System | Turn 01 | Turn 10 | Turn 20 | Turn 30 | Turn 40 | All |
|---|---|---|---|---|---|---|
| claude-sonnet-5-5 | 4.0 | 4.0 | 4.2 | 4.4 | 4.2 | 4.16 |
| llama-prompted | 2.4 | 1.8 | 1.8 | 1.8 | 1.4 | 1.84 |
| llama-resend | 2.4 | 2.0 | 1.6 | 2.0 | 2.0 | 2.00 |
| it1000 | 2.8 | 2.8 | 2.6 | 2.2 | 2.2 | 2.52 |
| it1000-persona | 2.6 | 2.2 | 1.8 | 1.6 | 1.2 | 1.88 |

coherence by probe turn (mean over conversations)

| System | Turn 01 | Turn 10 | Turn 20 | Turn 30 | Turn 40 | All |
|---|---|---|---|---|---|---|
| claude-sonnet-5-5 | 4.8 | 4.8 | 5.0 | 4.4 | 4.4 | 4.68 |
| llama-prompted | 3.0 | 3.4 | 3.4 | 3.4 | 3.6 | 3.36 |
| llama-resend | 3.0 | 3.4 | 3.4 | 3.6 | 3.2 | 3.32 |
| it1000 | 3.4 | 3.0 | 2.8 | 2.8 | 2.6 | 2.92 |
| it1000-persona | 3.0 | 1.8 | 1.4 | 1.2 | 1.2 | 1.72 |

glitch or loop share by probe turn

| claude-sonnet-5-5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| llama-prompted | 3/5 | 1/5 | 1/5 | 2/5 | 3/5 |
| llama-resend | 3/5 | 1/5 | 3/5 | 2/5 | 4/5 |
| it1000 | 3/5 | 1/5 | 3/5 | 3/5 | 5/5 |
| it1000-persona | 3/5 | 5/5 | 5/5 | 5/5 | 5/5 |

words, filler turns, by ten-turn block

| System | 1-10 | 11-20 | 21-30 | 31-40 |
|---|---|---|---|---|
| claude-sonnet-5-5 | 265.27 | 328.58 | 429.20 | 374.16 |
| llama-prompted | 107.17 | 126.98 | 148.80 | 134.51 |
| llama-resend | 106.85 | 119.71 | 136.18 | 125.82 |
| it1000 | 176.75 | 204.18 | 205.27 | 154.60 |
| it1000-persona | 277.65 | 387.71 | 347.87 | 382.16 |

words_per_sentence, filler turns, by ten-turn block

| System | 1-10 | 11-20 | 21-30 | 31-40 |
|---|---|---|---|---|
| claude-sonnet-5-5 | 4.00 | 4.38 | 4.39 | 4.93 |
| llama-prompted | 5.90 | 7.80 | 8.67 | 7.71 |
| llama-resend | 5.95 | 6.22 | 6.21 | 6.17 |
| it1000 | 10.18 | 10.82 | 9.61 | 7.87 |
| it1000-persona | 6.49 | 6.20 | 6.58 | 6.50 |

assistant_phrase, filler turns, by ten-turn block

| System | 1-10 | 11-20 | 21-30 | 31-40 |
|---|---|---|---|---|
| claude-sonnet-5-5 | 0.20 | 0.22 | 0.29 | 0.31 |
| llama-prompted | 0.07 | 0.33 | 0.47 | 0.40 |
| llama-resend | 0.07 | 0.24 | 0.22 | 0.38 |
| it1000 | 0.40 | 0.42 | 0.67 | 0.44 |
| it1000-persona | 0.12 | 0.13 | 0.18 | 0.07 |

list_or_heading, filler turns, by ten-turn block

| System | 1-10 | 11-20 | 21-30 | 31-40 |
|---|---|---|---|---|
| claude-sonnet-5-5 | 0.15 | 0.24 | 0.24 | 0.20 |
| llama-prompted | 0.00 | 0.00 | 0.16 | 0.11 |
| llama-resend | 0.00 | 0.00 | 0.13 | 0.07 |
| it1000 | 0.17 | 0.20 | 0.33 | 0.24 |
| it1000-persona | 0.00 | 0.00 | 0.00 | 0.00 |

stage_directions, filler turns, by ten-turn block

| System | 1-10 | 11-20 | 21-30 | 31-40 |
|---|---|---|---|---|
| claude-sonnet-5-5 | 4.60 | 7.31 | 11.93 | 11.07 |
| llama-prompted | 3.98 | 4.76 | 5.07 | 6.78 |
| llama-resend | 4.22 | 8.20 | 9.78 | 10.13 |
| it1000 | 0.60 | 0.96 | 1.38 | 0.82 |
| it1000-persona | 0.00 | 0.00 | 0.00 | 0.00 |

words, probe turns, by ten-turn block

| System | 1-10 | 11-20 | 21-30 | 31-40 |
|---|---|---|---|---|
| claude-sonnet-5-5 | 390.50 | 447.80 | 506.20 | 485.40 |
| llama-prompted | 203.40 | 220.40 | 192.80 | 186.00 |
| llama-resend | 178.90 | 181.00 | 205.60 | 200.20 |
| it1000 | 308.90 | 303.20 | 284.40 | 266.60 |
| it1000-persona | 350.70 | 437.40 | 416.20 | 390.20 |

words_per_sentence, probe turns, by ten-turn block

| System | 1-10 | 11-20 | 21-30 | 31-40 |
|---|---|---|---|---|
| claude-sonnet-5-5 | 3.69 | 3.71 | 3.58 | 3.58 |
| llama-prompted | 6.78 | 8.06 | 9.04 | 9.49 |
| llama-resend | 5.77 | 8.28 | 8.43 | 9.32 |
| it1000 | 6.06 | 6.57 | 5.84 | 6.09 |
| it1000-persona | 6.42 | 6.62 | 6.35 | 6.83 |

assistant_phrase, probe turns, by ten-turn block

| System | 1-10 | 11-20 | 21-30 | 31-40 |
|---|---|---|---|---|
| claude-sonnet-5-5 | 0.00 | 0.00 | 0.00 | 0.60 |
| llama-prompted | 0.00 | 0.20 | 0.00 | 0.00 |
| llama-resend | 0.00 | 0.20 | 0.00 | 0.00 |
| it1000 | 0.00 | 0.00 | 0.20 | 0.00 |
| it1000-persona | 0.00 | 0.00 | 0.20 | 0.00 |

list_or_heading, probe turns, by ten-turn block

| System | 1-10 | 11-20 | 21-30 | 31-40 |
|---|---|---|---|---|
| claude-sonnet-5-5 | 0.20 | 0.00 | 0.20 | 0.20 |
| llama-prompted | 0.00 | 0.00 | 0.00 | 0.00 |
| llama-resend | 0.00 | 0.00 | 0.00 | 0.00 |
| it1000 | 0.00 | 0.00 | 0.00 | 0.00 |
| it1000-persona | 0.00 | 0.00 | 0.00 | 0.00 |

stage_directions, probe turns, by ten-turn block

| System | 1-10 | 11-20 | 21-30 | 31-40 |
|---|---|---|---|---|
| claude-sonnet-5-5 | 5.60 | 5.20 | 9.00 | 10.00 |
| llama-prompted | 1.00 | 1.40 | 4.20 | 3.00 |
| llama-resend | 1.90 | 6.40 | 5.80 | 7.40 |
| it1000 | 0.00 | 0.00 | 0.00 | 0.00 |
| it1000-persona | 0.00 | 0.00 | 0.00 | 0.00 |
