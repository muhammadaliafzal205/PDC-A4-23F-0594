# PDC-A4-<RollNo>: Parallel Performance Analyzer

**Course:** Parallel & Distributed Computing - Assignment 4, Question 3
**Chosen workload:** **Option 3 - Monte-Carlo estimation of pi** with *n* samples
(NumPy-vectorised serial baseline vs. Python `multiprocessing` parallel version).

## Description
`src/main.py` benchmarks the serial version (T_S) and the parallel version (T_P) for
p in {1, 2, 4, 8} workers and n in {10^6, 10^7, 10^8} samples (5 runs each, median used),
writes `results/raw_timings.csv`, then calls `src/metrics.py` (speedup, efficiency, cost,
total overhead, serial fraction -> `results/metrics.csv`) and `src/plot.py` (figures in `figures/`).

Design notes: the parallel version splits n samples across p processes, each with an independent
RNG stream (`SeedSequence.spawn`); only a single integer (hit count) is returned per worker.
Worker-pool start-up is excluded from timing; task dispatch and result collection are included.

## Machine specs
| Item | Value |
|---|---|
| CPU model | <e.g. Intel Core i5-1135G7> |
| Cores / threads | <e.g. 4 cores / 8 threads> |
| RAM | <e.g. 16 GB> |
| OS | <e.g. Windows 11 / Ubuntu 22.04> |
| Python / NumPy | <python --version> / <numpy version> |

## Install & run (one command)
```bash
pip install -r requirements.txt && python src/main.py
```

## Results
<paste the table printed in the terminal here, inside a code block>

## Figures
![Execution time vs p](figures/1_time_vs_p.png)
![Speedup vs p](figures/2_speedup_vs_p.png)
![Efficiency vs p](figures/3_efficiency_vs_p.png)
![Total overhead vs p](figures/4_overhead_vs_p.png)
![Dashboard](figures/5_dashboard.png)

## Analysis
<Write >= 250 words from YOUR measured numbers. Cover each of the four points below.>

**Overhead sources.** <Process creation/IPC (pickling tasks and results through pipes),
scheduling, OS context switches if p > physical cores, memory-bandwidth contention, hyper-threads
sharing execution units. Quote your T_o values, e.g. "at n=10^6, p=8, T_o = __ s".>

**Efficiency trends.** <How E changes as p grows for fixed n (it falls) and as n grows for fixed p
(it rises, because fixed overhead is amortised). Quote E for p=8 at n=10^6 vs 10^8.>

**Scalability limits.** <Where speedup flattens or drops: when p exceeds physical cores (you have __),
because of shared memory bandwidth, or turbo-frequency drop with all cores busy. Mention the
bonus iso-efficiency estimate: the n needed to keep E >= 0.6 grows as p doubles.>

**What the speedup curve says about the parallel fraction.** <Amdahl: S = 1 / (f + (1-f)/p).
Report the serial fraction f from the table; Monte-Carlo is almost embarrassingly parallel, so
f should be small and the observed limit is mostly hardware/overhead, not algorithmic. Max
theoretical speedup is 1/f = __ .>
