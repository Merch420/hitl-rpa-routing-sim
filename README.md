# hitl-rpa-routing-sim

Companion code for the paper **"Human-in-the-Loop Intelligent Robotic Process Automation: A Human-Centered Framework for Integrating Large Language Models into Business Process Automation"** (M. Zhanserikov, Satbayev University).

A small Monte Carlo simulation of the confidence-based routing mechanism from Section 3.2 of the paper, applied to the invoice-processing scenario from Section 4.

> **All data are synthetic.** Every parameter (share of known templates, AI accuracy distribution, reviewer detection rate, time per case, thresholds) is an assumption listed at the top of `sim.py`. The results show how the routing mechanism behaves *under these assumptions*; they are not measurements and are not evidence of real-world performance.

## Compared strategies

| Strategy | Description |
|---|---|
| Classical RPA (baseline) | Template bot processes invoices with a known layout; all others are processed manually |
| Fully automated IRPA (baseline) | Every readable invoice is processed by the AI proposal without human review |
| HITL, calibrated confidence | Routing with τl = 0.60, τh = 0.95, high-risk cases always verified, 5 % random audit of straight-through cases |
| HITL, raw LLM confidence | Same routing, but on overconfident (uncalibrated) confidence scores |

Metrics: residual error rate (wrong invoices that reach the ERP system), automation rate (cases no human touched), human minutes per case. 30 independent runs × 2000 cases; mean and 95 % confidence interval (Student t over runs).

## Reproduce

```bash
pip install -r requirements.txt
python sim.py
```

Outputs `results/results.csv` (per-run values) and `results/summary.md` (table reported in the paper). Tested with Python 3.14 and NumPy 2.3.

## Results (from `results/summary.md`)


| Strategy | Residual error, % | Automation rate, % | Human minutes per case |
|---|---|---|---|
| Classical RPA | 1.42 [1.32; 1.52] | 39.88 [39.55; 40.22] | 3.61 [3.59; 3.63] |
| Fully automated IRPA | 13.72 [13.45; 13.99] | 96.94 [96.77; 97.11] | 0.18 [0.17; 0.19] |
| HITL, calibrated confidence | 1.84 [1.73; 1.94] | 15.09 [14.82; 15.35] | 1.53 [1.52; 1.54] |
| HITL, raw LLM confidence | 5.92 [5.68; 6.16] | 55.93 [55.46; 56.39] | 0.80 [0.79; 0.81] |
