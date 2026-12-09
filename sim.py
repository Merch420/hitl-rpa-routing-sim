"""Monte Carlo simulation of confidence-based routing in human-in-the-loop intelligent RPA.

Companion code for: M. Zhanserikov, "Human-in-the-Loop Intelligent Robotic Process
Automation: A Human-Centered Framework for Integrating Large Language Models into
Business Process Automation".

IMPORTANT: all data are SYNTHETIC. Every parameter below is an assumption chosen for
illustration, not a measurement. The simulation shows how the routing mechanism behaves
under these assumptions; it is not evidence of real-world performance.

Usage:  python sim.py            (writes results/results.csv and results/summary.md)
"""

import csv
import os

import numpy as np

# ---------------------------------------------------------------- assumptions
N_CASES = 2000          # invoices per run
N_RUNS = 30             # independent runs (seeds 0..29)
P_TEMPLATE = 0.40       # share of invoices with a known layout (classical RPA can handle them)
P_HIGH_RISK = 0.15      # share of invoices above the amount limit
P_UNREADABLE = 0.03     # inputs the cognitive layer cannot interpret at all
BETA_A, BETA_B = 9.0, 1.5   # per-case probability that the AI proposal is correct ~ Beta(a, b)
CAL_NOISE_SD = 0.03     # noise of a calibrated confidence estimate
RAW_GAMMA = 0.25        # raw (uncalibrated) confidence = p ** gamma -> overconfident

TAU_L, TAU_H = 0.60, 0.95   # routing thresholds
AUDIT_RATE = 0.05           # random sample of straight-through cases sent to review

T_MANUAL = 6.0          # minutes per manually processed invoice
T_VERIFY = 1.5          # minutes to verify an AI proposal
ERR_MANUAL = 0.02       # human error rate in manual processing
ERR_TEMPLATE_BOT = 0.005  # error rate of a template-based classical bot
P_CATCH = 0.90          # probability that a reviewer detects a wrong proposal (1 - automation bias)

T_CRIT_29 = 2.045       # Student t, 0.975 quantile, 29 degrees of freedom


def generate(rng):
    n = N_CASES
    template = rng.random(n) < P_TEMPLATE
    high_risk = rng.random(n) < P_HIGH_RISK
    unreadable = rng.random(n) < P_UNREADABLE
    p = rng.beta(BETA_A, BETA_B, n)
    ai_correct = (rng.random(n) < p) & ~unreadable
    conf_cal = np.clip(p + rng.normal(0, CAL_NOISE_SD, n), 0, 1)
    conf_raw = p ** RAW_GAMMA
    conf_cal[unreadable] = 0.0
    conf_raw[unreadable] = 0.0
    return dict(template=template, high_risk=high_risk, unreadable=unreadable,
                ai_correct=ai_correct, conf_cal=conf_cal, conf_raw=conf_raw)


def manual(rng, mask):
    """Errors and minutes for cases processed fully by hand."""
    errors = (rng.random(mask.size) < ERR_MANUAL) & mask
    return errors, T_MANUAL * mask


def classical_rpa(c, rng):
    bot = c["template"]
    bot_err = (rng.random(N_CASES) < ERR_TEMPLATE_BOT) & bot
    man_err, minutes = manual(rng, ~bot)
    return bot_err | man_err, minutes, bot


def full_irpa(c, rng):
    auto = ~c["unreadable"]
    man_err, minutes = manual(rng, ~auto)
    return (~c["ai_correct"] & auto) | man_err, minutes, auto


def hitl(c, rng, conf_key):
    conf = c[conf_key]
    stp = (conf >= TAU_H) & ~c["high_risk"] & ~c["unreadable"]
    man = (conf < TAU_L) | c["unreadable"]
    verify = ~stp & ~man
    audit = stp & (rng.random(N_CASES) < AUDIT_RATE)
    reviewed = verify | audit
    caught = rng.random(N_CASES) < P_CATCH
    wrong = ~c["ai_correct"]
    err_reviewed = wrong & reviewed & ~caught
    err_stp = wrong & stp & ~audit
    man_err, man_min = manual(rng, man)
    minutes = man_min + T_VERIFY * reviewed
    no_touch = stp & ~audit
    return err_reviewed | err_stp | man_err, minutes, no_touch


STRATEGIES = [
    ("Classical RPA", lambda c, r: classical_rpa(c, r)),
    ("Fully automated IRPA", lambda c, r: full_irpa(c, r)),
    ("HITL, calibrated confidence", lambda c, r: hitl(c, r, "conf_cal")),
    ("HITL, raw LLM confidence", lambda c, r: hitl(c, r, "conf_raw")),
]


def ci(values):
    v = np.asarray(values, dtype=float)
    m = v.mean()
    h = T_CRIT_29 * v.std(ddof=1) / np.sqrt(v.size)
    return m, m - h, m + h


def main():
    rows = []
    for run in range(N_RUNS):
        cases = generate(np.random.default_rng(run))
        for k, (name, fn) in enumerate(STRATEGIES):
            rng = np.random.default_rng(10_000 + 100 * run + k)
            errors, minutes, no_touch = fn(cases, rng)
            rows.append(dict(run=run, strategy=name,
                             error_rate_pct=100 * errors.mean(),
                             automation_rate_pct=100 * no_touch.mean(),
                             minutes_per_case=minutes.mean()))

    os.makedirs("results", exist_ok=True)
    with open("results/results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    lines = [f"Synthetic data, {N_RUNS} runs x {N_CASES} cases, mean [95% CI]\n",
             "| Strategy | Residual error, % | Automation rate, % | Human minutes per case |",
             "|---|---|---|---|"]
    for name, _ in STRATEGIES:
        sub = [r for r in rows if r["strategy"] == name]
        cells = []
        for key in ("error_rate_pct", "automation_rate_pct", "minutes_per_case"):
            m, lo, hi = ci([r[key] for r in sub])
            cells.append(f"{m:.2f} [{lo:.2f}; {hi:.2f}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    with open("results/summary.md", "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
