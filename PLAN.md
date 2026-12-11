# Project Plan

Deadline: Fri Dec 11, 2026, 11:59pm, two Gradescope submissions (team form with code link, and a 4 to 6 page PDF report). The plan below is built backwards from that.

## What the report must contain (from the assignment)

1. Problem description, related work, and a figure illustrating the model.
2. Mathematically precise models and learning algorithms.
3. At least one plot of the learning objective against EM iterations.
4. A visualization of the learned model structure (stage posteriors, learned duration distributions, samples, example RUL predictions). Summary numbers alone are not enough.

The Gradescope form also needs: each member's contribution, implementation details, references for any adapted code, a high-level description of what the code does, the languages used, and a link that shares the repo with course staff.

## Scope in priority order

Must have: HMM and HSMM on FD001 with EM curves, synthetic parameter recovery check, validation log-likelihood comparison against the GMM baseline, RMSE and PHM08 score on FD001 test engines, 90 percent interval coverage.

Should have: FD002 to FD004 with operating condition normalization, choice of the number of stages on validation likelihood.

Stretch: the branching HMM for FD003 and FD004. If time is short, describe it as future work in the report and say so honestly rather than presenting a half-working model.

## Status and timeline

The model code is written and tested on synthetic data: HMM, HSMM and branching HMM EM, RUL prediction with intervals, the GMM baseline, plots, and the experiment scripts. It has not yet been run on real C-MAPSS data, so there are no real results or numbers yet. The 24.9 RMSE in the proposal cannot be quoted in the report unless we reproduce it, so report whatever the rerun gives.

Thursday Dec 10, evening: get the repo onto GitHub with `scripts/sync.sh`, share it with course staff, download C-MAPSS into `data/`, and run `run_model.py` for hmm and hsmm on FD001. Fix anything that breaks on real data first.

Thursday night to Friday morning: run all four subsets and `compare_models.py`, check the objective curves and figures, and choose the number of stages from validation log-likelihood.

Friday midday: write the report in the NeurIPS preprint style while the remaining runs finish. Use `results/synthetic_check.json` for the correctness section.

Friday 6pm: freeze results. Friday 6pm to 10pm: assemble the PDF, proofread, fill in the Gradescope form. Submit by 10pm to leave margin.

## Suggested division of work for the remaining time

Since the code is written, the remaining work is running experiments and writing. One person runs FD001 and FD002 and owns the HMM and results sections, one runs FD003 and FD004 and owns the HSMM and branching sections, and one owns the introduction, related work, the model figure, the synthetic correctness section and the Gradescope form. Everyone reads the models section, since the report must describe them precisely, and one person does the final read-through of the PDF.

## Risks

The HSMM may be too slow on the longest engines (543 cycles). Mitigation: cap durations, vectorize, and run FD001 first. The branching HMM may not finish. Mitigation: it is in the stretch tier. Early-life RUL predictions will be weak because sensors barely move, so say this plainly in the results discussion and consider reporting the standard capped RUL variant alongside the raw one.
