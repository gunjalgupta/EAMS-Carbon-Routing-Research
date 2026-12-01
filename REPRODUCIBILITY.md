# Reproduction checklist

This document describes the existing ten-grid simulation study. It does **not** claim that the reported evaluation was independently reproduced from this public clone.

1. Record `git rev-parse HEAD`, `python3 --version`, and `python3 -m pip freeze`.
2. Prepare `data/processed/carbon_hourly.csv` using the CarbonCast data script; retain the input-file hashes/coverage report.
3. Confirm the CarbonCast coverage includes all 8,760 hours of 2021, all ten configured grid zones, and no unintended interpolation.
4. Inspect `configs/real_carboncast_constrained.yaml`: `days: 365`, `epoch_minutes: 60`, `rho_max: 0.8`, `dynamic_watts_per_busy_core: 8.0`, `switch_penalty: 0.5`.
5. Execute `python3 -m pytest -q`.
6. Run `PYTHONPATH=. python3 -m eams.cli main --config configs/real_carboncast_constrained.yaml --days 365`, archive its generated results outside the working output directory.
7. Run `PYTHONPATH=. python3 -m eams.cli main --config configs/real_carboncast_constrained_eta020.yaml --days 365`, archive independently.
8. Compare `table_main` output to `results/paper/annual_comparison.csv`. Allow only the explicitly documented changes attributable to the EAMS switching penalty; compare the other policy rows.
9. Document any discrepancy rather than overwriting the reported numbers.
10. The full sensitivity and Kubernetes/Istio evaluations have separate reproduction steps and are not fully reproduced by the commands above.

## Important boundaries

The CSV in `results/paper/` contains **manually transcribed values from completed local CLI output**, not a raw optimizer trace. Independent replication requires the datasets and exact code revision, especially because optimization-solver differences can affect routing ties and route-change counts.
