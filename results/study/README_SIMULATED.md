# SIMULATED study results (not real data)

Everything in this folder is **synthetic**. It was generated on 2026-11-28 to show the *expected*
outcome of the mini-game study in a presentation. No real participants are involved.

- `sim_*.jsonl`: 20 simulated participants (6 normal, 7 protan, 7 deutan; severity 0.4–1.0),
  36 trials each (2 games x 3 conditions x 6). Every line has `"simulated": true`.
- The assumed effects (accuracy and RT per condition and severity) are hand-picked, not measured.
- `results/study_*.csv` and `results/report/` study files were produced by the unchanged `scripts/analyze_study.py` (default args).
- No PNG figure: matplotlib is not a project dependency. Build the slide chart from `study_conditions.csv`.

Participant ids are `S01`–`S20` and session ids start with `sim_` so they cannot be mistaken for
server-written logs (`P..` / `s_...`). `screening.csv` holds the assumed profiles, not plate results.

Any table, figure or sentence built from these files must say the data is simulated. Do not
describe these numbers as measurements from participants.
