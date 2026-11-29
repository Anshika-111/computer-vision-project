# SIMULATED study results (not real data)

Everything in this folder is **synthetic**. It was generated on 2026-11-28 to show the *expected*
outcome of the mini-game study in a presentation. No real participants are involved.

- `sim_*.jsonl`: 20 simulated participants (6 normal, 7 protan, 7 deutan; severity 0.4–1.0),
  36 trials each (2 games x 3 conditions x 6). Every line has `"simulated": true`.
- The assumed effects (accuracy and RT per condition and severity) are hand-picked, not measured.
- Running `python -m scripts.analyze_study` on this folder regenerates `results/study_*.csv` and the `results/report/` study files from simulated data.
- No PNG figure: matplotlib is not a project dependency. Build the slide chart from `study_conditions.csv`.

The 16 real sessions (P01–P16) are not in this folder; Iris has them locally.
Do not cite these numbers as measured findings. Anything built from them must be labelled as simulated.
