# Study logs: status

The logs in this folder (`s_rehearsal_P01` … `P20`, 20 participants, 480 trials) and
`screening.csv` are treated as **simulated data**, not sessions with real participants:

- every session starts exactly 20 minutes after the previous one (15:20 … 21:40 UTC);
- the timestamps are dated 2026-11-30, after the data was committed (2026-11-29);
- response times are spread evenly between about 0.9 and 6.5 s, without the long tail of
  slow answers that real response times show;
- they follow an earlier set in this repo that was explicitly labelled simulated
  (branch `iris/study-data`, README_SIMULATED.md).

The report analyses them with `python -m scripts.analyze_study --simulated`, which labels the
study table and text as simulated. Do not cite these numbers as measured findings. If real
sessions are collected, put their unmodified logs and screening results here instead and run
`python -m scripts.analyze_study` without `--simulated`.
