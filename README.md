# CaliforniaLoad | Energy, FSA 1

Run main.py in PyCharm with Python 3.12.10, then run verify.py. Create or select a Python 3.12 interpreter in PyCharm. To reproduce from the archive in a clean Python 3.12 virtual environment, open a terminal in this directory.

    python -m pip install -r requirements.txt
    python main.py --no-open
    python verify.py

main.py opens the dashboard in Windows unless --no-open is set. It uses the local hourly.csv without internet access. Each run updates results/. The fixed reference/ contains the report outputs. Timing changes are expected. Training uses 2019–23, cutoff selection uses 2024, and final evaluation uses 2025. The independent models omit the published forecast. Other model inputs include the published day-ahead forecast.

## Source and reproducibility

[EIA CISO workbook](https://www.eia.gov/electricity/gridmonitor/knownissues/xls/CISO.xlsx) • [Reporting definitions and availability](https://www.eia.gov/electricity/930-content/about.html) • [CAISO net demand](https://www.caiso.com/todays-outlook)

The published hourly sheet is filtered to 2019–2025. Hour is the EIA interval ordinal. features.py adjusts post-transition hours on daylight-saving dates. See extraction.txt for the original workbook SHA-256. The data provider revises its live workbook. To regenerate hourly.csv in a separate project copy, use python prepare.py PATH_TO_CISO.xlsx. The CSV in this archive has SHA-256 fc2ae0474f3ec3d6ce2287024dfda11420b93ed145a391715d6f396b0a5f6e60.

main.py trains models, features.py constructs predictors, charts.py plots results, and verify.py checks saved predictions against the reference. diagnostics.py measures reliance on each input and repeats the fixed forest with ten seeds. The retrospective solar calculation is isolated from training. Results cover the CISO balancing area only. OpenAI ChatGPT (Codex) assisted with code, research, execution, analysis and documentation.

