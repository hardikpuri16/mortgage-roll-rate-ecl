# Data

Nothing licensed is in this repository. Put the inputs below in `data/raw/` and run the pipeline from the top-level README.

| Input | Where it goes | In the repo? | How to get it |
|---|---|---|---|
| Freddie Mac Single-Family Loan-Level Dataset, **sample** files for 2005, 2006, 2007, 2008, 2012 and 2013 (`sample_YYYY.zip`, about 50 MB each) | `data/raw/` | No: free, but requires registration and the terms do not allow redistribution | Register at [freddiemac.com/research/datasets/sf-loanlevel-dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) and download the "Sample" zips. Leave them zipped: phase 1 extracts them. |
| Freddie Mac user guide and file layout (`user_guide.pdf`, `file_layout_july_2026.xlsx`) | `data/raw/docs/` | No (Freddie Mac documents) | Same page. Optional: the field layout they define is already transcribed in [`schema/`](../schema), with guide page numbers. If the xlsx is present, phase 1 rebuilds `schema/` from it. |
| State unemployment (`XXUR`), FHFA state house price indexes (`XXSTHPI`), national `UNRATE` and `USSTHPI` from FRED | `data/raw/fred/` | **Yes** (US government data, public domain) | Committed as fetched on 2026-12-19. `*.missing` marks series FRED does not publish (Guam, Virgin Islands, Puerto Rico HPI). |
| 30-year fixed mortgage rate `MORTGAGE30US` (Freddie Mac PMMS, via FRED) | `data/raw/fred/MORTGAGE30US.csv` | No (copyrighted by Freddie Mac) | Download the CSV from [fred.stlouisfed.org/series/MORTGAGE30US](https://fred.stlouisfed.org/series/MORTGAGE30US) and save it under that name. The code would fetch it itself, but FRED has refused scripted downloads since December 2026. |
| Federal Reserve 2026 supervisory scenarios: Baseline, Severely Adverse and Historic domestic CSVs | `data/raw/fed/` | **Yes** (public) | From [federalreserve.gov/supervisionreg/files/](https://www.federalreserve.gov/supervisionreg/files/). |

Everything else under `data/` (`interim/`, `processed/`) is rebuilt by the pipeline and is not committed: it is computed from the licensed loan files at row level.

The aggregate outputs in [`reports/`](../reports) (transition rates, calibration tables, ECL by segment) contain no loan-level rows and are committed. One exception, `reports/phase1/odd_transitions.csv`, lists example loan identifiers, so it is kept out.
