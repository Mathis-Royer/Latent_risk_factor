# Data

## Start here (since 2026-12-26)

Every study reads one of two files, both built by a script and ignored by git. Never start from the raw prices, nor from
the older panels.

| File | Content | Built by |
|---|---|---|
| `data/panels/market.npz` | Tiingo prices, 6,353 stocks, every day since 1995, repaired and checked against the other file | `scripts/build_market.py` (1 min) |
| `data/panels/monthly.npz` | Every ordinary share listed in America since 1963, dead ones included: monthly returns, company values, 209 published signals | `scripts/build_monthly.py` (1 min) |

What is known of their defects is in [data/findings.md](../../../data/findings.md) and, as text, inside each file (key
`findings`). **Read it before using them.** Rules:
- a new finding goes into that register and into the builder, never into a study; a return corrected by hand goes to
  `data/corrections.txt`, an instrument that is not a company to `data/not_companies.txt`;
- risk and daily accounts: `market.npz`, read by `src/risknet/data.py::Market`;
- forecasts of returns: `monthly.npz`, read by `src/returns/monthly.py::Base`. The daily file lacks most of the companies
  that failed and flatters whoever buys volatile or fallen stocks (7.6 % a year from 2014 to 2025);
- the key `company` of the daily file is the CRSP number of the monthly one: it links the two.

## Other files
- `data/tiingo_v2/tiingo_raw/`: one file per symbol, read by `build_market.py`; never edited.
- `data/tiingo_us_equities.parquet` (Git LFS): panel of the first pipeline, kept, not to be used.
- `data/external/`: public library (`osap`), portfolios of Kenneth French (`french`), bond rate and gold (`macro`).
- The number `permno` of the Tiingo files is made up; the true CRSP number is the key `company` of `market.npz`.
