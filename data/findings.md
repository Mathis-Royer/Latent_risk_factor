# What we know about the data

Single register of every defect found in the data. The builders apply it and copy this text into the files they write (key
`findings`): whoever opens a file finds the corrections and this page together. **A new finding is added here and in the
builder, never in a study.** A wrong return found by hand goes to `data/corrections.txt`, an instrument that is not a company
to `data/not_companies.txt`.

```
python -c "import numpy as np; print(np.load('data/panels/market.npz')['findings'])"
```

## The files that every study reads
| File | Content | Built by | Use it for |
|---|---|---|---|
| `data/panels/market.npz` | 6,581 stocks, every day from 1995 to December 2026. Prices of Tiingo, downloaded on 25 and 26 December 2026 (`data/tiingo_v2/`), checked month by month against the other file | `scripts/build_market.py` | Risk, daily accounts, the portfolio of today |
| `data/world.duckdb` | Every asset and market that we have, raw prices and cleaned returns side by side; grows with the download | `scripts/build_world.py` | China, funds, comparing markets; `src/world.py` turns any choice of assets into a daily file |
| `data/panels/monthly.npz` | Every ordinary share listed in America, **dead ones included**, every month from 1963 to November 2025: returns, company values, dollars traded, 209 published signals | `scripts/build_monthly.py` | Judging any forecast of returns |

The monthly file comes from the free public library of Chen and Zimmermann, release of October 2026, computed from the CRSP and
Compustat databases: `signed_predictors_dl_wide.parquet` (1.9 GB) and `SignalDoc.csv`, from
`https://huggingface.co/datasets/OpenSourceAP/CrossSection/tree/Data-Release-2026.10`, to put in `data/external/osap/`. The
official market return and the Treasury bill rate come from the library of Kenneth French (`data/external/french/`).
None of these files is in git.

## Corrected in the daily file
| Finding | Found | What the builder does |
|---|---|---|
| 176 funds, inverse notes, preferred shares and debts are filed as stocks. Low-risk portfolios rush for them | 26 Dec 2026, in the largest daily gains of the accounts | Left out: `data/not_companies.txt`, copied in `left_out` |
| Splits and distributions counted twice, on the wrong day or not at all: moves up to +1,184,900 % in a day, and false losses on large companies (Liberty Media, -52 % on 18 April 2016, in truth -5 %) | 26 Dec 2026 | `misread` cancels the obvious ones, then every month since 1995 is compared with the monthly file and repaired. Each change is in `fixes`, the verdict of each month in `checked` |
| Our own rule was sometimes wrong (Primo Water, May 2013, truly -25 %: we had kept +549 %) | 26 Dec 2026 | Undone when the month of the vendor agrees with the monthly file |
| The price of another company for one day (Internet Capital, May 2004: -95 %, then +1,642 %) | 26 Dec 2026 | Only the sum of the two moves is kept |
| Two wrong returns outside the reference (National Bank of Greece, Reed Elsevier) | 26 Dec 2026, reading the 113 largest moves that nothing confirmed | `data/corrections.txt` |
| A symbol can pass from one company to another, and a company can change symbol | 25 Dec 2026 | `company` gives the CRSP number behind each stock, month by month |
| Tiingo gives no company value: dollars traded stood for size | 25 Dec 2026 | `value`, month by month, for the companies of the reference |
| Exchange test symbols (ZVZZT, ATEST...) among the most traded stocks | 25 Dec 2026 | Left out by `TEST_SYMBOL` |
| The same company twice in the tradable list, under its old and its new symbol (Valeant and Bausch, Walgreen and Walgreens Boots): 1,182 places of 3.1 million | 26 Dec 2026 | `once` keeps the most traded line |
| Prices typed wrong that come back the next day; rows dated on market holidays | 25 Dec 2026 | The two days become one; the rows are dropped |
| The adjusted price is divided by later splits: filtering on it looks into the future | 25 Dec 2026 | `price` is the price paid that day. No minimum price: shares under 1 dollar are kept |
| Listed bonds, shells and targets of agreed takeovers hardly move | 25 Dec 2026 | Not in the tradable list (`choose`) |

## Not corrected: to remember in every study
| Finding | Size | Consequence |
|---|---|---|
| **Companies that disappeared are missing from the daily file, above all before 2014.** The key `coverage` gives the count year by year | Of the ordinary shares that stop trading within a year, the file has 1 % before 2008, 21 % from 2008 to 2013, 70 % from 2014 to 2024. Of those that had failed: 1 %, 14 %, 59 % (31 % before the download of 26 December 2026). First Republic and Signature Bank are not in the list of Tiingo | At equal rules, the file flatters a portfolio by, in % a year from 2014 to 2025: 1.3 for equal weights, 4.5 for the most volatile fifth of the stocks, 4.5 for the most fallen fifth, 1.0 for the best past year; only 0.1 for the index and 0.2 for the calmest fifth (before the download: 2.3, 7.6, 7.9, 1.6, 0.2 and 0.2). From 1998 to 2007: 4.0, 13.2, 11.8, 6.0, 1.2 and 0.7. **Judge forecasts of returns on the monthly file** (`docs/signal/checks.py missing`) |
| The cause was partly ours: `scripts/download_tiingo.py` kept only the symbols whose last market is the NYSE, Nasdaq or AMEX. A company that fails ends over the counter, often under another symbol (SIVBQ, BBBYQ) | 926 symbols of bankrupt companies and of the expert market: 925 downloaded on 26 December 2026, 229 of them tradable one day. 7,262 others over the counter, not downloaded, where a few more are hidden | What is still missing is not at Tiingo, or hidden among those 7,262. Nothing for those that failed before about 2009 (Lehman, Enron) |
| The year 1996 is wrong for one stock-month in three: prices dated a few days late | 4,255 stock-months marked DOUBTFUL | Harmless for models that learn from 2004 on; do not judge anything on 1996 |
| No loss is given when a stock stops trading | 2,222 stocks | `src/risknet/backtest.py` takes 30 % off the failing ones (Shumway, 1997) |
| Certificates of foreign shares (ADR), real-estate funds and partnerships are not in the reference, and it stops in November 2025 | 16 % of the tradable stocks, 9 % of the dollars | Their returns are only checked by rule, and their `value` is unknown |

## The single file of every market (`data/world.duckdb`)
Built by `scripts/build_world.py` from the raw files. Prices stay as quoted; only the return `ret` is cleaned, and `flag` says why.
| Finding | What the builder does |
|---|---|
| Tiingo has China (Shanghai, Shenzhen), and no exchange of Europe, Japan, Korea or India | Europe is seen only through certificates |
| 950 Chinese "stocks" are funds (symbols in 15, 51, 56, 58) | Not downloaded |
| Tiingo invents rows on Chinese holidays (300 days): they looked like calm days, and hid part of the gain of the network | Removed |
| Chinese volumes are in thousands of shares before June 2014 (median ratio of 1,118) | Multiplied by 1,000 |
| China: about one jump per stock beyond the legal limit of the day (10 or 20 %); the first days of a listing have no limit | Counted in `jumps`; suspended days are flagged |
| China closes before America opens: link of 0.11 the same day, 0.13 the next | **Not corrected**: add up two days before comparing the two markets |
| Cancelled shares quoted 0.000001 dollar "rise" by 80,000 % | Return set to zero, flagged |
| Preferred shares filed as ordinary ones (117: same company, weak link, half the volatility) | `kind` = preferred |
| Two listings of one company: same name is not enough (false pairs), nor is a missing name | `twin_of` only when the link of returns is at least 0.8 |
| Certificates (over the counter): no move on 73 % of days, no trade on 60 % (first 136) | `usable` is false for those that do not trade |
| Cryptocurrencies: wrong prices (up to x 30,000 in a day), open at weekends, list chosen among those alive today | `usable` is false |
| Sectors come from a public list (FinanceDatabase) of **today**: 70 % of American and 87 % of Chinese listings have one | Never an input of a model; only to read results |
| Hourly prices start in 2017 at the earliest, here for 120 large stocks alive today | Kept apart in `data/tiingo_world/hourly/` |

## Cleaning rules found too strong on 27 December 2026
Measured by `docs/pipeline/checks.py`. `market.npz` still follows the old rules, so that past studies stay comparable; the panel of the pipeline
document (section 2.4) will follow the new ones.

| Finding | New rule |
|---|---|
| Of 520 return trips of one day beyond 50 %, 396 come with at least twice the usual volume: real moves (Sirius, October 2002), wrongly erased | Merged only when the volume is usual and no split is near |
| "Jump without volume" set to zero: when the reference can judge, zero is right 9 times of 63 | Kept, and the stock leaves the universe while the day is in the window |
| A monthly gap put on one day: the right day is found 8 % of the time for 1 point, 77 % for 10 points | Repaired from 10 points only |
| 4,338 of the 6,107 doubtful months are in 1996: prices dated a few days late | First decision in 2002 |
| ABM and ACBCQ: our access key was refused (401 or 403) and the symbol was never asked again; 27 other symbols of the catalogue have no price at all | Ask the two again with the next download |
| A symbol taken over by another company: Tiingo gives the prices of the second only (its own documentation says so). 500 lines lost, 118 of them duplicates, and 148 files shorter than announced (`docs/pipeline/selection.py`) | Nothing to do without another source |
| Certificates, all of them, last five years: no move on 54 % of days on average, but 163 trade over 1 M$ a day and move almost every day | Usable one by one, not as a market |

## What the monthly file does not know
- **Returns are deduced from published signals**: exact for 98.6 % of the 3.7 million stock-months (`route` 1 and 2). The last
  month of a dead company is approximate (`route` 3): its takeover premium is missed when the price ends above its yearly high.
- A company that disappears under 35 % of its yearly high is counted as failed and loses 30 % more (Shumway, 1997).
- Only ordinary shares: no real-estate funds, no partnerships, no certificates of foreign shares (ADR). **Companies registered
  abroad and listed in America are there** (Royal Bank of Canada, Accenture, Linde...): a tenth of the value since 2006, 1 or 2 %
  before 2000. The official market leaves them out. Found on 26 December 2026: this page said the opposite.
- The accounts behind the signals are those of the database today: some may have been corrected after their publication.
- The library comes out once a year and stops in December 2025: good for judging a method, not for buying today.
- The list of tradable shares, weighted by value, moves like the official market (correlation 0.999) and earns a little less:
  0.2 % a year since 1970, 0.5 % since 2014. Without 79 large companies registered abroad, the last figure is halved
  (`docs/signal/checks.py lean`).
- The signals are ranks among tradable stocks; an unknown value counts as the middle. Some stop before 2025 (options, short
  interest): `names`, `kind` and `published` say what each one is.
