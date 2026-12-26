# Everything that was tested

Written by `scripts/run_tests.py`: do not edit. Older answers are kept in `docs/tests/`; the number of trials is in [trials.csv](trials.csv).

## Quick tests (data version 3331af)

| Question | Answer | Before | State | Details |
|---|---|---|---|---|
| How many risks per stock, and how many have a known name? | 24 real risks a year, 18 near a known group, 6 without a name; 70 % of the stocks carry two or more | 25 real risks a year, 19 near a known group, 6 without a name; 70 % of the stocks carry two or more | up to date | [heatmap.py](latent/heatmap.py) |
| Does keeping more risks spoil the forecast? | links explained with 10 then 250 risks: raw 21.9 then 14.7 %; learned 27.1 then 27.7 %; known 32.7 then 33.5 % |  | up to date | [how_many.py](latent/how_many.py) |
| Which length of return, from a day to a month, announces links best (2003-2025)? | past links against next year's: 1 d 0.433, 2 d 0.415, 3 d 0.408, 5 d 0.370, 10 d 0.321, 21 d 0.271 |  | up to date | [links.py](latent/links.py) |
| Do hours do better than days (2020-2026)? | agreement, market removed, one year of past: week 0.449, day 0.598, hour 0.635; three months of past: day 0.486, hour 0.591 |  | up to date | [hourly.py](latent/hourly.py) |
| How fast do links change, is an old memory useful? | agreement: ten equal years 0.331, fading over a year 0.379; links three months old lose 5%, one year old 14% |  | up to date | [ageing.py](latent/ageing.py) |
| Do models trained on America work in China? How fast do they age? | attention against linear: America -0.0183 (t -13.1); China -0.0136 (t -10.8) | attention against linear: America -0.0080 (t -5.8); China -0.0043 (t -2.8) | up to date | [transfer.py](latent/transfer.py) |
| Which hidden risks are found in an invented market? | truth captured: PCA 10 94 %, linear 91 %, attention 93 %, vae 86 %; group asleep, link 0.4: PCA 10 4.7, attention 0.1 spreads | truth captured: PCA 10 94 %, linear 91 %, attention 93 %, vae 86 %; group asleep, link 0.4: PCA 4.7, attention 0.1 spreads | up to date | [planted.py](latent/planted.py) |
| What would a perfect knowledge of links bring to a portfolio? | volatility, past links then true ones: base 17.7 then 13.4 %; 200 stocks 18.3 then 16.4 %; 1500 stocks 17.6 then 11.0 %; no limit per stock 17.2 then 12.8 %; 1 % at most 21.0 then 18.8 %; 0.4 % at most 21.6 then 21.1 %; China, 150 stocks 24.4 then 20.0 %; America, 150 stocks 19.1 then 15.3 % | volatility, past links then true ones: base 17.7 then 13.4 %; 200 stocks 18.3 then 16.4 %; 1500 stocks 17.6 then 11.0 %; no limit per stock 17.2 then 12.8 %; 1 % at most 21.0 then 18.8 %; 0.4 % at most 21.6 then 21.1 %; China, 150 stocks 24.3 then 20.4 %; America, 150 stocks 19.1 then 15.3 % | up to date | [upper_bound.py](latent/upper_bound.py) |

## Long tests

Run only with the agreement of the owner. A question is never closed by a quick test when a long one could answer otherwise.

| Question | Answer | State | Details |
|---|---|---|---|
| Which model forecasts links best (2014-2026)? | attention without latent layer 0.1848, VAE with 64 daily risks 0.2008, with latent layer 0.2018, linear 0.2096, PCA 0.2264, textbook VAE 0.2972 | **to run again**: failed companies added since | [risknet](risknet/INDEX.md) |
| Does its better forecast make a better balanced portfolio? | No: largest fall 25 % against 23 % for the linear model, 18.4 independent bets against 19.4. One rule of portfolio only | **to run again**: other rules of portfolio | [risknet](risknet/INDEX.md) |
| Balanced stocks over 1973-2025 against the index? | 10.3 % a year, volatility 12.5 %, Sharpe 0.51, largest fall 39 %; index 10.7, 15.5, 0.46, 51 | up to date (monthly file unchanged) | [balance](balance/INDEX.md) |
| Can returns be forecast? | Not from prices alone after costs; accounts add 1.4 % a year, probability 52 % once trials are counted | closed | [signal](signal/INDEX.md) |
| Does learning first on invented markets help? | Error 3 % lower, but these models also learned for longer | **to run again** with equal lengths | archive tag |
| How often should a model be trained again? | Quick test only: rules learned before 2010 lose little (transfer.py) | **never run** | DVT section 10 |
