# The gap with the S&P 500: results

Night of 26 to 27 December 2026. Questions and rules were written before each run: [protocol.md](protocol.md). Unless stated otherwise: the 1,000 most traded American stocks, buying only, 5 % at most per stock, two halves
renewed every 60 days, costs and failures counted. "Fall" is the largest one. Intervals are at 95 %. **2014-2026 had been looked at many times: it describes, it proves nothing.**

## In short
1. **The gap came from the size of the companies held, not from the models.** Weights by company value give back the index.
2. **Networks that start from the index and learn to lower its variance come nearest to the aim**: over a whole test, its return less about half a point, with 81 to 86 % of its volatility. The gain of Sharpe ratio is not proven over a whole test, and most of
   it was made before 2014: since then, 0.71 to 0.77 against 0.72. **Learned again every four or five years, they do better than frozen**: 10.5 % a year for 14.6 % of volatility and a fall of 45 % in 2005-2026, against 10.9, 18.9 and 55 % for the index. *It is no merit of the map*: these networks read prices and have none.
3. **Bonds and gold cut the falls by a third to a half. They do not raise the Sharpe ratio over 1954-2025**: 0.54 against 0.52. The better figures since 2006 owe much to falling rates, then to gold.
4. **Links help to hold the index with few stocks**, by little once in an account: with some 62 stocks, 2.2 to 2.3 % of distance a year, against 2.5 % with 54 stocks chosen by sectors. PCA is enough for that.

## G1. Where the gap came from (2014-2026)
| Weights | Return | Volatility | Sharpe |
|---|---|---|---|
| S&P 500 | 13.7 % | 17.1 % | 0.72 |
| By company value, 500 largest, 5 % at most | 13.6 % | 17.3 % | 0.71 |
| Same money in 1,000 stocks | 10.1 % | 19.3 % | 0.50 |
| Same risk in 1,000 stocks | 9.9 % | 17.4 % | 0.52 |

Every portfolio of the [pilot](../pilot/INDEX.md) started from one of the last two lines. [tilt.txt](tilt.txt)

## G2, G3, G5. The index less its common risks
*Computed*: variance + k x variance of the distance to the index, from the links of a model. *Learned*: a network receives the prices and the weights of the index, and gives its own; it learns the same aim (k = 2) on past quarters.

| | Return | Volatility | Sharpe | Less that of the index | Fall |
|---|---|---|---|---|---|
| **2010-2026**: S&P 500 | 14.2 % | 17.1 % | 0.78 | | 34 % |
| Computed, linear model, k = 2 | 11.8 % | 13.5 % | 0.79 | -0.10 to +0.15 | 33 % |
| **Learned before 2010**, mean of three draws | **13.7 %** | **14.6 %** | **0.85** | -0.03 to +0.20 | 33 % |
| **2005-2026**: S&P 500 | 10.9 % | 18.9 % | 0.55 | | 55 % |
| Computed, linear model, k = 2 | 9.6 % | 14.6 % | 0.58 | -0.06 to +0.14 | 44 % |
| Learned before 2005, frozen, mean of three draws | 10.5 % | 15.3 % | 0.61 | -0.03 to +0.17 | 45 % |
| **As if lived**: learned again before 2010, 2014, 2018 and 2022, mean of three draws | **10.5 %** | **14.6 %** | **0.64** | +0.01 to +0.18 | 45 % |
| **2014-2026**: S&P 500 | 13.7 % | 17.1 % | 0.72 | | 34 % |
| Learned before 2005, frozen | 11.9 % | 14.8 % | 0.71 | -0.14 to +0.12 | 34 % |
| **As if lived** | **12.0 %** | **13.5 %** | **0.77** | -0.07 to +0.17 | **27 %** |

- **Learning again pays**, as announced before the run. Since 2014 each of the three draws gains on its frozen twin (Sharpe ratio 0.76, 0.79, 0.75 against 0.67, 0.75, 0.69), with a fall of 27 % in 2020 instead of 34 % and of 17 % in 2022 (index: 34 and 25 %). This is the most honest account of
  this study: at each date the network knows only its past. *Still not proven*: the interval of the whole test leaves zero by a hair (t about 2.1), and some 170 settings were tried; since 2014 the return is 1.7 points a year below the index; what the usual factors do not explain is 0.7 % a year (t = 1.2).
  [look_walk2005.txt](look_walk2005.txt)
- **2008**: the second network had learned on 1997-2004 only. It lost 44 % from October 2007 to March 2009, against 55 %; the computation from the linear model lost 44 % as well. Both hold calmer stocks (0.73 to 0.79 of the moves of the index). *Not a blind test*:
  the aim and k = 2 came from tables that already covered 2008.
- *After 2014* the network frozen in 2005 loses 1.7 points of return a year (11.9 against 13.7 %) for a Sharpe ratio of 0.71 against 0.72.
- **G2 is refuted as it was written**: on 1998-2013 the Sharpe ratio falls steadily from 0.66 (k = 0, the least movement) to 0.34 (k = 8); no mix beats both ends. k = 2 is a choice of closeness to the index, in the light of 2014-2026 where k = 0 lags by
  6 points a year: it was not chosen on the past alone.
- *Draws*: learned before 2010, the three have a Sharpe ratio of 0.75 to 0.77 in 2014-2026 (index 0.72); learned before 2005, 0.67 to 0.75.
- *Why better than the computation*: the latter leaves the 200 largest companies (-21 points) for smaller ones, which lagged. The network stays in them, and moves from technology (-3.8 points) and industry to food and household
  goods (+4.4), energy and communication. It has not been told to: size is one of its inputs.
- *What it is not*: a proven source of return. Market, size, value, profits, investment and momentum explain all but 0.9 % a year (t = 1.1) of the first, 0.3 % (t = 0.4) of the second.
- *Settings*: a pull of 1, 2 or 4 gives 0.72, 0.75, 0.75 in 2014-2026 and 1.36, 1.21, 1.07 in 2010-2013 (one draw): a dial between calm and closeness to the index, not a lucky value. Learning three times longer changes nothing.
- *Better links instead of those of the linear model* bring next to nothing here (G3: the distance is a little lower, 4.6 to 4.7 % against 5.0 %, the volatility a little higher, the aim as a whole no better). Sharpe ratio in 2014-2026, k = 2: linear 0.68, attention 0.65, mean of the three long networks 0.71, 64 risks and weak links 0.67. Networks that only seek the least volatility have a Sharpe ratio of 0.52 to 0.62: the index as starting point is what counts. *G5, contrary to what we expected*: their smaller fall of 2020 holds in the three draws (29 to 30 % against 34 % for the index and 40 % for the same risk in each stock).

Without missing companies, by months, 1973-2025, computed with a simple model: 10.6 % a year against 10.7 %, volatility 13.0 against 15.5 %, fall 43 against 51 %; gain at equal volatility 0.6 % a year (t = 1.5), positive in the
three periods. [century.txt](century.txt), [look_index.txt](look_index.txt), [look_index2005.txt](look_index2005.txt), [look_settings.txt](look_settings.txt)

## G4, G6, G7. Stage 2: bonds and gold
"3 to 1": each asset in inverse proportion to its volatility, stocks three times more, measured each day; about 60 % stocks, 22 % long government bonds, 18 % gold.

| 2010-2026, daily | Return | Volatility | Sharpe | Less that of the index | Fall |
|---|---|---|---|---|---|
| S&P 500 | 14.2 % | 17.1 % | 0.78 | | 34 % |
| S&P 500, 3 to 1 | 11.0 % | 9.7 % | 0.97 | -0.09 to +0.47 | 23 % |
| Learned network, 6 to 1 | 12.0 % | 10.5 % | 0.99 | +0.03 to +0.41 | 21 % |
| Learned network, 3 to 1 | 10.8 % | 8.9 % | 1.03 | -0.06 to +0.56 | 18 % |
| *2006-2026*: S&P 500 | 11.2 % | 19.2 % | 0.56 | | 55 % |
| S&P 500, 3 to 1 | 10.2 % | 10.0 % | 0.84 | +0.02 to +0.50 | 23 % |
| **Network as if lived, 3 to 1** | **9.9 %** | **8.8 %** | **0.92** | +0.10 to +0.61 | **19 %** |

**These years flatter it.** Longer history, by months, with a ten-year bond, and gold from 1975 only:
| Sharpe ratio | 1954-1981, rates rise | 1982-2021, rates fall | 2022-2025, rates rise | 1954-2025 | Fall, 1954-2025 |
|---|---|---|---|---|---|
| Stocks | 0.41 | 0.60 | 0.46 | 0.52 | 50 % |
| 3 to 1 | **0.25** | 0.74 | 0.61 | 0.54 | 27 % |
| 3 to 1 without gold | 0.22 | 0.77 | 0.13 | 0.53 | 27 % |

- Stage 2 is kept for what it does in every period: a volatility almost halved, falls cut by a third (2010-2026, 2022-2025) to a half. Not for a better Sharpe ratio.
- *Against fixed shares of the same average (G4)*: better in 1996-2026 with bonds (0.66 against 0.58, +0.02 to +0.15) and in 2006-2026 with gold (0.83 against 0.71, +0.03 to +0.22); not proven since 2014 (-0.02 to +0.13); nothing over 1954-2025
  (0.54, against 0.56 for a fixed 60/25/15). It depends on the period.
- The number three is not special: from 2 to 6, the Sharpe ratio stays within 0.02 over 1954-2025.
- Inside the mix, the index less its risks computed from the linear model adds nothing to the plain index (0.85 against 0.84, 2006-2026); the learned network adds a little (1.03 against 0.97, 2010-2026).
- Reducing stocks for cash when measured risk rises brings no proven gain over a fixed mix (1937-2026: 0.55 against 0.51), and small networks do no better. [stage2.txt](stage2.txt), [robust.txt](robust.txt),
  [whole_2006.txt](whole_2006.txt), [whole_2010.txt](whole_2010.txt), [whole_century.txt](whole_century.txt)

## G8. The index with few stocks (2014-2026, volatility of the distance over the next 60 days)
| Stocks chosen, at each renewal | 20 | 50 | 100 |
|---|---|---|---|
| Largest companies | 6.2 % | 4.0 % | 2.6 % |
| Largest of each sector | 4.2 % | 2.8 % | 2.0 % |
| By the links: PCA | **3.4 %** | 2.0 % | 1.3 % |
| By the links: linear, attention (short, long), 250 risks, 64 and weak links | 3.5 to 3.6 % | 2.0 to 2.1 % | 1.3 % |

A map is worth more than sectors here (t = 18), whichever model draws it. The table is the distance of one basket. *In an account*, two halves renewed in turn hold about 62 stocks for "50", at 2.2 to 2.3 % from the index, against 2.5 % by sectors (54 stocks); for "100" the lead vanishes. Return and Sharpe ratio are close to those of the
index, a little below for nearly all. [few.txt](few.txt)

## G9. A second market
China moves with the S&P 500 at 0.23 only (weeks). Three parts of risk in America and one in China, 2008-2026: 11.4 % a year, volatility 16.0 %, Sharpe ratio 0.67, fall 36 %, against 11.2 %, 19.7 %, 0.57 and 52 % (interval of the
difference: -0.07 to +0.26). Since 2014: 0.71 against 0.72, with 15.0 % of volatility. *Limit*: few dead Chinese companies in the file, so its return is flattered, above all before 2014. [china.txt](china.txt)

## G10. X-ray: which latent risks does the index carry?
Map of 60 risks from the network with 64 risks and weak links, 2010-2026 ([xray.txt](xray.txt)). No expectation was written before: it describes, no portfolio was chosen from it.
| Share of the variance forecast | Index, 2010-2026 | Index, 2024-2026 | Learned network, 2010-2026 |
|---|---|---|---|
| Market | 95 % | 88 to 91 % | 91 % |
| 60 latent risks | 4 % | 8 to 11 % | 8 % |
| Risks that weigh | 11 | 6 to 8 | 11 |

- **This is why an even map does not protect.** Removing every latent risk of the index, were it free, would lower its volatility by about 2 % of itself over the period, 4 % today.
- **The share doubled in 2024** (4.7 % in 2023, 10.6 % in 2024, 7.9 % in 2026): makers of machines for chips, then the group Amazon, Meta, Alphabet, are now its two heaviest latent risks.
- *Does the map tell the truth here?* Taken together, yes: its sixty risks follow 65 % of what the index does beyond the market over the next 60 days, 8 % once the names of the stocks are exchanged. For each risk taken alone, hardly: the five heaviest follow 31 %, but 27 % with axes turned at
  random. The space is real; its axes are one way among others to read it.
- *"Market"* is the common movement of the 1,000 stocks as the model sees it; the shares depend on that definition.
- *The learned network does not remove latent risks, it removes market*: it holds calmer stocks, and carries twice as much latent risk in proportion. Its aim, the least total variance, tells it to: the market is where the variance is.

## G11. A simple rival: buying the calm stocks
| | Return | Volatility | Sharpe | Less that of the index | Fall |
|---|---|---|---|---|---|
| **Same account, after costs, 2006-2026, daily**: S&P 500 | 11.2 % | 19.2 % | 0.56 | | 55 % |
| Network as if lived | **10.8 %** | 14.8 % | **0.65** | +0.01 to +0.18 | 45 % |
| Calmest fifth of the 1,000 stocks over 60 days, by value | 9.5 % | 15.0 % | 0.56 | -0.16 to +0.17 | 43 % |
| Two calmest fifths | 10.2 % | 16.4 % | 0.57 | -0.09 to +0.11 | 47 % |
| **On paper, no costs, by months, 2005-2026**: S&P 500 | 10.8 % | 14.8 % | 0.65 | | 51 % |
| Network as if lived (after costs) | 10.5 % | 11.5 % | 0.77 | +0.02 to +0.23 | 40 % |
| Calmest fifth (K. French, all stocks, renewed each month) | 11.0 % | 12.0 % | 0.78 | -0.05 to +0.29 | 36 % |
| **On paper, 1963-2026**: American market | 10.8 % | 15.4 % | 0.46 | | 50 % |
| Calmest fifth | 11.3 % | 12.1 % | 0.58 | +0.01 to +0.24 | 42 % |

- **On paper the calm stocks do as well as the network; in the same account, they do not.** The paper version renews each month, pays nothing and has no limit of 5 %. Neither the limit (0.54 with or without) nor the costs (0.08 % a year) explain the gap: what is left is the slower renewal, or the choice among the 1,000 most traded stocks, some without a known value. Nor do we know whether the lead of the network in the account (0.65 against 0.56) is beyond luck.
- **The effect is old and known**: over 63 years the calm stocks gave the return of the market with a fifth less volatility. It fails when rates rise (1963-1981: 0.13 against 0.16). It gives the network a reason other than luck, and makes it less original.
- The expectation written before (same Sharpe ratio, larger distance) holds on paper: 6.2 % of distance a year against 4.7 % for the network. [calm.txt](calm.txt), [whole_2006.txt](whole_2006.txt)

## Limits
- Company values are missing for 8 to 21 % of the stocks at the dates sampled: they get no weight wherever stocks are weighted by value.
- Some 170 settings were tried in this study alone. No difference of Sharpe ratio with the index would survive a correction for that number.
- Most companies that died before 2014 are missing from the daily file; weights by value are little touched (7.4 % against 7.0 % for the index in 2005-2013), equal weights more.
- Fees of an adviser, taxes and the currency of the owner are not counted.
