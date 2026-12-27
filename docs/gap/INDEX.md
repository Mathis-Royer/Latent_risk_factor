# The gap with the S&P 500: results

26 and 27 December 2026. Questions and rules were written before each run, except for G28, which describes: [protocol.md](protocol.md). Unless stated otherwise: the 1,000 most traded American stocks, buying only, 5 % at most per stock, two halves
renewed every 60 days, costs and failures counted. "Fall" is the largest one. Intervals are at 95 %. **2014-2026 had been looked at many times: it describes, it proves nothing.**

## In short
1. **The gap came from the size of the companies held, not from the models.** Weights by company value give back the index.
2. **Networks that start from the index and learn to lower its variance come nearest to the aim**: over a whole test, its return less about half a point, with 81 to 86 % of its volatility. The gain of Sharpe ratio is not proven over a whole test, and most of
   it was made before 2014: since then, 0.71 to 0.77 against 0.72. **Learned again every four or five years, they do better than frozen**: 10.5 % a year for 14.6 % of volatility and a fall of 45 % in 2005-2026, against 10.9, 18.9 and 55 % for the index. *It is no merit of the map*: these networks read prices and have none.
3. **Bonds and gold cut the falls by a third to a half. They do not raise the Sharpe ratio over 1954-2025**: 0.54 against 0.52. The better figures since 2006 owe much to falling rates, then to gold.
4. **Links help to hold the index with few stocks**, by little once in an account: with some 62 stocks, 2.2 to 2.3 % of distance a year, against 2.5 % with 54 stocks chosen by sectors. PCA is enough for that.
5. **Neither puts, nor calls sold, nor a trend rule beat simply holding fewer stocks** (1986-2026, real prices of options).
6. **The complete aim (small total risk, equal shares, market counted) gives a steadier result than the index**: at equal volatility, 5 points less lost in quarters when stocks fall (2010-2026), for 3 points of return a year less. Two thirds come from the small total risk; the share due to balance itself appears since 2014 only and is not proven.
7. **The volatility of each stock limits a portfolio more than the links**, 1.5 to 2 times (G28; the two ceilings are not strictly comparable), and a simple weighted sum of past variances forecasts it as well as a network (G29).
8. **At an equal share of the market, asking for more evenness between latent risks changes nothing measurable** (G30). Lowering the share of the market made falls smaller since 2014, hardly in 2005-2013.
9. **With bonds and gold beside, stocks chosen by the balanced formula do no better than the index** over 2006-2026 and 2010-2026 (G31): better before 2014, worse since, except in 2022, a year that stands alone since 1968 (G32). The network that starts from the index is the best holding of stocks in every mix, not proven since 2010.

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

## G12. Protections against the market
Real indices of the Cboe, dividends included, 1986-2026; "gap": points a year above stocks and Treasury bills held in fixed shares at the same volatility.
| | Return | Volatility | Sharpe | Largest fall | Gap (t) | 2007-09 | 2020 | 2022 |
|---|---|---|---|---|---|---|---|---|
| *1986-2026*: American stocks | 11.0 % | 18.1 % | 0.50 | 55 % | | -55 % | -34 % | -25 % |
| 65 % stocks, 35 % bills | 8.7 % | 11.8 % | 0.51 | 38 % | +0.1 | -38 % | -23 % | -17 % |
| Put bought each month, 5 % under the price | 7.9 % | 13.5 % | 0.41 | 42 % | -1.2 (-1.4) | -42 % | -12 % | -22 % |
| Fewer stocks when measured risk is high | 9.4 % | 11.8 % | 0.56 | 32 % | +0.7 (+1.4) | -29 % | -19 % | -18 % |
| Trend of 200 days (forbidden by the charter) | 8.6 % | 11.7 % | 0.50 | 30 % | 0.0 | -13 % | -19 % | -13 % |
| *Since September 2008*: American stocks | 12.4 % | 20.0 % | 0.61 | 46 % | | | -34 % | -25 % |
| Put paid by a call sold | 6.8 % | 12.8 % | 0.47 | 25 % | -1.9 (-1.3) | | -15 % | -17 % |
| Call sold each month | 6.5 % | 14.4 % | 0.41 | 37 % | -2.9 (-2.1) | | -30 % | -17 % |

- **No usual protection beats holding fewer stocks, with t above 2, as expected.** A bought put works in a crash of a few weeks (2020) and hardly in a fall of a year (2022, 2007-2009): it is bought again each month at a lower price.
- Selling options is the worst: it gives away the rises and keeps the falls. The best line, fewer stocks when measured risk is high, is not proven either. Refusing the trend rule costs nothing visible over 40 years.
- *Limits*: one maturity and one distance for the puts; no tax; the indices pay no cost of trading. [shield.txt](shield.txt)

## G13. Several classes of assets: does a model keep them even?
- **The rule 3 to 1** (stocks, long government bonds, gold, 2006-2026): stocks 56 % on average, 44 to 65 % nine days in ten; bonds 18 to 35 %, gold 10 to 28 %. It follows agitation (link of the share of stocks with their volatility: -0.80), never an opinion.
- **Networks that learn the shares** lurch from 0 to 100 % of stocks: none in 2004-2007, 99 % in 2009. They were taught on one or two crises and believe in them. Another reason to keep a rule.
- **The network of stage 1 reading 400 stocks and 12 to 61 funds** (2008-2026, it never saw a bond). Asked for the least movement, it puts 68 % in bonds, 20 % in currencies, 8 % in stocks: nothing asks it for return, so it hides in what does not move. Asked for the most even mix
  of *risk*, it is steady: stocks 41 to 60 % of the risk, bonds 20 %, gold and raw materials 20 %, currencies 12 %. One real shift: **the share of risk given to bonds went from 23 to 28 % in 2008-2013 to 6 to 12 % since 2023**, once bonds had stopped offsetting stocks (2022); the slide had begun before. It read that in prices alone.
- *Limit*: the number of funds of each class weighs on these shares; 5 % at most in each asset. [classes_shares.txt](classes_shares.txt), [classes_map.txt](classes_map.txt)

## G14. Holding tomorrow's giants while they are small
All American shares that can be bought, dead ones included, 48 starts from 1968 to 2015, ten years after:
| | Mean, market = 1 | Median | Beat the market | Worse than bills | Lose 80 % | Multiply by ten |
|---|---|---|---|---|---|---|
| Smallest fifth | 1.14 | 0.80 | 29 % | 43 % | 12 % | 6 % |
| Middle fifth | 1.15 | 0.99 | 36 % | 33 % | 10 % | 5 % |
| Largest fifth | 1.08 | 0.95 | 41 % | 27 % | 4 % | 3 % |

- **Giants are not born from the smallest.** Of the 20 largest companies, 92 % were already in the largest tenth ten years before, 74 % twenty years before, 7 % and 24 % were not listed, none was in the smallest half.
- **What pays is never selling, not betting on size.** Small companies renewed each year: 9.5 % a year in 1978-2025 after 1 % per trade; the same never sold for ten years: 12.4 %; largest tenth never sold: 12.7 %; market: 12.3 %. Small ones that rise do no better (9.8 and 11.8 %).
- For the smallest fifth, the best 2 % make 18 % of the final money; without them the mean falls from 1.14 to 0.95. Such a bet needs hundreds of lines, which is what an index does. *Limit*: costs of small companies are a guess. [small.txt](small.txt)

## G15. More of the index, and the limit of 5 %
| 2014-2026, after costs | Return | Volatility | Sharpe | Fall | Distance | Stocks |
|---|---|---|---|---|---|---|
| S&P 500 | 13.7 % | 17.1 % | 0.72 | 34 % | | |
| Network as if lived | 12.0 % | 13.5 % | 0.77 | 27 % | 4.8 % | 367 |
| A quarter of index beside it | 12.4 % | 14.4 % | 0.75 | 29 % | 3.7 % | 513 |
| Half | 12.8 % | 15.3 % | 0.74 | 31 % | 2.6 % | 538 |
| Three quarters | 13.2 % | 16.3 % | 0.73 | 32 % | 1.7 % | 538 |

- **It is a dial, not a gain**: more stocks and a return nearer to the index, for the volatility of the index. The middle never beats both ends, in either half of 2005-2026.
- *Future winners are not lost*: the network held 26 % in the 20 companies that brought most to the index in 2005-2013 (index 25 %), 23 % in those of 2014-2026 (index 29 %). The computed portfolio held 19 and 17 %.
- **The limit of 5 % changes nothing** in the computed portfolios (Sharpe ratio within 0.02). Not tested inside the network, which was taught with it. [more.txt](more.txt)

## G16. Once the market is taken out
Lists of stocks drawn at random among the 500 most traded, 2010-2026, 35 dates, eight lists; volatility of what is left without the market, against the same risk in each stock:
| Weights | 30 stocks | 100 | 300 |
|---|---|---|---|
| Least risk outside the market: PCA | -3.4 % | -1.5 % | -0.3 % |
| Linear model | **-5.3 %** | -3.5 % | -0.8 % |
| 64 risks and weak links | **-5.1 %** | **-3.6 %** | -1.2 % |
| Names of the stocks exchanged | +4.5 % | +3.2 % | +0.9 % |
| Same weight for each of 30 risks: 64 risks and weak links | | **+19 %** | |

- **The map is useful outside the market, but little, and less and less as stocks are added** (we expected a quarter). Many stocks held evenly have nearly no latent risk without any map.
- **Evenness alone, without any care for the total, increases the risk outside the market by a sixth.** This is only half of the owner's aim, which also asks for a small total risk and counts the market: the whole aim is tested in G19, and this line says nothing against it.
- The best network does no better than the linear model here. A first version of this test was void (see the script). [outside.txt](outside.txt)

## G17. How often should the network learn again?
Network that starts from the index, three draws averaged, same number of steps a year for all rhythms from yearly to monthly, 1,000 most traded American stocks, after costs, 2005-2026:
| Learned again | Return | Volatility | Sharpe | Less that of every four years, 95 % | Fall | Sharpe since 2014 |
|---|---|---|---|---|---|---|
| Never | 10.4 % | 15.3 % | 0.61 | -0.08 to +0.03 | 45 % | 0.71 |
| **Every four or five years, in full** | 10.5 % | 14.6 % | 0.63 | | 45 % | 0.76 |
| Every year | 10.4 % | 14.7 % | 0.63 | -0.03 to +0.01 | 45 % | 0.76 |
| Every half year, quarter, month | 10.2 to 10.3 % | 14.6 to 14.7 % | 0.62 | -0.04 to +0.02 | 45 % | 0.75 to 0.77 |

**Learning more often than every four years brings nothing**, as expected: a quarter more is one example added to a hundred. S&P 500 on the same years: 10.9 %, 18.9 %, 0.55, 55 %. [often.txt](often.txt)

## G18. Memory by resemblance
[resemblance.py](../latent/resemblance.py), reported in the [DVT](../DVT.md), section 2.

## G19. The complete aim of the owner: equal shares of risk and a small total risk, market included
The founding text asks for two things at once. The earlier tests of evenness kept only the first, and left the market apart: they had not tested the owner's idea. Here: least *log(variance) - a x entropy of the shares*, 500 most traded American stocks of the day, usual accounts after costs, map of the network with 64 risks and weak links.
| 2010-2026 | Return | Volatility | Sharpe | Fall | Worst year | 6 quarters when stocks lose 5 % | 32 when they gain 5 % | Others | Bets | Market, % of the 31 risks balanced, when built |
|---|---|---|---|---|---|---|---|---|---|---|
| S&P 500 | 14.2 % | 17.1 % | 0.78 | 34 % | -18 % | -7.5 | +4.9 | +0.6 | | |
| Balanced, market apart | 11.4 % | 15.8 % | 0.67 | 37 % | -9 % | -7.4 | +4.4 | +0.5 | 1 | 98 % |
| Least movement (a = 0) | 9.3 % | 12.2 % | 0.67 | 34 % | -5 % | -3.7 | +3.2 | +1.1 | 3 | 70 % |
| **Balanced, market among the risks** (a = 1) | **11.0 %** | **12.7 %** | **0.77** | 30 % | **-3 %** | **-2.1** | +3.1 | +1.5 | **6** | **48 %** |
| The same, axes turned at random (first of 3 draws) | 10.1 % | 13.7 % | 0.67 | 34 % | -5 % | -1.4 | +2.5 | +1.4 | 12 | 35 % |
| The same, latent risks of other stocks (first of 3 draws) | 9.7 % | 13.3 % | 0.65 | 34 % | -4 % | -3.3 | +3.0 | +1.1 | 6 | 54 % |
| Network that starts from the index | 12.9 % | 13.4 % | 0.86 | 27 % | -13 % | -7.0 | +5.0 | +0.8 | | |
| *With bonds and gold, 3 to 1*: S&P 500 | 11.0 % | 9.7 % | 0.97 | 23 % | -16 % | -3.6 | +4.9 | +1.0 | | |
| Least movement | 8.2 % | 8.5 % | 0.80 | 19 % | -6 % | +0.4 | +2.9 | +1.4 | | |
| **Balanced, market among the risks** | 9.0 % | 9.0 % | 0.84 | **17 %** | **-7 %** | **+1.4** | **+2.6** | **+1.7** | | |
| Network that starts from the index | 10.4 % | 8.4 % | 1.05 | 18 % | -13 % | -2.9 | +4.9 | +1.2 | | |

*The three columns of quarters: mean gain above bills in points, every portfolio brought to 10 % of volatility.*
**What the balance adds** (2010-2026, network links; intervals by blocks of a quarter, against the mean of the draws):
| Balance (a = 1) less... | Sharpe | 95 % | Quarters when stocks lose 5 % (t) |
|---|---|---|---|
| S&P 500 | -0.01 | -0.39 to +0.40 | **+5.5 (2.7)** |
| Least movement | +0.10 | -0.11 to +0.26 | +1.7 (1.1) |
| Latent risks of other stocks | **+0.18** | -0.02 to +0.34 | +1.7 (1.6) |
| Axes turned at random | +0.13 | -0.05 to +0.28 | -0.4 (-0.6) |

- **The result depends less on the state of the market than the index does**: 42 % of its variance is shared with the index, against 59 % for least movement and 96 % for the network that starts from the index. The price: 3 points of return a year.
- **First comes the small total risk**: 3.8 of the 5.4 points saved in falls come without any balance. A gain in all three kinds of quarters with bonds and gold is common to every low-risk variant.
- **Balance adds a little, since 2014 only.** In 2005-2013 (linear links, 8 quarters of loss, 2008 among them) it does no better than least movement: -3.6 against -3.2, Sharpe ratio 0.47 against 0.54.
- **The market must be among the risks**: apart, 98 % of the risk balanced is the market, and nothing changes from the index.
- **The map counts, at the edge of proof**: given the latent risks of other stocks, the same rule loses 0.18 of Sharpe ratio. The choice of axes counts less. With the links of the linear model, the same exchange costs only 0.03: this is the first portfolio where the map of the network seems to be worth more than a simple one, on different periods.
- *Mixed assets* ([balance.txt](balance.txt), 2008-2026; the network had learned until 2010, so that 2008-2009 flatters it): **failure**. The protocol expected the Sharpe ratio of 3 to 1 (0.70); balance gives 0.0 at a = 1 as at a = 3, for 7 and 10 bets, and a loss of 5 and 4 % in 2022 against 8 % at a = 0. At a = 3 the money goes to bonds (56 %), currencies (20 %), raw materials
  (12 %) and stocks (12 %). The cause is the small total risk, which fills the portfolio with quiet assets that paid little (a = 0: 76 % of bonds, 0.09). **Between classes, balance by class (3 to 1); inside stocks, by latent risks.**
- *Limits*: six quarters of loss since 2010, years already looked at many times; values of a tried on stocks: 0, 0.3, 1; on mixed assets also 0.1, 3 and evenness alone, much worse. Trades three times the capital a year, against 2.1. [balance_stocks.txt](balance_stocks.txt)

## G20. How large were the giants when they were listed?
Objection of the owner: giants are necessarily small when listed. Of the 46 companies that entered from 1966 and reached the 20 largest, **54 % were already in the largest tenth when their value is first known**, about nine months after their first return; 41 % between the middle and that tenth; 4 % below the middle (median rank: 93 in 100).
Among those with fifteen years at least to grow: of 9,638 companies that entered below the middle, 2 became giants (0.02 %); of 481 in the largest tenth, 22 (4.6 %). **The owner is right on one point**: nearly half were outside the largest tenth. But almost none was small among listed companies: that phase was mostly spent in private hands.
*Limits*: a first year of rise may flatter the rank; mergers and spin-offs count as new companies; left out: companies present before 1966, the 2,585 that enter at once at the end of 1972, and those whose value is known more than a year late. A first count (63 %, 48 companies) took late values for listings: it is replaced. [small.txt](small.txt)

## G21. Strong sleeping risks
200 lists of 40 stocks, 97 dates, 2003-2025. Past quarters are replayed on the list through what its stocks look like today; does the worst replay announce the worst 63 days of the next year, beyond the market?
| | Rank link | Once the forecast volatility is known |
|---|---|---|
| Forecast volatility (links of today) | +0.43 | |
| Worst replay, two years | +0.37 | +0.06 (t = 2.6) |
| Worst replay, all the past | +0.38 | **+0.09 (t = 4.2)** |
| The same without its five strongest episodes | +0.39 | +0.08 (t = 3.9) |

**Replaying past quarters on the portfolio of today adds a little to the forecast of its worst loss. That long memory or strong episodes are the reason is not shown**: the lead over two years is +0.03 (t = 1.2), that of the five strongest episodes +0.01 (t = 1.0). The idea of the owner, that strong sleeping risks deserve a longer memory, is neither supported nor refuted here. It is put to a direct
test in training (G22): perhaps better in the fall of 2020, not in 2022, worse overall ([campaign](../campaign/INDEX.md)). [stress.txt](stress.txt)

## G23. More stocks in the balanced portfolio
Remark of the owner: rather the risk of the market than too few stocks. The rule of G19 (a = 1) with a lower limit per stock; network links, 2010-2026, 500 most traded American stocks of the day, after costs:
| At most per stock | Held | That count | Volatility of the companies themselves, a year | Return | Volatility | Sharpe | 6 quarters of loss | Variance shared with the index | Trades a year |
|---|---|---|---|---|---|---|---|---|---|
| 5 % | 66 | 20 | 3.0 % | 11.0 % | 12.7 % | 0.77 | -2.1 | 42 % | 3.2 |
| **2 %** | **91** | **52** | **1.9 %** | **11.2 %** | **12.9 %** | **0.77** | **-3.5** | **52 %** | **2.2** |
| 1 % | 121 | 98 | 1.5 % | 10.8 % | 13.2 % | 0.73 | -4.6 | 61 % | 1.7 |
| 0.5 % | 209 | 191 | 1.2 % | 11.2 % | 14.1 % | 0.72 | -5.8 | 78 % | 1.5 |
| Network that starts from the index | 362 | 55 | 2.3 % | 12.9 % | 13.4 % | 0.86 | -7.0 | 96 % | 2.1 |

*That count*: 1 / sum of squared weights. Quarters: mean gain above bills in points, at 10 % of volatility; the index -7.5.
- **The owner is right about 5 %**: 66 stocks are only 20 that count. At 2 % the risk of the companies falls by a third, trades by a third, the worst case of one company from about 6 to 2 % of the money, and return and Sharpe ratio do not move. The price is 1.4 points more lost in falls.
- **Beyond, more stocks are not more bets.** From 52 to 191 that count, the risk of the companies falls by 0.7 point only, while the losses in falls come back near those of the index.
- *The rule written before is not met*: it asked for two points better than the index in falls in both periods. In 2005-2013 (linear links) no limit does it, not even 5 % (-3.6 against -4.7). **2 % is thus a choice of prudence, not a proven result.**
- *Limits*: four limits tried on years already seen; the risk of the companies is the one forecast when built, and the file lacks most companies that died before 2014, which flatters short lists. [many.txt](many.txt)

## G24. A risk shared by two companies, another by ten
Question of the owner: does balance put as much risk on two companies as on ten? And should each stock have its own weight? 500 most traded American stocks of the day, after costs; network links 2010-2026, linear links 2005-2026.
| Network links, 2010-2026 | Held | That count | Ten largest | Money at the limit | Companies that carry each risk held | Volatility of the companies | Sharpe | 6 quarters of loss | Trades a year |
|---|---|---|---|---|---|---|---|---|---|
| No limit | 47 | 7 | 94 % | - | 5 | 4.7 % | 0.54 | -2.5 | 4.1 |
| Each company counted as one more risk | 32 | 7 | 99 % | - | 5 | 5.0 % | 0.53 | -3.1 | 4.3 |
| At most 5 % | 65 | 22 | 50 % | 79 % | 13 | 2.8 % | 0.78 | -2.6 | 3.0 |
| At most 2 % | 91 | 52 | 20 % | **94 %** | 28 | 1.9 % | 0.77 | -3.5 | 2.2 |
| At most 2 %, room by the number of companies | 91 | 52 | 20 % | 93 % | 28 | 1.9 % | 0.76 | -3.1 | 2.3 |
| **Price 0.5 on the risk of the companies** | **136** | **70** | **26 %** | none | **47** | **1.5 %** | **0.75** | **-3.5** | **1.9** |
| Price 1 | 223 | 115 | 17 % | none | 78 | 1.1 % | 0.72 | -4.4 | 1.5 |

- **The fear is founded.** Risks are of very different width: 9 companies that count in the narrowest fifth, 91 in the broadest. Balance alone puts nearly all the money in ten companies: each risk is held through five, and the Sharpe ratio falls from 0.77 to 0.54 (interval of the difference: -0.49 to -0.02).
- **Narrow risks are not false**: over the next 60 days they keep 82 % of the size announced, the broadest 67 % (network). They must be held, but through more companies. A narrow risk is also carried a little by many other stocks: at 2 %, each of the six narrowest is held through 25.
- **A flat limit hides a fault: it sets the weights, not the model.** At 2 %, 94 % of the money sits at the limit: some fifty equal lines. This corrects G23.
- **Better: a price on the risk of the companies** (least *log variance - entropy + 0.5 x log of the sum of squared own risks*). Each stock has its own weight, calm and useful stocks more, and more stocks are held. With the linear links: 112 held, Sharpe ratio 0.55 against 0.53, quarters of loss -3.1 against -3.5.
- *Refuted*: counting each company as one more risk, my first idea, spreads nothing: among 531 risks, that of a company is too small to weigh. Giving room by the number of companies changes nothing measurable.
- *The rule written before is missed by 0.02 of Sharpe ratio* with the network links (interval -0.09 to +0.05: a tie). The price is kept for its meaning, not for a proven gain; the limit of 5 % of the charter stays above it. *Limits*: three prices tried; *fault found*: in G19 and G23 the limit of 5 % was met only to about 6 % (the clipping stopped too early); here it is exact, and the results move by 0.01 to 0.02 of Sharpe ratio. [breadth.txt](breadth.txt)

## G25. More stocks when they rise, fewer when they fall, without delay?
American stocks and Treasury bills, daily, 1937-2026, 16 falls beyond 20 %.
| Out from each peak to each trough, known in advance, but late by... | Return | Sharpe |
|---|---|---|
| 0 day | 19.2 % | 1.23 |
| 5 days | 17.1 % | 1.11 |
| 21 days | 14.9 % | 0.94 |
| 63 days | 12.8 % | 0.77 |
| Never out | 10.4 % | 0.51 |

| Rule that reads agitation only (1937-2026) | Stocks held | Share of falls suffered | Share of the 63 days after the trough caught | Sharpe | Less that of fixed shares, 95 % |
|---|---|---|---|---|---|
| Fixed shares | 86 % | 86 % | 85 % | | |
| Usual (half-lives of 10, 42 and 252 days) | 86 % | 70 % | 49 % | 0.55 | -0.02 to +0.11 |
| Fast (5 days) | 84 % | 64 % | 43 % | 0.54 | -0.06 to +0.10 |
| Fast to come back | 86 % | 70 % | 50 % | 0.53 | -0.05 to +0.08 |
| **Usual, never under 50 % of stocks** | 86 % | 72 % | 57 % | 0.55 | -0.02 to +0.09 |
| VIX (1992-2026; usual rule on the same years: 59 %, 42 %, 0.58) | 87 % | 71 % | 49 % | 0.51 | -0.11 to +0.08 |

- **The delay feared by the owner is real, and it is the price of any rule that waits for a sign.** The usual rule avoids 16 points of the falls and misses 36 points of the rebounds. Reading faster avoids more and misses more.
- **Best and worst days are neighbours**: 67 % of the 100 best days are less than a month from one of the 100 worst, 96 % come while stocks are more than 10 % under their peak. Without the 100 best days, 4.9 % a year instead of 10.4; without the 100 worst, 17.1.
- **Expected and refuted**: coming back fast does not help, neither does the VIX. *Expected and seen*: a few weeks late lose half of the gain of a clairvoyant.
- **No rule replaces the present one** (no interval above zero). A floor of 50 % costs nothing and catches a little more of the rebounds: a choice of prudence. What works without any forecast is to keep fixed shares of risk among classes: when stocks fall more than the rest, bringing the shares back buys them low.
- *Limits*: one market; 16 falls; peaks and troughs are named afterwards; bills only, no bonds or gold here. [timing.txt](timing.txt)

## G26. A curiosity: sell each rise, buy each fall
500 most traded American stocks, chosen again each year, 1998-2026; money out of a stock is in Treasury bills.
| | Time in stocks | Return, free | At 0.05 % per trade | Sharpe, at 0.05 % | 100 dollars become, at 0.05 % |
|---|---|---|---|---|---|
| **Held** | 100 % | **9.9 %** | **9.9 %** | 0.45 | **1,526** |
| Sold after each day of rise, bought after each day of fall | 49 % | 8.8 % | 2.0 % | 0.06 | 180 |
| Sold after +5 %, bought after -5 % | 43 % | 9.0 % | 8.2 % | 0.51 | 971 |
| Sold after +10 %, bought after -10 % | 46 % | 8.0 % | 7.7 % | 0.47 | 849 |
| Sold after +20 %, bought after -20 % | 63 % | 6.9 % | 6.7 % | 0.37 | 662 |
| Half stock, half bills, brought back each day | 50 % | 6.8 % | 6.7 % | 0.46 | 652 |
| The opposite: bought after a rise, sold after a fall | 51 % | 5.5 % | -0.9 % | -0.21 | 77 |

- **No rule earns more than holding.** The 5 % of stocks that rose most gained 119 % in the year when held, 43 % when sold at each +5 %: the great winners are sold too early.
- **Yet something is there**: prices take back part of their moves. Out half of the time, "+5 / -5 %" earns 8.2 % where a fixed share of 43 % would earn 5.5 %; the opposite rule earns less than its fixed share. For the risk taken it was better in 1998-2012 (0.48 against 0.34), worse since 2013 (0.56 against 0.61).
- *Limits*: the best of six rules on years already seen; companies that died are mostly missing before 2013, and buying what falls is what they would have hurt most; no tax, though each sale is taxed; closing prices exaggerate daily returns to the mean. A curiosity: the charter forbids selling on the price alone. [zigzag.txt](zigzag.txt)

## G27. One network for the risks and the weights
500 most traded American stocks, learned before 2010, 2010-2026, after costs, three draws averaged ([one.txt](one.txt)):
| | Return | Volatility | Sharpe | Three draws | 6 quarters of loss | Stocks held | That count | Variance shared with the index | Surprise of links, x 1,000 |
|---|---|---|---|---|---|---|---|---|---|
| S&P 500 | 14.2 % | 17.1 % | 0.78 | | -7.5 | | | | |
| **Two pieces: map, then formula** | 10.5 % | 13.1 % | 0.71 | 0.75, 0.69, 0.69 | **-3.1** | 146 | 69 | 54 % | 148 to 155 |
| One network, free | 10.8 % | 13.0 % | 0.74 | 0.74, 0.75, 0.73 | -4.4 | 253 | 106 | 65 % | 137 to 139 |
| One network, held near the index | 12.3 % | 15.5 % | 0.73 | 0.71, 0.73, 0.74 | -7.3 | 469 | 263 | 91 % | 140 to 142 |
| Control: two pieces, links taught again | 10.7 % | 13.2 % | 0.72 | 0.74, 0.73, 0.70 | -3.4 | 153 | 70 | 54 % | 137 to 139 |
| Network that starts from the index (G5) | 13.7 % | 14.6 % | 0.85 | | -7.1 | 365 | 71 | 96 % | |

- **The two pieces stay, by the rule written before**: the single network loses more in falls (-4.4 against -3.1) and its Sharpe ratio is not higher in all three draws. Difference: -0.06 to +0.12.
- It spreads the money better by itself (253 stocks instead of 146) and its draws agree more; it reached nearly what the formula computes, no more.
- **Its better links owe nothing to the portfolio.** The control, the same 1,000 steps without any portfolio in the loss, gives the same links (138 against 137). What counts is 1,000 more steps on the 500 stocks that are judged. *Useful*: teach the map again on the stocks to be held.
- **Better links, same portfolio, once more**: an error lower by a tenth moves the Sharpe ratio by 0.01.
- *Limits*: draw 0 of the map was trained on the laptop, the others on Modal; six quarters of loss; years already seen many times.

## G28. What limits the portfolio: links or volatilities?
70 dates, January 2010 to July 2026, 500 most traded American stocks, 63 days ahead, no costs. The risk of two stocks held together is *correlation x volatility of one x volatility of the other*: the network forecasts the first factor, and the past year stood for the two others. Each is replaced in turn, all else equal ([room.txt](room.txt)):
| Links | Volatility of each stock | Least moving portfolio, against today's choice | Formula of G24, against the same |
|---|---|---|---|
| Network | Past year (*today*) | 10.4 % a year | 11.4 % a year |
| PCA | Past year | +2.3 % (t = 2.9) | -0.7 % |
| Linear model | Past year | +0.3 % | -0.9 % |
| Network | **Fitted on past variances** | **-4.3 %** (t = -6.5) | -1.4 % (t = -3.3) |
| Linear model | Fitted on past variances | -4.1 % | -2.9 % |
| Read in the future | Past year | -10.4 % | -9.4 % |
| Network | **Read in the future** | **-19.8 %** | **-13.8 %** |
| Read in the future | Read in the future | -24.4 % | -24.3 % |

- **Correlation alone is not enough, and volatility is where there is most to gain**: known perfectly, it would be worth 1.5 times (formula) to twice (least moving) perfect links. A better volatility, which needs no training, brings more than the whole step from the linear model to the network.
- **For the volatility of a portfolio, the links of the network are worth those of the linear model** (0.3 % apart, or the other way round with the formula). Its lead on the map does not reach the portfolio.
- *Limits*: a ceiling is not a forecast. The perfect volatility is that of the 63 days judged, the perfect links those of 252 days: the two ceilings are not strictly comparable, and both hold luck. The literature agrees on the direction: volatilities bring 65 to 78 % of the gain of a covariance forecast ([Capera Romero, Opschoor, 2024](https://papers.tinbergen.nl/24059.pdf)).

## G29. Who forecasts the volatility of a stock best?
Learned before 2010, judged on the same 70 dates; volatility of the least moving portfolio, same links ([volatility.txt](volatility.txt)):
| | Portfolio | Against the weighted past |
|---|---|---|
| Past year (used until now) | 10.42 % | +4.4 % (t = 6.5) |
| **Weighted sum of past variances, from days to years** | **9.97 %** | - |
| + 22 descriptions of each stock | | -0.6 % (t = -1.7) |
| + the twenty nearest stocks | | +1.0 % |
| + both | | +0.3 % |
| Small network on all of it, three draws | | +0.5 to +1.0 % |

**Kept: the weighted sum.** *Against it*: its level is less exact than that of the past year (surprise of 0.340 against 0.320); it ranks the stocks better (error of 0.236 against 0.255), and only ranks and gaps between stocks change the weights. A network forecasts each stock hardly better (error of 0.229 against 0.236) and the portfolio no better. No deep learning is needed here.

## G30. Evenness, or simply less market?
Same accounts as G24, after costs. The last rule does not ask for evenness: it only brings the share of the market to that of the formula ([budget.txt](budget.txt)).
| | Sharpe, 2005-2026, linear links | 13 quarters of loss | Sharpe, 2010-2026, network links | 6 quarters of loss | Market among the risks | Stocks that count |
|---|---|---|---|---|---|---|
| S&P 500 | 0.55 | -5.3 | 0.78 | -7.5 | | |
| Formula, volatility of the past year | 0.54 | -3.2 | 0.74 | -3.4 | 74 %, 63 % | 54, 68 |
| **Formula, new volatility** | 0.56 | -3.4 | 0.76 | -3.5 | 74 %, 64 % | 55, 69 |
| Neither evenness nor budget | 0.56 | -4.6 | 0.72 | -6.0 | 93 %, 90 % | 158, 174 |
| **Evenness not asked, budget of market** | 0.54 | -3.5 | 0.76 | -3.1 | 75 %, 64 % | 64, 74 |

- **At an equal share of the market, more evenness changes nothing measurable.** The two rules cannot be told apart (difference of Sharpe ratio: -0.07 to +0.02, then -0.07 to +0.09), in any part of the period.
- *What this does not say*: that evenness is useless. Once its share of market is fixed, a portfolio of small risk is already fairly even: 3.6 risks count without asking, 4.1 when asked (2.4 and 2.8 with linear links), against 1.7 and 1.5 with neither. The two come together, and this test cannot credit one alone.
- **The gain in falls is recent**: with neither, -4.2 against -3.9 in the eight quarters of loss of 2005-2013, but -4.9 against -2.6 in the five of 2014-2026. No interval: too few quarters.
- *A budget of market is still a balance*: that between the market and all the rest. What adds nothing measurable is to push further the spread of that rest among thirty latent risks.
- **The balance built is still there three months later**: market 64 % of the shares when built, 56 % after, 4.1 risks count, then 4.9 (network); 74 % then 60 %, 2.8 then 3.9 (linear).
- *G19 to be read with care*: its control, the same rule with the latent risks of other stocks, trades 6.6 to 6.8 times a year against 3.4; part of its loss is costs, not a false map.
- *Limits*: the budget is taken from the formula at each date, so it is not a rule that stands alone; one draw of the network; 13 and 6 quarters of loss; the weights of the new volatility were learned on 1998-2009, so that 2005-2009 is not judged on the future (same in G31).
- *The new volatility in the account*: 0.02 more Sharpe ratio, not proven, volatility lower by 2 %, trades up from 1.7 to 2.2 times a year.

## G31. Which stocks go with bonds and gold?
Long government bonds (VUSTX) and gold (GLD), each asset in inverse proportion to its volatility, stocks counting 1 to 6 parts, after costs, losses at 10 % of volatility ([sleeves.txt](sleeves.txt)):
| | Return | Volatility | Sharpe | Largest fall | 2022 | Quarters of loss | Less the S&P 500 in the same mix, 95 % |
|---|---|---|---|---|---|---|---|
| **2006-2026**, S&P 500 alone | 11.2 % | 19.2 % | 0.56 | 55 % | -18 % | -5.2 | |
| S&P 500, 2 to 1 | 9.6 % | 9.1 % | 0.86 | 22 % | -16 % | -1.8 | |
| Formula, linear links, alone | 8.7 % | 13.3 % | 0.56 | 38 % | +1 % | -3.3 | |
| Formula, 2 to 1 | 8.2 % | 8.2 % | 0.79 | 16 % | -7 % | +0.1 | -0.34 to +0.20 |
| Formula, 6 to 1 | 8.8 % | 10.0 % | 0.72 | 24 % | -3 % | -2.0 | -0.33 to +0.29 |
| **Network from the index, 2 to 1** | 9.5 % | 8.1 % | **0.95** | 19 % | -14 % | -1.4 | +0.01 to +0.16 |
| **2010-2026**, S&P 500, 2 to 1 | 10.1 % | 8.9 % | 0.96 | 22 % | -16 % | -1.7 | |
| Formula, network links, 6 to 1 | 10.1 % | 9.8 % | 0.88 | 21 % | -2 % | -1.2 | -0.41 to +0.34 |
| **Network from the index, 2 to 1** | 9.9 % | 8.0 % | **1.04** | 19 % | -14 % | -1.0 | -0.01 to +0.17 |

- **By the rule written before, the map does not earn its place in the mix**: for a loss in falls of about 2, the S&P 500 with more bonds and gold has 0.86 against 0.72 for the formula (0.96 against 0.88 with the network). Bonds and gold remove the market more cheaply than a choice of stocks does. No interval was computed at equal loss.
- **This verdict comes from the years since 2014.** Before, the formula was ahead: 1.01 against 0.88 at 2 to 1 in 2006-2013 (loss of +0.3 against -0.4). Since: 0.67 against 0.84. Over ten or twenty years luck can do this in either direction.
- **Except when bonds fall with stocks.** In 2022 the mixes made of the index lost 16 to 17 %, those of the formula 2 to 9 %. It is the one case where the map protects and bonds do not: one year, so a lead, not a proof: G32 follows it, and it does not hold.
- **The network that starts from the index is the best holding of stocks in every mix**, by 0.04 to 0.10 of Sharpe ratio. The interval hardly clears zero over 2006-2026 and holds zero since 2010 and since 2014.
- *Limits*: 2006-2026 favoured gold and, until 2020, bonds; one market; four shares of risk tried and shown.

## G32. A shelter when bonds fail? 2022 was a year of its own
By quarters, American market, no costs, companies that died included; quarters when the market lost more than 5 %. "Beyond the link": what is left once the link with the market of the past 60 months is taken off ([shelter.txt](shelter.txt)).
| | Quarters | Market | Bonds | Held | Beyond the link |
|---|---|---|---|---|---|
| Calmest fifth, 1968-2026, bonds fall too | 13 | -13.8 % | -3.4 % | -10.0 % | +0.8 (t = 0.9) |
| The same without 2022 | 11 | -14.2 % | -2.9 % | -11.2 % | **-0.2** (t = -0.3) |
| Calmest fifth, bonds rise | 21 | -13.5 % | +5.2 % | -7.9 % | +1.1 (t = 1.3) |
| Least moving portfolio, 1978-2025, bonds fall too | 7 | -11.9 % | -4.9 % | -6.9 % | +1.3 (t = 1.0) |
| The same without 2022 | 5 | -12.0 % | -4.2 % | -8.0 % | +0.3 (t = 0.2) |

**As expected, no shelter beyond the smaller link with the market.** 2022 gave +4 and +9 to calm stocks, more than any other of these quarters. The balanced formula itself was not tested over this past: these two portfolios are its relatives. *Limits*: 13 and 7 quarters; a real but small effect could hide there.

## Limits
- Company values are missing for 8 to 21 % of the stocks at the dates sampled: they get no weight wherever stocks are weighted by value.
- Some 310 settings were tried in this study alone. No difference of Sharpe ratio with the index would survive a correction for that number.
- Most companies that died before 2014 are missing from the daily file; weights by value are little touched (7.4 % against 7.0 % for the index in 2005-2013), equal weights more.
- Fees of an adviser, taxes and the currency of the owner are not counted.
