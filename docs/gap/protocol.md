# The gap with the S&P 500: protocol

Written before the runs, night of 26 to 27 December 2026. Free, on the laptop. In 2014-2026 no portfolio of the [pilot](../pilot/protocol.md) came near the index (Sharpe ratio 0.40 to 0.64 against
0.72), and equal parts of 1,000 stocks already lost 3.4 points a year on it without any model.

## Questions, in order
| | Question | Expected | Refuted if |
|---|---|---|---|
| G1 | Where does the gap come from? Weights by company value, by equal parts, by equal risk, on the same stocks and dates | From the size of the companies held, not from the models | Weights by value also lag |
| G2 | **Start from the index and take away its common risks**, instead of starting from nothing. The portfolio minimises (its variance, or only the part that is not the market) + k x (variance of its distance to the index) | Between the index and least movement there is a mix with a better Sharpe ratio than both ends | No k beats both ends on 1998-2013 |
| G3 | Do the better links of the networks help more here, where the portfolio bets against an index? | Yes: distance to the index is nearly a short sale | Same volatility of the distance as with the linear model |
| G4 | Stage 2: stocks, government bonds, gold and cash that can be bought, shares set by risk measured each day | Lower falls at the same Sharpe ratio, or better | No better than the fixed mix with the same average shares |
| G5 | Networks that give the weights directly, three draws, starting from the weights of the index or from the inverse of volatility | The smaller fall of 2020 (30 % against 37 %) does not hold with other draws | It holds in the three |

## Rules
- Choice among the 1,000 most traded American stocks (`data/panels/market.npz`), buying only; 5 % at most per stock, and a second time 10 %. Two halves of the capital, each renewed every 60 days.
  Costs and failures as in `src/risknet/backtest.py`. The company value is that of the end of the month before.
- **Settings are chosen on 1998-2013 only.** 2014-2026 has been seen many times: it describes. Links before 2010 come from the linear model alone: its twenty numbers were learned on
  1997-2009, which matters little; networks are compared from 2010.
- Before 2014 most failed companies are missing from the file: portfolios of small companies are flattered, those weighted by value hardly.
- What counts: Sharpe ratio, with the interval of its difference with the index, and the largest falls. Every setting tried is given.

## Added during the night, before running
| | Question | Expected | Refuted if |
|---|---|---|---|
| G6 | `whole.py`: both stages day by day after costs, beside the same mix made with the S&P 500 itself | The index less its risks also helps inside the mix | The same mix with the plain S&P 500 does as well |
| G7 | `robust.py`: is the gain of the mix due to falling rates, to gold, or to "three times"? | Part of it to falling rates | It holds in 1954-1981, when rates rose from 2.5 to 15 % |
| G8 | `few.py`: the S&P 500 held with 20, 50 or 100 stocks. Do the links of the networks bring the portfolio nearer to it than the largest companies, or sectors, or PCA? | Yes: the distance to the index is a hedged portfolio, where links pay | Distance not smaller than with the linear model or PCA |
| G9 | `china.py`: does a second market, linked at 0.23 with the first, make the whole calmer? | Lower volatility and falls, unknown return | Same volatility at equal return |
