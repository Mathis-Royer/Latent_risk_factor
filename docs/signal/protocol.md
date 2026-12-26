# A signal that earns more than its costs, buying only: protocol

Frozen on 26 December 2026, before any learned model was judged after 2013. Results: [INDEX.md](INDEX.md).

## Question
The owner's portfolio only buys. Is there a forecast of returns that makes such a portfolio earn more than the American
market and than companies of the same size, once every cost has been paid?

## Data: every company, the dead included
The daily price file cannot answer: it lacks most of the companies that failed, which flatters whoever buys fallen or
volatile stocks by 8 % a year ([findings](../../data/findings.md)). The public library of Chen and Zimmermann (release of
October 2026, computed from CRSP and Compustat) gives, for every ordinary American share, dead ones included, 209
published signals at the end of each month, as an investor would have known them. From it are rebuilt, from 1963 to
November 2025 (the last month whose returns are exact):
- monthly returns (exact for 98.6 % of the 3.7 million stock-months; the last month of a dead company is read from its
  distance to its yearly high). A failing company (65 % under its yearly high) loses 30 % more when it disappears;
- company values and dollars traded. The market rebuilt this way moves like the official one (correlation 0.999).

Tradable: ordinary shares listed for a year that trade more than 1 million dollars a day; before 2015 the bar is lowered in
proportion to the dollars traded on the whole market (2,300 to 4,200 companies a month since 1994). No minimum price. Each
signal is ranked every month among them; a missing value counts as the middle.

## Two stages
- **Development: 1994-2013.** Everything below was chosen there (register at the end).
- **Final: January 2014 to November 2025, once.** Linear model learned again every January on everything since 1970;
  networks learned before 2014, 2018 and 2022, three runs averaged.

The published signals taken one by one were looked at on 2014-2025 (public portfolios; no choice was made from it). The
library itself knows little of the future: 14 of the 209 signals were published after 2013. But most of them were found in
the years 1963-2013: results of the development stage are flattered, and prove nothing.

## Models
| Name | What it is |
|---|---|
| linear, prices only | Weighted sum of the 55 signals made from prices and volumes: the project's thesis |
| linear | Weighted sum of the 209 signals |
| network | The same plus a small network that sees one company at a time |
| attention | The same plus one attention layer: each company also sees all the others of the month. No latent layer |
| **average** | Mean of linear, network and attention. **Main model** |

Target: return of the next month minus that of the market list, cut at 50 %. Big companies weigh more (square root of their
value). Both networks start from the linear model and learn by steps of 8 months: 1,500 steps with 1,024 companies a month
for the network, 10,000 steps with 512 for attention. AdamW, rate 1e-3, decay 0.05, averaged weights.

## Portfolio
Each month: buy the tenth of the list with the best forecasts, keep a stock as long as it stays in the best three tenths. A
purchase is proportional to the square root of the company's value. Costs: those of the repaired backtest (0.03 % per
trade at 100 million dollars a day, 0.13 % at 10 millions, 0.53 % at 1 million).

## Verdict
One main test: does this portfolio, with the main model, beat after costs (a) companies of the same size bought with the
same weights, (b) the index, over 2014-2025? Yes when t > 2 for both and the sign holds in 2014-17, 2018-21 and 2022-25.
Everything else (other models, other weights, single signals) is a complement and counts as such.

## Register of the development, 1994-2013
Link = correlation between the ranks of the forecasts and those of the returns of the next month, over all the stocks of a
month; accounts = gain against the index after costs, % a year (t), for the best tenth in equal parts.

| Trial | Settings | What it said |
|---|---|---|
| Linear model: signals, horizon, penalty | 18, on 1994-2003 and 2004-2013 | All the signals beat prices only (+5.5 against +3.5 in 2004-2013); one month ahead does as well as 3 or 12 |
| Linear model: weight of big companies, years to learn from | 12 | Weights by root of value: better in big companies. **Every year since 1970 beats the last 20 or 10 years** in 2004-2013 |
| Network, one company at a time | 5 | Link 0.050 against 0.044 for the linear model (t = 2.0). More steps (4,000), a second layer, a stronger decay: nothing more |
| Attention: number of steps | 3 | **More batches help here**: 0.048 with 1,500 steps, 0.052 with 4,000, 0.057 with 10,000 (one run; two runs averaged give 0.050 and 0.058 for the first two). No single step is sure (t = 1.4 at best). 30,000 was not tried |
| Attention with a latent layer of 8 | 1 | 0.046, less than without (0.050); kept out, as for risk |
| Rules of purchase, linear model | 18, on both periods | Keeping a stock while it stays in the best three tenths, instead of the best tenth, halves the costs (2.1 to 1.0 % a year) and lowers the net gain by 11 to 25 %: accepted, to depend less on the cost model. Equal purchases gained more, in small companies that a real portfolio could hardly trade: refused |
| Ways of testing, linear model | 4 | Section 5 of the results |

## Register of what was looked at after the rules were frozen
Complements, to understand the result. None of them changed the models, the rule or the verdict.

| Trial | Settings | Years | Where |
|---|---|---|---|
| Linear model with only the signals already published each year | 1 | 1994-2013 | Results, section 4 |
| Four ways of testing the linear model | 4 | 2004-2013, 2014-2025 | Section 5 |
| Cash profitability, momentum, both, calmest tenth, each with two sizes of purchase | 8 | 1994-2025 | Section 7 |
| The main portfolios without the seven giants | 1 per portfolio | 2014-2025 | Sections 4 and 7 |
| Calmest fifth of the stocks | 1 | 1963-2026 | Section 8 |
| Prices only, one week ahead: two lists of stocks, three rules of sale | 6 | 2004-2013 | Section 9 |
| Conservative formula, as published | 1 | 1973-2025 | Section 9 |
