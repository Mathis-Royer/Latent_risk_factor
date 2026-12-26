# Strategy: finding and balancing latent risks (DVT v5)

26 December 2026. Replaces v4.1 (kept in the git tag `archive-2026-12-26`). Rules: [CHARTER.md](CHARTER.md). What changed and why: section 8.

## 1. Vision
Two stocks can belong to different sectors and countries and still fall together. Whoever spreads money over known categories may
hold the same hidden risk ten times. We let the data show which stocks share a risk, then build a portfolio in which no risk
weighs too much. We do not forecast which stock will win.

## 2. What we call a risk
- **Common risk**: a movement shared by several stocks. What is proper to one company is not looked for; holding many stocks
  dilutes it.
- **Known risk**: it has a name (market, sector, country, size, momentum...).
- **Latent risk**: a common movement that remains once the known ones are removed. It counts as found only if it still exists (a) in
  the following months, (b) among companies that the model never saw. Otherwise it is noise.
- Some risks sleep for years, then dominate (credit in 2008). The model must keep the memory of old crises.

How small a group can prices reveal? With 2,800 stocks and five years, a group whose members are correlated at 0.1 needs about 16
companies before a method like PCA can start to see it, clearly more in practice; with one year, 35. Below that, it drowns in
noise.

How many? One year of prices lets 11 to 13 common movements stand clearly above noise, five years 22 to 28; many smaller groups
exist below. A layer of 64 shared risks lost useful links. So the number is not fixed low: large capacity, or links kept pair by
pair without a compressed layer.

## 3. Why prices only
- If markets are efficient, prices hold the information. It follows that *past* prices say little about future *returns*; they do say
  something about future *risk*, which persists. This is why we model risk.
- Measured here: naming risks with accounts did not balance portfolios measurably better than prices alone (1973-2025).
- Weak point: a common weakness that has never moved prices is invisible. Stage 2 and the limits per stock are there for that.

## 4. Stage 1: common risks and balanced stocks
**Input**: daily returns and volatilities of all the tradable stocks, read together. A model that reads one stock at a time cannot see
who moves with whom.
**Output**: how stocks will move together over the coming months.

**Training in three steps, from known to unknown:**
1. **Invented markets**, where we planted the risks, of all sizes and some asleep. We know the answer and can check that the model
   finds them. Tried once: error down 3 % (t = 3.8), but the pretrained models had also learned for longer, without a control: **not
   proven**.
2. **Check on known groups, a condition to pass**: by merging or splitting its risks, one must find the best-known groups again (test in
   section 7). Labels are used to look. A light pretraining on known groups is a variant to compare.
3. **Real stocks, no label**: the only target is how stocks move together afterwards.

**What proves that a risk is new**: remove market, sectors and styles; the model must still forecast the movements that remain, better
than PCA, in later months and on unknown companies.

**Portfolio**: buy only, risks as even as possible. All stocks carry the risk of the market, so buying alone cannot make it as small as
the others. Balance is sought among the other risks; the market is the business of stage 2.

## 5. Stage 2: stocks, government bonds, cash
A small network reads the past prices of the three and the risk forecast by stage 1, and gives their shares. It learns directly what we
want: long growth of the money, costs paid, with a penalty for deep falls.
- **Small**, because 16 falls of more than 20 % in a century are few examples.
- **It learns to measure risk each day, not to announce crashes.**
- **Cash as well as bonds**: in 2022 both stocks and bonds fell.
- **To beat**: a fixed mix with the same average shares. Rules based on volatility often fail in real conditions, and our first cash
  rule failed in 2023-2026.

This is a reaction to the market, which v4.1 refused. The refusal stays for stage 1: stocks are not sold because they fell.

## 6. Data and periods
| Data | Years | Used for | Defect |
|---|---|---|---|
| Daily stocks (`market.npz`) | 1997-2026 | Learning stage 1; judging risk forecasts year by year from 2004, 2008 included | Bankrupt companies: 1 % present before 2008, 14 % in 2008-2013, 59 % in 2014-2024 (31 % before the download of 26 December 2026). The file still flatters equal weights by 1.3 % a year since 2014: no return is judged on it alone |
| Monthly stocks (`monthly.npz`), dead included | 1973-2025 | Judging portfolios in every fall | No daily detail |
| Daily American groups of stocks (K. French) | 1926-2026 | Learning stage 2; long tests | Groups made from known criteria: they hide the risks inside them, so **they do not serve to discover latent risks** |
| Ten-year bond rate, bills | 1953-, 1926- | Stage 2 | Bonds missing for 1929 |
| **Sealed**: daily groups of Europe, Japan, Asia-Pacific | about 1990- | One final test | Groups, not stocks |

2014-2026 has been looked at many times: it can describe, not prove.

**Each step forward in time**: learn until year Y, choose the settings on the last years before Y, leave out a gap as long as the
forecast, judge the years after Y, then move on.

## 7. When is it a success?
Written before each run in the study; by default:
- **Known groups found again**: the risks of the model, combined freely, must rebuild the moves of the 49 American industries (market
  removed) in the following year at least as well as PCA does with as many risks. PCA with 64 risks: 45 % of these moves on average,
  21 industries of 49 above half (six years between 2005 and 2025). Banks, oil, utilities are easy; toys or farming hardly move as
  groups, so no model is asked to find all of them. Risks drawn at random: 5 %.
  Necessary, not sufficient: PCA passes by definition.
- **Stage 1**: smaller error than PCA and the linear model on the movements left after known risks (t > 3), and a balanced portfolio that
  falls less than the index in most great falls.
- **Stage 2**: better corrected Sharpe ratio than the fixed mix, with a probability above 95 %, and no deeper fall.
- **Whole**: over every ten years, a better worst case than the S&P 500 and, at equal volatility, at least its return.

If a network does not beat the simple model, we say so and decide together.

## 8. What changed since v4.1
| v4.1 | v5 | Why |
|---|---|---|
| VAE imposed, one stock at a time | Any deep model that reads all stocks together | The VAE ended behind PCA; one stock at a time cannot show common movements |
| Return and Sharpe only as checks | Second aim, at equal risk | Decision of the owner |
| Stocks only | Stocks, government bonds, cash | In 1973, 2008 and 2020 almost all stocks fell together |
| All risks even, the market included | Even among the others; market handled by stage 2 | Impossible when only buying |
| Settings chosen on the test periods | Chosen on the past only | It made the results look better than they are |
| Last three years kept aside | Foreign markets and future months | Those years have been used |

Unchanged: risk before return, no a priori on the risks, prices for discovery, memory of crises, one model against simple ones, complexity
must earn its place.

## 9. Debates between the owner and the agent
Newest first. *Open* = to be argued again; *settled* = both agree.

| Date | Subject | The owner | The agent's objection | State |
|---|---|---|---|---|
| 2026-12-26 | Is a better risk model useful? | Find the latent risks, then balance them | **The weakest point of the project.** The attention network already forecast common movements 12 % better than the linear model, yet its balanced portfolio, which only buys, was no better (18.4 independent bets against 19.4; fall 25 % against 23 %). Finding more risks may change nothing for the money | **Open.** Proposal: judge stage 1 on the portfolio from the first run, and stop early if nothing moves |
| 2026-12-26 | Capacity | More capacity may make training harder, given the size of the data | Agreed, and the danger is larger than the number of lines suggests: 20 million returns, but only about 117 separate quarters since 1997. A network three times wider did no better (0.1825 against 0.1799). *Number of risks* and *learned numbers* are two things: allow many risks with few learned numbers, by sharing the same small network between all stocks | Settled on the principle; size chosen on the past |
| 2026-12-26 | Known groups must be found again | A condition: known groups by merging or splitting the learned ones | Right as an alarm, wrong if every group is required: some do not move together. It proves nothing about new risks, PCA passes it | Settled: test in section 7 |
| 2026-12-26 | Pretraining on known risks | It only gives a direction, it does not lock the model | Plausible, not proven: the only trial had no control for its longer training. Compare three arms: none, invented markets, known groups, all with the same number of steps | Settled: to be tested |
| 2026-12-26 | Not only American stocks | Add Europe, Asia, everything of good quality | Three problems. (a) The sealed test is made of those markets: what is learned there can no longer judge. (b) Closing hours differ: the same shock shows a day apart, and links look weaker than they are; weekly returns or shifted days needed. (c) No free source found that keeps the dead companies; paid ones to check: QuantRocket (EDI), EODHD, EUROFIDAI. More stocks on the same days also make small groups harder to see | **Open.** Proposal: begin with foreign companies listed in America (same hours, same currency, already in our files); then a paid source, if it proves its dead companies |
| 2026-12-26 | The agent as critic | Always criticise, until nothing is left to say | Agreed, but criticism on demand becomes noise. And an agent judges itself badly: proposal, a fresh agent that has not seen the discussion reviews each important result | Settled, except the outside review: **open** |
| 2026-12-26 | Dead companies | Can the gap be closed? | Only in part: Tiingo gives 59 % of the failures since 2014 (31 % before), almost none before 2008. The 2000 and 2008 falls cannot be judged on daily stocks for returns, only on the monthly file | Settled: risk on the daily file, returns on the monthly one |
| 2026-12-26 | Two stages | Yes | The learned shares must beat a fixed mix, with 16 great falls in a century to learn from: failure is likely | Settled: to be tested |
| 2026-12-26 | Prices only | Accounts are already in the price | True for value, not proven for risk; measured here, accounts did not help balance | Settled |
| 2026-12-26 | Order of aims | Risk first, then return for the risk, then the index | None | Settled |
