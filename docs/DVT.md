# Strategy: finding and balancing latent risks (DVT v5)

26 December 2026. Replaces v4.1. Rules: [CHARTER.md](CHARTER.md). What changed and why: section 8.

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
   finds them. Already tried: error down 3 % (t = 3.8).
2. **Check on known risks**: without being told, does the model find the market and the sectors? Labels are used to look, not to
   teach. Teaching them is a variant to compare, since it may lock the model on what is already known.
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
| Daily stocks (`market.npz`) | 1997-2026 | Learning stage 1; judging risk forecasts year by year from 2004, 2008 included | Bankrupt companies missing: none before 2008, 29 % present in 2014-2024. No return judged before this is repaired |
| Monthly stocks (`monthly.npz`), dead included | 1973-2025 | Judging portfolios in every fall | No daily detail |
| Daily American groups of stocks (K. French) | 1926-2026 | Learning stage 2; long tests | Groups made from known criteria: they hide the risks inside them, so **they do not serve to discover latent risks** |
| Ten-year bond rate, bills | 1953-, 1926- | Stage 2 | Bonds missing for 1929 |
| **Sealed**: daily groups of Europe, Japan, Asia-Pacific | about 1990- | One final test | Groups, not stocks |

2014-2026 has been looked at many times: it can describe, not prove.

**Each step forward in time**: learn until year Y, choose the settings on the last years before Y, leave out a gap as long as the
forecast, judge the years after Y, then move on.

## 7. When is it a success?
Written before each run in the study; by default:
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
