# Strategy: finding and balancing latent risks (DVT)

The one document between the owner and the agent. It says what we agree on today, not how we got there: each discussion rewrites the
section it concerns. What is not settled is in section 9, and the next experiment in section 10. The rules that do not move are in
[CHARTER.md](CHARTER.md); older versions are in git.

| To react to | Read |
|---|---|
| Aim and method | 1 to 5 |
| Assets, markets, years | 6 |
| How models are trained and compared | 7 |
| How they are judged | 8 |
| **What waits for your opinion** | **9 and 10** |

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

**How many risks?** One year of prices lets 11 to 13 common movements stand clearly above noise, five years 22 to 28; many smaller groups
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
   finds them. Its benefit is not proven: section 9.
2. **Check on known groups**: by merging or splitting its risks, one must find the best-known groups again (section 8). Labels are used to
   look. A light pretraining on known groups is a variant to compare.
3. **Real stocks, no label**: the only target is how stocks move together afterwards.

**What proves that a risk is new**: remove market, sectors and styles; the model must still forecast the movements that remain, better
than PCA, in later months and on unknown companies.

**Portfolio**: buy only, risks as even as possible (which form: section 9). All stocks carry the risk of the market, so buying alone cannot make it as small as
the others. Balance is sought among the other risks; the market is the business of stage 2.

## 5. Stage 2: stocks, government bonds, cash
A small network reads the past prices of the three and the risk forecast by stage 1, and gives their shares. It learns directly what we
want: long growth of the money, costs paid, with a penalty for deep falls.
- **Small**, because 16 falls of more than 20 % in a century are few examples.
- **It learns to measure risk each day, not to announce crashes.**
- **Cash as well as bonds**: in 2022 both stocks and bonds fell.
- **To beat**: a fixed mix with the same average shares. Rules based on volatility often fail in real conditions, and our first cash
  rule failed in 2023-2026.

Stage 2 reacts to the market; stage 1 does not: a stock is not sold because it fell.

## 6. Assets, markets and years
**Rule of entry.** An asset is used if it has (a) a price every working day, (b) real trading, at least 1 million dollars a day, (c) dead
members kept, or a written reason why their absence does no harm, (d) returns that mean the same thing as those of stocks. More
data that breaks one of these is refused, however large.

| Asset | What we have | Verdict | Used for |
|---|---|---|---|
| American stocks | 6,581, daily, 1995-2026; 59 % of the failures since 2014, 14 % in 2008-2013, almost none before | **Yes** | Stage 1 |
| Chinese stocks | About 5,260, daily, mostly from 2007, 266 of them gone. First 338 checked: 7 % of days without a move, large sums traded, few wrong jumps | **Yes, after repair** | Stage 1. Really different: weekly link with the S&P 500 of 0.22 |
| Foreign companies traded over the counter in America | About 2,100. First 136 checked: price unchanged on 73 % of days, 12 % trade a million dollars a day | **Only those that trade** | Stage 1. Link with the S&P 500 of 0.70: little that is new |
| Small companies over the counter, foreign lines | About 16,500, still downloading | Same filter; most will be refused | Stage 1 |
| Government and company bonds | 40 funds, some since 1995 | **Yes** | Stage 2; naming the risks found (interest rates, credit) |
| Gold, oil, metals, crops; currencies; real estate | 43 funds, from 2002-2007 | **To name risks, not to learn them** | Too few to form groups |
| Country funds | 45, from 1996 | **Set aside** | They hold the sealed markets |
| Cryptocurrencies | 22, from 2011-2020 | **No** | Traded at weekends, wrong prices (one coin multiplied by 30,000 in a day), and we picked those that survived |
| Stocks of Europe, Japan, Korea, India | Nothing at Tiingo | Missing | Section 9 |
| American stocks by month, dead included | 1963-2025 | **Yes** | Judging returns and every great fall |
| American groups of stocks since 1926, bills, ten-year bond | Library of K. French and others | **Yes** | Stage 2 and long tests, not discovery: these groups hide the risks inside them |

**Time scale: one day.** Links measured on daily returns announce those of the next year better than links on 2, 3, 5, 10 or 21 days
(0.433 against 0.415, 0.408, 0.370, 0.321, 0.271; daily beats weekly in 12 years of 12 since 2003). Returns within the day would
bring more points, but the history offered is short (exact start not checked). Between markets that are not open together,
two days are added up: China follows America by one day as much as it moves with it.

**Years: all of them.** One nuance: learning on 2004-2009 alone did as well as from 1997 (0.1801 against 0.1799). More years are kept
for the variety of crises, not because a gain was measured.

**Kept for judging, never for learning**
| Kept | What it proves | Weakness |
|---|---|---|
| The years after the learning period | The model works on the future | 2014-2026 was looked at many times: it describes, it proves nothing |
| One company in five, in each market | It understands new companies | Same days, same crises |
| China, in a first run learned on America only | Risks learned in one market hold in another | Once, before China joins the learning data |
| Groups of stocks of Europe, Japan and Asia-Pacific (K. French) | Final test, opened once | Groups, not stocks; same world crises |
| Every month after December 2026 | The only true proof | Slow |

## 7. How models are trained, so that results compare
1. **One question, one change.** Two models differ by one thing only. If one learns longer, its rival gets the same number of steps.
2. **Same data file, same dates, same companies hidden, same portfolio rules, same costs.** The file is named in the results; if it
   changes, the reference models are run again.
3. **Same effort of tuning**: as many settings tried for the simple model as for the network.
4. **At least three runs** with different random draws. We give the mean and the spread; a gap smaller than the spread is no gap.
5. **Forward in time**: learn until year Y, choose the settings on the last two years before Y, leave a gap as long as the forecast, judge
   the years after Y, move on. Nothing is chosen on the years judged.
6. **Size chosen, not guessed**: three sizes, from small to large, on the past. The number of risks and the number of learned numbers are
   two different things: the same small network is shared by all stocks, so that more risks do not mean more to learn. There are 20
   million daily returns but only 117 separate quarters since 1997: many stocks do not replace many periods.
7. **Small runs look for errors; they decide nothing.** A decision needs all the stocks and all the periods.
8. **Watched while it learns**: error on learning and choosing years, known groups found, new risks, unused risks. We stop when the
   choosing error no longer falls.
9. **Counted before it starts** in [trials.csv](trials.csv).

## 8. How we judge
The first two families decide; the others explain. All are given each time, in the order below. *To beat* comes from the last study
(2014-2026, before the failed companies were added).

| Measure | What it tells | To beat |
|---|---|---|
| **A. Risks found** | | |
| Forecast error on the links that remain without the market, 49 industries, size, value and momentum | **Decides stage 1**: are there useful risks without a name? | PCA and linear model, t > 3 |
| Same error, hidden companies | It is not memory | Same |
| New risks | Number of common movements, known ones removed, that exist again the next year and among hidden companies | More than PCA |
| Known groups found | Share of the moves of 49 industries rebuilt the next year. **A floor, not a target**: see below | PCA with as many risks: 44 % with 64 |
| **B. Portfolio of stocks** | | |
| Largest fall, volatility, each great fall | **Decides whether it is useful**: a tenth less, in three periods of four | Linear: 23 %, 11.1 % |
| Independent bets | Balance of the risks | Linear: 19.4 |
| Sharpe ratio, and its probability corrected for the number of trials | Return for the risk taken | Linear 0.40; index 0.61 |
| Yearly compound return; 100 dollars after every ten years: worst, median, best | The money | Linear 5.9 %; index 13.3 % |
| Time to recover; worst quarter | What it is like to live with | |
| Number of stocks, largest weight, trades, costs | Can it be done? | Linear: 51 stocks, 0.26 % a year |
| **C. Whole, with bonds and cash** | | |
| Corrected Sharpe ratio and largest fall | **Decides stage 2**: probability above 95 %, no deeper fall | Fixed mix with the same average shares |
| Worst ten years; return at equal volatility | Aim of the project | S&P 500 |
| **D. Health of the model** | | |
| Learned numbers, time, price; spread between runs | Does complexity earn its place? | The simplest wins ties |
| With a latent layer: number of risks allowed, used, active per stock | Empty risks, or one risk split in many | |
| VAE: error of reconstruction and distance to the prior, apart | A VAE can look good and say nothing | PCA |
| Learning error against choosing error | Learning by heart | |

**Why known groups are a floor and not a target.** With PCA, going from 10 to 250 risks finds more industries (28 instead of 10 of 49
above half), but the forecast of next year's links gets worse (12.6 % explained instead of 21.5 %). Chasing industries would choose the
worse model. So: at least as many as PCA with the same number of risks, then we choose on the unnamed risks. If two models tie, the one
that finds more known groups wins. (Average of 12 years, 900 stocks, `docs/latent/links.py`. PCA is raw here: a corrected one would
suffer less.)

If a network does not beat the simple model, we say so and decide together.

## 9. Open questions
In order of importance. An answer from you moves the line to the section it settles.

| Question | For | Against | The agent proposes |
|---|---|---|---|
| **Which portfolio should use the risks?** | Spread over 400 stocks: calm, simple | Knowing the links does nothing for it; only a portfolio that chooses 40 to 50 stocks for their weak links gains (see below) | Judge every model on the second kind, keep the first as a reference |
| **Will more risks found make a better portfolio?** | There is room: up to a fifth less volatility | The network forecast links 12 % better than the linear model, and its portfolio was no better (largest fall 25 % against 23 %). And no knowledge of links would have softened 2008 | Measure the portfolio from the first run; if nothing moves, stop adding risks and go to stage 2, the only shield for a 2008 |
| Does China make the model better for America? | Other crises, other paradoxes, twice as many stocks | Other rules: moves limited to 10 or 20 % a day, small savers, state. It may blur what is learned | Test both ways: section 10 |
| Does learning first on known groups help, or lock the model in? | It gives a direction | Risk of finding only what has a name | Three arms of equal length: nothing, invented markets, known groups. Judge on unnamed risks |
| Buy data for Europe and Japan? | Tiingo has none | Price unknown; the sealed test would be lost for those markets | Wait for the answer on China |
| Dead companies before 2009 | They matter most in 2000 and 2008 | Not at Tiingo; the complete source (CRSP) is sold to universities | Risk on daily stocks, returns on the monthly file |
| Who checks the agent? | It judges its own work badly | Cost | A fresh agent, which has not read our talks, reviews each important result |

**What a perfect model of links would bring** (`docs/latent/upper_bound.py`, 2003-2026, buy only, no costs, average of three draws):

| Portfolio of stocks | Links used | Volatility | Fall in 2008 | In 2020 | In 2022 |
|---|---|---|---|---|---|
| Same risk from each stock, about 430 stocks | Past | 19.4 % | 56 % | 41 % | 25 % |
| | True links of the next year | 19.1 % | 55 % | 40 % | 23 % |
| Most diversified, about 45 stocks | Past | 17.4 % | 58 % | 37 % | 34 % |
| | True links of the next year | 13.9 % | 63 % | 22 % | 10 % |

The true links contain some luck of that year: no model will reach this. The gain is thus at most a fifth of the volatility.

**Ideas to explore, not yet argued**
- Judge a risk by what it does in falls, not on ordinary days: links rise when markets fall. In 2008 stocks with weak links slid down one
  by one, each on its own: links measured day by day do not see a slow common slide.
- Balance the losses in the worst days instead of the volatility.
- Allow a risk to sleep: keep a memory of old crises next to the network instead of hoping that it remembers.

## 10. Next experiment (nothing trained yet)
**Hypothesis.** A network that reads the past prices of all stocks finds common risks without a name, and balancing them makes a portfolio
that falls less. **It would be refuted** if the error on unnamed risks is not below that of PCA and of the linear model, or if the portfolio
is no better.

| Step | Question | Cost |
|---|---|---|
| 1. Invented markets | Does each network find planted risks, and down to which size? | None |
| 2. From America to China | Do the models already trained on America forecast the links of Chinese stocks better than PCA? | None |
| 3. Full comparison | PCA, linear, network, network after invented markets, network after known groups, network with 256 risks few of which are active, network with China added | Paid: price given before |

Order of the verdict in step 3: known groups (if below PCA, something is broken: stop), unnamed risks, portfolio.
