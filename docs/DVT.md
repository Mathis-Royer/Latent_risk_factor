# Strategy: finding and balancing latent risks (DVT)

The one document between the owner and the agent. It says what we agree on today, not how we got there: each discussion rewrites the
section it concerns. The rules that do not move are in [CHARTER.md](CHARTER.md), every test and its answer in [TESTS.md](TESTS.md); older
versions are in git.

| To react to | Read |
|---|---|
| Aim and method | 1 to 5 |
| Assets, markets, years | 6 |
| How models are trained and compared | 7 |
| How they are judged | 8 |
| **Priorities, and what waits for your opinion** | **9** |
| **Next experiment** | **10** |
| What became of the first philosophy | 11 |

## 1. Vision
Two stocks can belong to different sectors and countries and still fall together. Whoever spreads money over known categories may
hold the same hidden risk ten times. We let the data show which stocks share a risk, then build a portfolio in which no risk
weighs too much. We do not forecast which stock will win.

## 2. What we call a risk
- **Common risk**: a movement shared by several stocks. What is proper to one company is not looked for; holding many stocks
  dilutes it.
- **Link**: the correlation between the daily returns of two stocks. 1: always together; 0: unrelated. A common risk is what
  creates links, and the links of all pairs are the raw material of every model here.
- **Latent risk**: everything the model finds is latent. It learns movements, never names. **Names come afterwards**, by comparison with
  known groups (sectors, size, momentum...). A risk either resembles something known, or resembles nothing known.
- **A risk counts as found only if it still exists** (a) in the following months, (b) among companies that the model never saw. Otherwise
  it is noise. This holds with or without a name.
- Some risks sleep for years, then dominate (credit in 2008). The model must keep the memory of old crises.

**Each stock carries many risks, each with its own intensity.** The result to obtain is a map: one line per stock, one column per risk, one
intensity in each cell. A stock never belongs to one box. A first map, made with PCA turned so that each risk touches few stocks
(America, 1,500 stocks, 21 years, no label used):

| Company | Oil | Gold | Utilities | Chips | Food | Banks | Restaurants, travel | Insurance | House building |
|---|---|---|---|---|---|---|---|---|---|
| JPMorgan | +0.16 | -0.06 | 0.00 | -0.05 | +0.06 | **+0.39** | +0.11 | **+0.31** | -0.17 |
| Exxon | **+0.76** | -0.01 | +0.06 | -0.11 | +0.13 | +0.05 | -0.02 | +0.09 | 0.00 |
| Newmont | +0.02 | **+0.68** | **+0.23** | +0.04 | 0.00 | -0.11 | -0.06 | -0.07 | -0.01 |
| Coca-Cola | -0.05 | -0.03 | **+0.48** | -0.14 | **+0.46** | -0.12 | 0.00 | +0.17 | -0.02 |
| Nvidia | -0.10 | -0.01 | **-0.29** | **+0.46** | -0.03 | -0.15 | +0.03 | -0.05 | -0.06 |

The model found these risks alone; the names were put afterwards, from the nearest industry. Of 30 risks asked, 24 exist again the
next year; 18 of them resemble a known group, **6 resemble nothing we know**. 70 % of the stocks carry at least two risks. Limits: we know
only 174 groups, so a "nameless" risk may have a name that we lack (a country, a currency, a fashion).

**How small a group can prices reveal?** In invented markets of 600 stocks, where we know the answer, groups of 8 companies are found from a
link of about 0.2 to 0.4, groups of 4 at 0.4 only.

**How many risks?** There is no good number to look for. **Allowing more risks does no harm, provided each is given its right size**:

| Share of next year's links explained (America, 2008-2025) | 10 risks | 64 | 250 |
|---|---|---|---|
| PCA as it is | 21.9 % | 16.7 % | 14.7 % |
| Same risks, each at the size it will keep, learned on the past | 27.1 % | 27.7 % | 27.7 % |
| Same risks at their true size of the next year | 32.7 % | 33.5 % | 33.5 % |
| Perfect model | 73 % | 73 % | 73 % |

Why: PCA believes that a small risk will be as strong next year as last year. In truth the first five keep 79 % of their size, the 11th
to the 20th 34 %, those beyond the 65th 3 %. The fall came from this error of size, not from the number of risks. The great room, from 28 to
73 %, is thus in **better risks**, not in more of them: this is what a deep model must bring.

## 3. Why prices only
- If markets are efficient, prices hold the information. It follows that *past* prices say little about future *returns*; they do say
  something about future *risk*, which persists. This is why we model risk.
- Measured here: naming risks with accounts did not balance portfolios measurably better than prices alone (1973-2025).
- Weak point: a common weakness that has never moved prices is invisible. Stage 2 and the limits per stock are there for that.

## 4. Stage 1: common risks and balanced stocks
**Input**: daily returns and volatilities of all the tradable stocks, read together. A model that reads one stock at a time cannot see
who moves with whom.
**Output**: how stocks will move together over the coming months, and the map of section 2 drawn from it.

**Memory, two different things:**
- *The links measured, given to the model.* They must be fresh: three months old they lose 5 % of their value, a year old 14 %. The best
  memory fades, a day of one year ago counting half as much as today (0.379), against 0.331 for ten years counted equally.
- *The rules learned by the model.* They age very slowly: section 7.
- *Sleeping risks*: a group that moved together long ago, then slept, is remembered by **none** of our networks; only PCA over the whole
  past sees it, when it was strong. This is the clearest gap between the vision and what we have.

**Training in three steps, from known to unknown:**
1. **Invented markets**, where we planted the risks, of all sizes and some asleep. We know the answer and can check that the model
   finds them. Its benefit is not proven: section 9.
2. **Check on known groups**: by merging or splitting its risks, one must find the best-known groups again, as many as possible. Labels are
   used to look, never to learn. A light pretraining on known groups is a variant for later.
3. **Real stocks, no label**: the only target is how stocks move together afterwards.

**What proves that a risk is new**: remove market, sectors and styles; the model must still forecast the movements that remain, better
than PCA, in later months and on unknown companies.

**Portfolio**: buy only, 5 % at most in a stock, and the same without these limits, to know what they cost (section 9). All stocks carry the risk of the market, so buying alone cannot make it as small as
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
members kept, or a written reason why their absence does no harm, (d) returns that mean the same thing as those of stocks. **Any kind of asset may join the
learning data if it passes.** What fails stays in the file, marked unusable.

| Asset | What we have | Verdict | Used for |
|---|---|---|---|
| American stocks | 6,581, daily, 1995-2026; 59 % of the failures since 2014, 14 % in 2008-2013, almost none before | **Yes** | Stage 1 |
| Chinese stocks | About 5,260, daily, mostly from 2007, 266 of them gone. 1,391 in the file so far, 1,387 usable | **Yes**, repaired | Stage 1; market never seen for models trained on America. Really different: weekly link with the S&P 500 of 0.22 |
| Foreign companies traded over the counter in America | About 2,100. 559 in the file so far, 74 usable: the others hardly trade | **Only those that trade** | Stage 1. Link with the S&P 500 of 0.70: little that is new |
| Small companies over the counter, foreign lines | About 16,500, still downloading | Same filter; most will be refused | Stage 1 |
| Government and company bonds | 40 funds, some since 1995 | **Yes** | Stage 2; naming the risks found (interest rates, credit) |
| Gold, oil, metals, crops; currencies; real estate | 43 funds, from 2002-2007 | **Yes, as a variant** | Too few to form groups among themselves, but they carry risks that stocks share (oil, interest rates): to test as extra assets, once stocks work |
| Country funds | 45, from 1996 | **Set aside** | They hold the sealed markets |
| Cryptocurrencies | 22, from 2011-2020 | **No** | Traded at weekends, wrong prices (one coin multiplied by 30,000 in a day), and we picked those that survived |
| Stocks of Europe, Japan, Korea, India | Nothing at Tiingo | Missing | Other sources below |
| American stocks by month, dead included | 1963-2025 | **Yes** | Judging returns and every great fall |
| American groups of stocks since 1926, bills, ten-year bond | Library of K. French and others | **Yes** | Stage 2 and long tests, not discovery: these groups hide the risks inside them |

**One file holds everything**: `data/world.duckdb`, about 12,000 listings today, more as the download goes on. For each asset: company, type, region,
country, sector, currency, dates, quality, duplicate of another listing, usable or not and why. For each day: prices and volume as
quoted, **untouched**, next to the cleaned return and a mark that says what was corrected or suspect. Undoing a cleaning means changing one
rule and rebuilding in a minute. Another vendor or market is added in the same form.

**Time scale: one day for the long history, the hour as a promising addition.** Agreement between the links measured and those of the
next six months, market removed (120 large American stocks, 2020-2026):

| Past used | By week | By day | By half day | By hour |
|---|---|---|---|---|
| 3 months | 0.245 | 0.486 | 0.527 | **0.591** |
| 1 year | 0.449 | 0.598 | 0.619 | **0.635** |

The hour is better on all 20 dates, above all when the past is short: three months by the hour are worth a year by the day. It reveals
new links sooner. But Tiingo has no hourly price before 2017: no 2008, and only stocks alive today here. So: days to learn, hours as a
second source once the daily model is settled. Between markets that are not open together, two days are added up.

**Years: all of them.** One nuance: learning on 2004-2009 alone did as well as from 1997 (0.1801 against 0.1799). More years are kept
for the variety of crises, not because a gain was measured.

**Kept for judging, never for learning**
| Kept | What it proves | Weakness |
|---|---|---|
| The years after the learning period | The model works on the future | 2014-2026 was looked at many times: it describes, it proves nothing |
| One company in five, in each market | It understands new companies | Same days, same crises |
| The other market: China for a model learned on America, and the reverse | What was learned is general | Followed at each training; one model without China is always kept |
| Groups of stocks of Europe, Japan and Asia-Pacific (K. French) | Final test, opened once | Groups, not stocks; same world crises |
| Every month after December 2026 | The only true proof | Slow |

**Other sources, none bought**
| Source | What it adds | Price | Opinion |
|---|---|---|---|
| [FinanceDatabase](https://github.com/JerBouma/FinanceDatabase) | Names, sectors, countries of 120,000 listings | Free | Used |
| [Chinese stocks since 1990, about 350 dead](https://github.com/HongyuMaaa/Stock) | The years and the dead that Tiingo lacks | Free, right of use to check | To examine first |
| [Sharadar](https://www.findmymoat.com/tools/sharadar-nasdaq-data-link) | America since 1998, dead included | About 270 $ a year, to confirm | **Best value**: it fills the hole of 2000 and 2008 |
| [Norgate](https://norgatedata.com/stockmarketpackages.php) | America since 1950, dead included | About 790 $ a year | If older crises prove useful |
| [EODHD](https://eodhd.com/financial-apis/delisted-stock-companies-data-2) | World, dead included, mostly from 2000 | To ask | Only source here for Europe and Japan |
| CRSP, EUROFIDAI | The reference in America, in Europe | Universities | If you have access |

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
9. **Judged on a market never seen**, at each training (table below).
10. **When data or training change**, the reference models and the tests concerned are run again; old answers stay visible in
    [TESTS.md](TESTS.md).
11. **Counted before it starts** in [trials.csv](trials.csv).

**Does it carry over?** Models trained on America only, never on a Chinese price (52 dates in America and 54 in China, 2014-2026, 500 stocks
each; the more negative, the better the links are foreseen):

| Error against PCA | America | China |
|---|---|---|
| Linear model | -0.024 | -0.020 |
| Attention network | **-0.043** | **-0.033** |
| Textbook VAE | +0.035 | +0.023 |

What is learned in America holds in China, in the same order of models. Of the lead of the network over the linear model, three quarters carry over (0.018 to
0.014, t of 13 and 11). **The network needs many stocks at once**: with 110 to 328 stocks per date instead of 500, the same models on the same
years had less than half of this lead, in both markets (0.008 and 0.004).

**How often to train again?** Rarely. On 2022-2026, a network that learned before 2010 keeps 98 % of the gain of one that learned before
2022, in America as in China. Once a year is ample; each month, week or day would be paid for nothing. What must be refreshed is the
input: links each month. *Limit*: seen by letting models age, not by training each month; to confirm with the next paid runs.

**Quick tests and long tests.** Quick: no training, a minute or so, run at once, to find errors, causes and leads. Long: all the stocks, all the
periods, three draws, run in groups with your agreement, and the only ones that decide. A quick test can bury an idea only if its reason is
understood.

## 8. How we judge
**Too many criteria decide nothing, and some contradict each other**: the highest return and the lowest volatility never choose the same model. So
one measure decides at each level, and the others explain.

| Level | What decides | Why this one |
|---|---|---|
| Model of risks | **Error of forecast on the links** | The only one precise enough: it tells two models apart in ten years |
| Portfolio of stocks | **Volatility and great falls**, same rules for all | It is what links can change |
| Whole project | **Sharpe ratio**, corrected for the number of trials, with no deeper fall than the fixed mix | It joins return and risk; cash or bonds then set the level of risk |

The Sharpe ratio is the aim, but a poor judge of models: to tell apart two portfolios that differ by 0.1 takes about 77 years. Choosing a
model on it means choosing luck. **The numbers of risks and of stocks are not aims**: they are results, to be read. Costs are always
taken off.

All the measures are given each time, in the order below. *To beat* comes from the last study (2014-2026, before the failed companies were
added).

| Measure | What it tells | To beat |
|---|---|---|
| **A. Risks found** | | |
| Forecast error on the links that remain without the market, 49 industries, size, value and momentum | **Decides stage 1**, with the same error on all links: does it see beyond what is known? | PCA at the right sizes and linear model, t > 3 |
| Same error, hidden companies | It is not memory | Same |
| Same error, the other market | It is general | Same |
| Sleeping risks found in invented markets | It remembers | PCA over the whole past |
| Risks that resemble nothing known | Number of common movements, known ones removed, that exist again the next year and among hidden companies | More than PCA |
| Known groups found | Share of the moves of 49 industries rebuilt the next year: the more, the better | PCA with as many risks: 44 % with 64 |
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

**Known groups: as many as possible.** Finding more industries never harms the forecast once each risk has its right size (section 2): the two aims do
not fight. The opposite was written here before; it came from a PCA with wrong sizes.

If a network does not beat the simple model, we say so and decide together.

## 9. Priorities
From the most general to the most particular. A line is worked on only when those above are settled or blocked.

| | Question | What we know | What to do | Cost |
|---|---|---|---|---|
| 1 | **Can a network find better risks than simple methods?** | Yes on past tests (12 % better than the linear model), three quarters of it kept in China; room from 28 to 73 % | Section 10 | Paid |
| 2 | **Does it make a better portfolio?** | Not with risks spread evenly. Room exists for a portfolio that chooses its stocks: see below | Measure each model on both portfolios, with and without limits | Free |
| 3 | **Can a model remember sleeping risks?** | No network does | Give it, next to the recent links, those of the whole past and of old crises | Paid, small |
| 4 | **Stage 2: stocks, bonds, cash** | No choice of stocks softened 2008 in America: this stage is the only shield | Can start without waiting for 1 to 3 | Free |
| 5 | What creates the false links of the network? | In invented markets, those it invents are half as large again as those of the linear model. The descriptions of stocks are not the cause (removing them leaves as many) | Look at the smoothing between stocks, and at the length of the past | Free |
| 6 | Does learning on China, then on other assets, help? | Rules carry over from America to China | An arm of section 10 | Paid |
| 7 | Dead companies before 2009 | Missing for 2000 and 2008 | Buy Sharadar? | 270 $ a year |
| 8 | Add hours to days | Better, history short | About 3,000 stocks to download, after the main list | Free, slow |
| 9 | Does learning first on invented markets, or on known groups, help? | 3 % better, but learned longer | Equal lengths | Paid |
| 10 | Judge risks on falls rather than on ordinary days; balance the worst days | Links rise in falls; the slow slide of 2008 hardly shows from day to day | Quick test to write | Free |
| 11 | Train again each month or year | Ageing is slow | Confirm on the way | Paid |
| 12 | Other funds, currencies, small foreign lines | Not used yet | Download after the rest | Free, slow |
| 13 | Who checks the agent? | It judges its own work badly | A fresh agent reviews each important result | Small |

**Questions 1 and 2 decide whether the project goes on in this form.** If the network finds better risks but no portfolio gains from them, stage 2 and
a simple model are enough, and we must say so.

**What would perfect links bring?** Before trying to foresee links better, one may ask what a perfect forecast would be worth. The simulation: every
three months from 2003 to 2026, we build the portfolio that moves least given the links and volatilities, twice. Once with the links of the past
two years, what anybody can know. Once with **the true links of the next year, which we read in the future**. The gap is the most that
a better model of links can bring with this way of building. It is not a strategy, and its returns mean nothing, since the future was read.

| Volatility of the portfolio, average of three draws of stocks | Past links | True links | Gain |
|---|---|---|---|
| **America, 500 stocks, 5 % at most in each** | 17.7 % | 13.4 % | -24 % |
| Choice among 200 stocks | 18.3 % | 16.4 % | -10 % |
| Choice among 1,500 stocks | 17.6 % | 11.0 % | **-38 %** |
| No limit per stock | 17.2 % | 12.8 % | -26 % |
| 1 % at most | 21.0 % | 18.8 % | -10 % |
| 0.4 % at most | 21.6 % | 21.1 % | -2 % |
| Same risk from each stock instead of least movement | 19.6 % | 19.3 % | -2 % |
| Selling short allowed | 15.9 % | 7.9 % | **-50 %** |
| China, 150 stocks | 24.4 % | 20.0 % | -18 % |
| America, 150 stocks, same dates | 19.1 % | 15.3 % | -20 % |

- **The more stocks to choose from, the more links are worth.** Only about 45 stocks end up with a weight that counts, but this is the result of
  the choice, not a reason to look at few.
- **The limits**: 5 % per stock costs little; 1 % or less kills the gain; buying only halves it.
- **2008**: the fall stays between 54 and 70 % in every case that only buys. In 2020 it goes from 37 to 23 %, in 2022 from 39 to 10 %.
- **Critical point**: with the links known today, this portfolio of 45 stocks is no better than equal weights (return over volatility of 0.56
  against 0.55) and fell more in 2022 (39 % against 27 %). It is the right instrument to tell models apart, not yet the product.
- *Limits*: 2008 is seen in America only, with nearly no dead company of that time; no costs; one way of building.

## 10. Next experiment (nothing trained yet)
**Hypothesis.** A network that reads the past prices of all stocks finds common risks that simple methods miss, in a market it never saw as well,
and a portfolio that chooses its stocks with them moves less. **It would be refuted** if its error is not below that of the two simple rivals, in
both markets, or if the volatility of the portfolio is not lower in three periods of four.

**Already done, free.** Networks trained earlier were tried on invented markets and on China:

| Invented markets: share captured of what can be known | |
|---|---|
| PCA with 10 risks | 94 % |
| Attention network | 93 % |
| Linear model | 91 % |
| Textbook VAE | 86 % |

PCA wins there because these markets are made of neat blocks, its ideal case; on real stocks it is far behind. Such markets are thus good to find what a model
cannot see (sleeping risks, very small groups), not to rank models. **To do before paying: invented markets less neat.**

**Proposed runs**, one change at a time, same steps, three draws, forward in time, judged on America and on China:

| Run | What it tests |
|---|---|
| Rivals: PCA with the right sizes and a fading memory; linear model | A fair opponent. PCA was too weak until now |
| A. Attention network, new data file | The reference |
| B. A + links of the whole past and of old crises as input | Memory of sleeping risks |
| C. A + China in the learning data | Does variety help both markets? |
| D. The best of B and C with a layer of risks, each one's size learned | The map of section 2, straight from the model |

The first study cost 9.30 $ of the 10 $ allowed: these runs need a new budget. The price will be measured on a short run, then
submitted to you.

## 11. What became of the first philosophy
[strategy_philosophy.md](strategy_philosophy.md) is kept as written. It was the starting point; several of its figures had no source.

| Principle | Verdict | Why |
|---|---|---|
| Diversify risk, do not predict returns | **Kept** | Forecasts of returns from prices did not pay their costs |
| Let the data reveal the risks | **Kept** | Section 2 |
| Map of exposures, continuous, many risks per stock | **Kept, and required** | A network that only gives links must also give this map |
| Memory of sleeping risks | **Kept as an aim, method refuted** | The equal average over the whole past is worse than a fading memory; and no network remembers. Priority 3 |
| Industry risks stable above 0.90, styles with half-lives of 25 months | **No source found** | Measured: the first five risks keep 79 % of their size after a year, the next five 57 % |
| Prices to discover, accounts to interpret | **Kept** | Section 3 |
| The VAE finds the number of risks by itself, about 80 | **Refuted here** | It kept 2 risks of 64 and came last. Other VAE variants did as well as the linear model or better |
| Same contribution from each risk, so large bets on weak risks | **Refuted in this form** | Weak risks are mostly noise (3 to 17 % of their size remains), and one cannot hold them alone when only buying |
| Diversify between risks, and between stocks in each risk | **Kept** | |
| Model of risk and opinion on returns kept apart | **Kept** | |
| Complexity must earn its place | **Kept** | Charter, rule 7 |
