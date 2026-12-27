# Finding and balancing the latent risks of stocks: model and protocol (DVT)

**What this document is.** The exact description of the model that we want, of the way we want to build it, and of every test that will
choose it. It is written to the standard of a research paper: each statement has a definition, a measurement with its period, market and
number of stocks, a reference, or the label *hypothesis*. It says what holds today, not how we got there: each discussion rewrites it.
Rules that do not move: [CHARTER.md](CHARTER.md). Every test, its answer, and every choice still open: [TESTS.md](TESTS.md), written by a
script. Older versions are in git.

| Section | Content |
|---|---|
| 1 | Question and hypotheses |
| 2 | Definitions: link, risk, map, awake, asleep; what is known of them |
| 3 | Why prices only; is deep learning the right tool? |
| 4 | Stage 1: the model, its memory, its training, its portfolio |
| 5 | Stage 2: stocks, bonds, cash |
| 6 | Data |
| 7 | Rules of comparison |
| 8 | How we judge; how the error is computed |
| **9** | **Open questions, in order** |
| **10** | **What the first trainings settled, what remains to train** |
| 11 | What became of the first philosophy |
| 12 | What may be wrong; references |

## 1. Question and hypotheses
Two stocks can belong to different sectors and countries and still fall together. Whoever spreads money over known categories may
hold the same hidden risk ten times. **We draw, at a given date, the map of the exposure of every stock to every common risk that prices
reveal, then build a portfolio whose own map is even.** We do not forecast which stock will win.

| | Hypothesis | What would refute it | State |
|---|---|---|---|
| H1 | The map is real: the risks drawn at a date exist on days, and among companies, that did not serve to draw it | No better than a map drawn from shuffled returns | **Shown** (section 2): 53 of 60 risks for the best network, 34 once industries are removed; shuffled: 0 |
| H2 | A deep model draws a better map than the best simple method | Difference of error not below zero, or lost in the other market | **Shown for the map**, by a count (53 real risks against 43) and by a fairer measure (24.0 % of the moves of other companies told, against 20.9 %), 28 dates of 28; for links as well, China included. **Not shown for the portfolio**: with the links of the linear model its volatility is the same |
| H3 | A model can keep the memory of risks asleep, and it helps when they wake | No gain in the falls that follow | **Refuted in the form tried**: a register of risks two to ten years old adds no more than a few more risks of the present, falls included |
| H4 | An even map means smaller losses, at equal volatility | No better than equal weights, or than a map whose axes are drawn at random | **Not shown, with any of our models**: the market is 97 % of the risk. **Reopened**: these tests left the market apart and forgot the second half of the aim, a small total risk. With both, the result depends less on the state of the market. At an equal share of the market, asking for more evenness between latent risks changes nothing measurable (2005-2026, 2010-2026). Section 4 |
| H5 | Moving between stocks, bonds and cash limits the great falls | No better than a fixed mix of the same average shares | Falls cut by a third to a half, **but no better Sharpe ratio over 1954-2025**; better than a fixed mix in 1996-2026, not over 1954-2025: section 5 |

H4 is the heart of the project. Evenness *between latent risks only* fails, for a reason now measured: **latent risks are real, but small beside the market**. What works is a *budget of market*: a balance between the market and all the rest; spreading that rest more evenly among latent risks adds nothing that we can measure. So the question has become: *what is a true map good for?* To say what one holds, to follow the index with fewer stocks, and to lower the risk outside the market of a short list (5 % with 30 stocks, 1 % with 300). What brought us nearer to the S&P 500 is
a network that starts from its weights and has no map (section 4). The project thus has two results that do not yet meet.

## 2. Definitions, and what is known of them
At date *T*, the return of stock *i* on day *t* is written

`r(i,t) = b(i) · m(t) + Σk B(i,k) · f(k,t) + e(i,t)`

*m* is the market; *f(k)* the daily move of common risk *k*, of variance *s(k)*; *B(i,k)* the exposure of stock *i* to risk *k*; *e* what is proper to
the company, which holding many stocks dilutes.

- **Map**: the table *B*, one line per stock, one column per risk. An exposure can be positive or negative; a stock carries many.
- **Strength** *s(k)*: how much the risk moves now. **Awake**: beyond chance now. **Asleep**: near zero now, beyond chance once. The
  exposure and the strength are two things: a risk that falls asleep keeps its line of exposures and only its strength goes to zero.
- **Link**: correlation of the daily returns of two stocks. 1: always together; 0: unrelated. Map and strengths give all the links; the
  opposite is not true, since **the axes can be turned without changing any link**. Two maps can thus describe the same market. A
  fixed rule chooses the axes: each risk touches as few stocks as possible (varimax).
- **Volatility**: usual size of the moves of one stock. **A link does not contain it, on purpose**: two calm stocks and two agitated ones can have the same link of 0.5. The risk of holding both needs the two: *link x volatility of the one x volatility of the other* (their covariance). The network forecasts the links;
  the volatilities are forecast apart, by a weighted sum of past variances, and joined in the portfolio (section 4).
- **Latent risk**: everything the model finds is latent; names come afterwards.

**Are the risks real, and are they more than industries?** [identity.py](latent/identity.py), [beyond.py](latent/beyond.py): 28 dates from 2010 to 2026, 1,000 most traded American stocks. A map of 60 risks is drawn, then the companies are cut
in two at random. A risk is *seen again* if the two halves, each alone, tell the same daily move over the **next** 126 days, more than 99 % of the pairs of different risks do on the same days.

| Map of 60 risks | Seen again | Of 120 | Drawn twice, on two halves apart | Seen again once market, sector, fine industry and styles are removed |
|---|---|---|---|---|
| PCA | 40 | 53 | 23 | 21 |
| PCA on returns divided by their expected volatility, as the networks read them | 43 | - | 25 | - |
| Linear model | 40 | 47 | 25 | 23 |
| Attention, 1,000 steps | 46 | 57 | 30 | 29 |
| **Attention, 3,000 steps** (three draws) | **53, 53, 53** | 67 to 73 | 36 to 37 | **34** |
| 64 risks and weak links, 3,000 steps, map read in the model | 54 | | | |
| Returns shuffled in time | | | | 0 |

- **The network finds a quarter more real risks than PCA given the same returns** (53 against 43), and more than the linear model on 28 dates out of 28 (t = 17 to 19; the past years read overlap, so that t is flattering). It is the clearest result of the project so far.
- **It holds in China, whose prices the networks never saw** ([abroad.py](latent/abroad.py), 28 dates, 2012-2025, 383 to 1,000 stocks): 27 to 29 risks of 60 for the three long networks, 24 for the short one, 21 for PCA, 20 for the
  linear model (t = 7 to 10 against PCA).
- **Common risks exist beyond industries.** A map drawn by PCA on what is left after removing about 140 fine industries still has 26 real risks of 60; they hold 8.6 % of the movements left (luck: 2.6 %).
- *What they look like* on 26 May 2026, checked until November ([full list](latent/atlas.md), [beyond industries](latent/beyond.md)): Brazil (banks, oil, aircraft, online shops together); data centres (cooling, electricity, special
  real estate); the home (tools, paint, pools, builders); speculative technology (quantum computers, air taxis, artificial intelligence); China; bitcoin miners.
- *Limits*: most of the 60 have a name that a reader finds at once; "unknown" means absent from 49 industries and the usual styles, not mysterious. Industries are those of today. In the third column the networks have read all the
  stocks before the cut, which favours them; the first is fair to all.
- *Axes*: turned so that each risk touches few stocks (varimax), risks drawn twice, on two halves apart, agree more often than in the order of PCA (25 against 16). This concerns the third column only.

**Is this count the right judge? Not alone.** Five objections: 60 is our choice; a tiny risk counts as much as a large one; two risks nearly alike count twice; a risk asleep during the 126 days is refused by construction; the axes can be turned without changing any link, so that "a risk" is partly a convention.
[share.py](latent/share.py) asks a question free of the first two and of the last: *read the risks on half of the companies, over the next 126 days: which share of the moves of the other half do they tell?* Same dates and stocks, market removed:
| Map | Share told | Once industries and styles are removed as well |
|---|---|---|
| PCA at its best (30 risks) | 20.9 % | 1.7 % |
| Linear model (30 risks) | 21.8 % | 2.0 % |
| Attention, 1,000 steps (60 risks, mean of three draws) | 22.6 % | 2.4 % |
| **Attention, 3,000 steps** (60 risks, mean of three draws) | **24.0 %** | **3.3 %** |
| Names of the stocks exchanged | 0 % | 0 % |

**The network stays first, on 28 dates of 28, but the lead is smaller than the count suggests**: 3 points more than PCA, not "a quarter more". With 15 risks all maps are within 1.6 points: the lead comes from weak risks. Beyond industries the network tells twice as much as PCA, of a small thing. *Limits*: the best number of risks is read on the dates judged, for every map; the size of each map is fitted on days that PCA has already used, which may cost it a little. *Still open*: neither measure sees risks asleep.

**Three kinds of risks found.** Asking every risk to exist in the following months would throw away 2008. Dropping every check would keep every accident.
| Kind | Condition |
|---|---|
| Awake and confirmed | Beyond chance today, again on days not used, and among companies not used |
| Asleep and confirmed | Beyond chance in a dated past episode, and among companies not used *in that episode*. Kept with its dates and its strength at the time |
| Not confirmed | The rest: kept in the register, not used in the portfolio |

**Weak and lasting, or strong and rare: no single memory sees both.** In invented markets (500 stocks, five years, groups of 16 with the same average link of
0.06), a group is seen when it stands out by more than 2:
| Memory | Always there, weak | One day in four | One single quarter, three years ago |
|---|---|---|---|
| Equal average of the past | 6.5 | 7.1 | 6.8 |
| Fading memory, half after a year | 1.6 | 2.1 | **0.1** |
| Library: each quarter apart, its strong movements kept for ever | **0.2** | 0.4 | **13.4** |

**On real stocks this memory has brought nothing so far.** [register.py](latent/register.py): each year 30 risks are written in a register with their stocks. At 95 dates (2003-2026) the map of the day, 60 risks, holds 29 % of the
movements of the next 63 days (34 % in falls). Twenty more directions add:
| Added | All dates | In falls |
|---|---|---|
| 20 more risks of the past two years | 2.31 % | 2.26 % |
| 20 risks of the register, two to ten years old, that moved most in the past 63 days | 2.20 % | 2.18 % |
| The same with the names of the stocks exchanged | 1.50 % | 1.38 % |

Old risks are real (they beat exchanged names) but the present already tells what they know. The library read by a network gets less than 1 % of the weight. An older measurement agrees: links during seven falls (2008-2025, 696 to 871 American stocks) agree at 0.500 with a
fading memory, 0.366 with those of earlier falls alone, 0.501 with three quarters of one and a quarter of the other. *Limits*: only
companies alive through both falls, seven falls, and no fall before 2000 to announce 2008.

**A memory tied to resemblance does better than a memory of names, but not thanks to memory.** [resemblance.py](latent/resemblance.py): each stock is described by 22 figures (agitation, size, momentum, fall from its peak...), and each past day tells how stocks moved with each description, so that 2008 can speak of a company born in
2020. Ten directions drawn from it, added to a map of 60 risks (95 dates, 2003-2026, 1,000 stocks), hold 1.49 % of the movements of the next 63 days, against 1.19 % for the next ten movements of PCA and 0.75 % once descriptions are exchanged. But the *episode* recalled changes nothing: past two years 1.49 %, everything since 1997 1.48 %, past falls
1.48 %, days like today 1.48 %; in falls 1.56, 1.55, 1.54, 1.54 %. What descriptions reveal, the present shows already. *In the weights of the network, probably*: taught without 2007-2009, it does worse in later falls (-10.6 against -12.1 to -14.9) and better outside ([campaign](campaign/INDEX.md)); one draw only.

**How many risks, and how many must be remembered?**
| Common movements beyond chance | 63 days | 1 year | 2 years | 5 years |
|---|---|---|---|---|
| 800 American stocks, mean of 2002-2026 | 8 | 15 | 21 | 32 |

| Distinct risks met among 153 groups of stocks followed since 1927 | 1 year | 10 years | 30 years | 50 years | 100 years |
|---|---|---|---|---|---|
| Real history | 6 | 32 | 54 | 64 | 77 |
| Control: same days dealt at random among the years, nothing is born | 5 | 18 | 31 | 38 | 48 |

- About **6 risks at a time, and at least ten times more over a century**; new ones come faster than chance explains (77 against 48), and they never stop coming.
- The error of the method is large (the control should stay near 6), so only the gap counts. That most risks *sleep and wake* rather than die is **not
  proven**: 78 % are awake less than half of the years, but 77 % in the control as well.
- **These counts are floors.** 153 groups cannot show more than 153 movements, nor anything inside a group. The literature finds even fewer at a time, 4 to 7 on
  windows of one to two years [1]: it counts what is *visible*, not what exists.

**Do combinations of risks make new risks?** Two cases. If a small bank simply adds the risk of banks and that of small companies, nothing is new: two columns of the map say it. If small
banks *also* have a movement of their own, that is one more risk. Measured on America (2005-2025, up to 2,000 stocks, returns cleaned of market, sector, size and volatility, two years in a row above
99 % of random groups):
| Crossings | Groups a year | With a movement of their own | Mean link inside |
|---|---|---|---|
| Two descriptions (small + bank) | 72 | **18** | 0.027 |
| Three (small + bank + agitated) | 61 | **21** | 0.044 |

A quarter to a third of the crossings are real risks, with only three descriptions (11 sectors, 3 sizes, 3 volatilities); part of it may be finer industries hidden in a sector. With countries, age or debts, the total goes **well
beyond a few hundreds**. But they are weak, and the data set a limit: a group is visible only if *size x link* exceeds √(stocks / days).
| Smallest group visible, for a link of 0.05 | 2 years | 5 years | 30 years |
|---|---|---|---|
| 3,000 stocks | 49 stocks | 31 | 13 |

So three things move together: the number of risks, the length of the past and the number of stocks that share the same risk. **More risks to learn asks for more days, not only for more
stocks**, unless the model learns from *other* stocks and years what such a group looks like: the reason to try a network. No number is imposed: 16, 64 and 250 are
compared, with all the companies and with a quarter of them (section 10, pilot).

**More risks do no harm if each has its right size.** (America, 900 stocks, 2008-2025, share of next year's links explained)
| | 10 risks | 64 | 250 |
|---|---|---|---|
| PCA as it is | 21.9 % | 16.7 % | 14.7 % |
| Sizes learned on the past | 27.1 % | 27.7 % | 27.7 % |

Measured along the directions of last year, the first five risks keep 79 % of their size, the 11th to the 20th 34 %, those beyond the 65th 3 %. This
mixes two causes that we do not yet separate: risks that weaken, and directions badly estimated. Beyond twenty *linear* risks the gain is nil.
A perfect forecast would reach about 73 %, a ceiling that also contains what nobody can foresee: it is not the room left for a model.

**Known groups are combinations of risks, more and more so as risks are finer.** (America, 1,000 stocks, 2005-2025, following year)
| Risks found | Industries explained above half by the nearest risk alone | By all the risks together | Risks close to one industry |
|---|---|---|---|
| 10 | 8 % | 18 % | 36 % |
| 30 | 11 % | 34 % | 18 % |
| 64 | 13 % | 46 % | 10 % |
| 150 | 14 % | 59 % | 5 % |

So a known group is looked for among **combinations**, never one risk for one name. A risk that resembles nothing is not a discovery by itself, and the count of
"new" risks is given with the share explained by all known groups together. In a first map of 30 risks (1,500 stocks), 24 existed again the next year, of which
6 were less than half explained by the 174 groups that we know.

**How small a group can prices show?** It depends on the model more than on prices: in invented markets of 600 stocks, PCA with 64 risks sees groups of 4 stocks
from a link of 0.1, the attention network from 0.4 only. And with fewer false links (0.023 against 0.041). Networks thus miss small groups that prices do show.

## 3. Why prices only, and is deep learning the right tool?
**Prices.** They are daily, without delay of publication, and hold what moves investors. They say little about future *returns*, something about
*risk*, which lasts. A weakness that has never moved prices is invisible: stage 2 and the limits per stock are there for that. That naming risks with accounts would
balance portfolios better is **neither shown nor excluded** (1973-2025: a gap exists, never tested in pairs).

**Deep learning is a challenger, not a premise.** What the literature shows:
| Source | Result | For or against |
|---|---|---|
| Small network on daily returns of 1,000 American stocks, 2000-2024, buy only [2] | Volatility 11.9 %, against 12.4 % for DCC and 12.6 % for the best shrinkage | For, modestly. It corrects sizes and finds no new direction |
| Autoencoder against PCA, 100 stocks, 1980-2019 [3] | 3.22 % a month against 3.27 %; more layers do not help | Rather against |
| Regression on past covariances with shrinkage, 1,500 stocks [4] | 8.9 % against 9.8 to 10.4 % for DCC | Against: a strong simple rival |
| Autoencoder with characteristics [5] | Common moves explained: 12.6 %, against 13.3 % for its linear rival; better only on returns | Against, for risk |
| Exposures that follow the state of the market [6] | PCA needs five more risks to do as well | For exposures that change, not for depth |

- **Against**: many stocks but few independent crises; the axes of a network are not unique; most published gains concern returns.
- **For**: one network, trained once on all markets and years, can draw the map of any date without starting again, and learn how risks appear.
  PCA starts from nothing at each date. This is the only advantage specific to our aim, and it is untested in these sources.
- **What will decide**: the ladder of section 10, from PCA to attention, each step adding one idea. Depth is kept only if it beats the best simple step.

## 4. Stage 1: the model
**One model for all markets and all years, applied to a date.** It learns once how prices reveal risks; at date *T* it reads the past prices of all the stocks
that can be bought and gives:
1. the **map** *B(T)*, stocks by risks;
2. the **strength** of each risk today, zero or more: zero when it sleeps, never negative (only an exposure has a sign);
3. what is proper to each stock.

A later date changes the strengths, and slowly the exposures. A network with a layer of 64 risks, the weak links being kept beside it, now gives this map directly, with links as good as those of the best network (section 10).

**Does it forecast? No: it describes date *T*, and the future is its examiner.** Every map is measured on past days, and a map that fits its own days perfectly may be
pure luck. Two ways to examine it, both without any forecast of returns:
- *hidden days*: some days of the same period are hidden, and the map must explain them. This is the map of the present, strictly;
- *following days*: the 63 days after *T*. This also asks that the map last, which matters since the portfolio is held.

Both were tried: learning from hidden days or from following days gives the same links (section 10). We keep the following days, the simplest.

**Memory.** *Today, recent links only.* The two other inputs that we wanted, links of the long past and a library of episodes, were tried and brought nothing (section 2). A memory attached to the name of a company
fails: a bank of 2008 may have changed, a new one has no past. **It must be attached to resemblance**: which stocks behave today like those that fell
together then. Today, networks read five years at most, so that 2008 left their sight in 2013; within these five years only PCA sees a strong group asleep for
three years (link of 0.4), and new groups of six months are missed by all.

**Freshness.** Links three months old lose 5 % of their value, a year old 14 % (500 stocks, 2005-2026): they are measured again each month.

**Volatility of each stock.** Forecast apart, by a weighted sum of its past variances, from the last days to the last years. It matters more than the links, 1.5 to 2 times: known perfectly it would lower the volatility of the portfolio by 20 %, perfect links by 10 % (70 dates, 2010-2026, 500 stocks; the two ceilings are not strictly comparable). The weighted
sum already lowers it by 4 % against the past year, more than the step from the linear model to the network, and a network does no better ([G28, G29](gap/INDEX.md)).

**What is learned, in order.** (a) *First lessons, optional, tested on equal terms*: invented markets where we know the answer, known groups, or both. Not tried yet at equal length: factor D of section 10. (b) *Real stocks without any label.* (c) *Check on known groups*, as combinations.

**Portfolio.** With *x* the weights, each multiplied by the volatility of its stock, the weight of risk *k* is `(B'x)(k)² · s(k)`; the market is shown beside them. **Saved at each training and
each date**: the map of the stocks, the map of the portfolio when built, and the same three months later.

![Map of the stocks and of three portfolios](latent/portfolio_map.png)

**First test of the idea, with the simplest map** (PCA, 30 risks; America, three draws of 500 stocks, 2003-2026, rebuilt every 63 days, 5 % at most, no costs):
| Portfolio | Risks that weigh, when built | 3 months later | Market, % of risk | Volatility | Return / volatility | Fall in 2008 | 2020 | 2022 |
|---|---|---|---|---|---|---|---|---|
| Same risk from each stock | 9 | 8 | 99 | 19.7 % | 0.67 | 55 % | 40 % | 22 % |
| **Even on the map** | **30** | **27** | 97 | 19.6 % | 0.69 | 53 % | 39 % | 21 % |
| Even on a map with random axes | 11 | 10 | 96 | 19.5 % | 0.68 | 55 % | 40 % | 23 % |
| Exposures as near zero as possible | 15 | 13 | 100 | 21.5 % | 0.64 | 58 % | 41 % | 24 % |
| Even, market counted as one risk | 13 | 12 | 39 | 21.2 % | 0.37 | 62 % | 35 % | 27 % |
| Least movement of the whole | 12 | 11 | 66 | 17.6 % | 0.59 | 58 % | 35 % | 21 % |

- **The vision can be built.** A portfolio that only buys can be even on 30 risks, and it still is three months later. The map says something true.
- **It does not protect yet.** Nothing separates it from equal weights (t = 0.8). Once 200 stocks are held, the market makes 97 % of the risk; being even on the
  other 3 % changes little.
- **Counting the market as one risk among others is worse when the total risk is left out**: to escape it, the portfolio takes 18 odd stocks, and falls more.
- *Consequence*: either a better map finds large risks that PCA hides in the "market", or protection comes from stage 2. This decides the value of
  stage 1. *Limits*: one kind of map, America, few dead companies before 2014.

**Should every risk weigh the same, or according to its impact?** "Even" already counts the impact: the weight of a risk is its exposure squared times its strength, so that a strong risk
gets a smaller exposure. Six aims were compared on the same map (three draws, 2003-2026):
| Aim | Volatility | Return / volatility | Fall in 2008 | Worst tenth of quarters |
|---|---|---|---|---|
| Same exposure to each risk, whatever its strength | 20.0 % | 0.68 | 54 % | -14.3 % |
| **Same weight for each (kept)** | 19.6 % | 0.67 | 52 % | -14.4 % |
| Same weight on the days when the market falls | 19.7 % | 0.69 | 53 % | -14.1 % |
| Less weight for risks that grow in falls | 19.6 % | 0.67 | 53 % | -14.4 % |
| Weight in proportion to strength | 19.9 % | 0.67 | 55 % | -14.5 % |

No difference that counts (t from 0.1 to 1.5), for two reasons: the market makes 97 % of the risk, and **the harm of a risk hardly repeats**: those that grew on the bad days of the past two years are
not those that grow in the next three months (correlation 0.06).

**The market: nothing to find, but one of the risks to balance.** No model is needed to see it, and a map is judged without it. A portfolio is judged with it: left apart, it keeps 98 % of the risk and there is nothing to balance; and with bonds and gold, it is what tells how much of each class to hold. Judged on what is left without it ([G16](gap/INDEX.md): lists of 30, 100 or 300 stocks among 500, 2010-2026):
- *the least latent risk* beats the same risk in each stock by 5, 4 and 1 %; with a false map (names exchanged) it loses 5, 3 and 1 %. The map tells the truth, and is worth less as stocks are added: many stocks spread latent risks by themselves;
- *evenness alone* raises this risk by 19 % with 100 stocks: one bets on small risks to make them weigh. Hence the second half of the aim.

**The aim in full, as the founding text writes it: equal shares of risk, market included, and a small total risk** (least *log variance - a x entropy of the shares*). A stock always carries risks, and exposures of opposite signs offset one another: an airline and an oil company, held together, lose less to the price of oil than either. The first half
spreads what is left, the second keeps it small. *Latent* means every common risk that the model finds, named or not. Measured ([G19](gap/INDEX.md), 500 stocks, after costs, 2010-2026, portfolios brought to the same volatility):
| Mean gain in quarters when stocks... | lose 5 % (6) | gain 5 % (32) | others |
|---|---|---|---|
| S&P 500 | -7.5 | +4.9 | +0.6 |
| Balanced, market apart | -7.4 | +4.4 | +0.5 |
| Small total risk only (a = 0) | -3.7 | +3.2 | +1.1 |
| **Balanced, market among the risks** | **-2.1** | +3.1 | +1.5 |
| Small total risk only, with bonds and gold | +0.4 | +2.9 | +1.4 |
| **Balanced, with bonds and gold** | **+1.4** | **+2.6** | **+1.7** |

Worst year -3 % (index -18 %), return 11.0 % for 12.7 % of volatility (14.2 and 17.1 %), Sharpe ratio 0.77 against 0.78. **With this first rule two thirds of the calm come from the small total risk; balance adds the rest, since 2014 only** (nothing in 2005-2013, with the links of the linear model). Given the latent risks of other stocks, the same rule loses 0.18 of Sharpe ratio (95 %: -0.02 to +0.34), but it also trades twice as much: this does not isolate the map. *Not explained*: least movement falls by 58 % in 2008 in the first test above (random lists, no costs) and by 35 % here (500 most traded), so that the two tests cannot be compared.

**Where does the calm come from? Mostly from the share of the market.** ([G30](gap/INDEX.md), same accounts, new volatility.) The formula is compared with a rule that does not ask for evenness and only brings the share of the market to the same level:
| | Sharpe, 2005-2026 (linear links) | 13 quarters of loss | Sharpe, 2010-2026 (network) | 6 quarters of loss | Market among the risks |
|---|---|---|---|---|---|
| Formula | 0.56 | -3.4 | 0.76 | -3.5 | 74 %, 64 % |
| **Evenness not asked, same share of the market** | 0.54 | -3.5 | 0.76 | -3.1 | 75 %, 64 % |
| Neither | 0.56 | -4.6 | 0.72 | -6.0 | 93 %, 90 % |

The two first lines cannot be told apart. *This does not refute the aim*: a budget of market is a balance, between the market and the rest. It says that pushing the evenness of the rest further is neutral. *Limit*: once the share of the market is fixed, the rest is already fairly even by itself (3.6 risks count, 4.1 when asked, 1.7 with neither): the test cannot credit the one without the other. The gain in falls is recent: nearly nothing in 2005-2013 (-4.2 to -3.9), large since 2014. The balance built lasts: 64 % of market when built, 56 % three months later (network); 74 and 60 % (linear).
*Consequence*: the market is best balanced by assets that do not follow it, not by odd stocks (section 5).

**How many stocks, and which weights?** ([G23, G24](gap/INDEX.md), same accounts.) Latent risks are of very different width: 9 companies that count in the narrowest fifth, 91 in the broadest, and narrow ones last as well. Balance alone would hold each risk through five companies, with 94 % of the money in ten stocks (Sharpe ratio 0.54). A flat limit repairs this but takes the place
of the model: at 2 % per stock, 94 % of the money sits at the limit. **Kept: a price on the risk of the companies themselves**, least *log variance - entropy of the shares + 0.5 x log(sum of the squared own risks)*, under the limit of 5 % of the charter. Each stock has its own weight; 136 are held, 70 count, the ten largest make 26 %, each risk is held through 47 companies, and the
volatility that comes from the companies is 1.5 % a year, against 1.9 % with the limit of 2 %. Sharpe ratio 0.75 against 0.77, quarters of loss equal: a tie, kept for its meaning. More stocks still (115 that count and beyond) bring back the index.

**Who chooses the weights?** Today two pieces: a network that finds the risks, then this formula, solved at each date. The network knows nothing of the weights. The next model joins them: one body draws the map, and steps of this very formula, learned, turn it into weights; links and portfolio teach it together (section 9, question 1c).

A sale can follow a change of volatility or of links, never the price alone.

**What the eve of a great fall told.** Eight falls, 2000-2025, 1,000 most traded American stocks ([falls.py](latent/falls.py)). The map of the eve held 25 % of the differences between stocks during the fall, beyond their market link and
volatility (luck: 6 %; ordinary days: 24 %). So it did tell which stocks would fall together. But what hurts is the common part: stocks lost 27 % on average, and in 2007-2009 the calmest fifth lost 48 % when all lost 57 %. **No choice
among stocks escapes such a fall; 2008 was not a sleeping risk that a better map would have shown** (few of the companies that died are in the file).

**Why evenness between latent risks only cannot protect, in one figure.** Seen through the best map, the market makes 95 % of the variance of the S&P 500 (2010-2026) and the 60 latent risks 4 % ([X-ray](gap/INDEX.md)). Removing them all, were it free, would lower its volatility by some 2 %.
The share grew to 8 to 11 % since 2024, carried above all by the makers of machines for chips and by the group Amazon, Meta, Alphabet: 4 to 5 % of volatility at stake. The sixty risks together follow 65 % of what the index does beyond the market over the
next 60 days (8 % with the names of the stocks exchanged): the space is real, small beside the market.

**Nearer to the index: a network without a map.** An even portfolio starts from nothing and holds small companies, which lagged for ten years: that, and not the models, was the gap with the S&P 500. Starting from the index
instead ([gap study](gap/INDEX.md)), a network reads prices and the weights of the index, and learns on past quarters to lower *variance + 2 x variance of the distance to the index*:
| After costs, 5 % at most per stock, some 360 stocks | Return | Volatility | Sharpe | Fall |
|---|---|---|---|---|
| S&P 500, 2010-2026 | 14.2 % | 17.1 % | 0.78 | 34 % |
| Network learned before 2010 (mean of three draws) | 13.7 % | 14.6 % | 0.85 | 33 % |
| S&P 500, 2005-2026 | 10.9 % | 18.9 % | 0.55 | 55 % |
| Network learned before 2005, frozen (mean of three draws) | 10.5 % | 15.3 % | 0.61 | 45 % |
| **As if lived**: learned again before 2010, 2014, 2018, 2022 | **10.5 %** | **14.6 %** | **0.64** | 45 % |
| *S&P 500, 2014-2026* | 13.7 % | 17.1 % | 0.72 | 34 % |
| **As if lived, 2014-2026** | **12.0 %** | **13.5 %** | **0.77** | **27 %** |

The volatility is lower in every period and every draw; the gain of Sharpe ratio is not proven: the interval of the account as if lived, +0.01 to +0.18, does not survive the number of settings tried (some 310). Learning again every four or five years helps in the three draws. The second use of links: some 62 stocks follow the index at 2.2 to 2.3 % a year, against 2.5 % for 54 chosen by sectors; there, PCA is
as good as a network. This network lowers its share of the market, and carries more latent risk than the index, not less. Since 2014 it leaves 1.7 points of return a year to the index.

## 5. Stage 2: stocks, government bonds, gold
**Kept: a rule.** Each asset in inverse proportion to its volatility, stocks three times more. The first idea, a small network that learns the shares of stocks, bonds and cash, was tried and did no better. What guided it still holds:
- **Simple**, because 16 falls of more than 20 % in a century are few examples.
- **It measures risk each day, it does not announce crashes.**
- **Cash as well as bonds**: in 2022 both stocks and bonds fell.
- **To beat**: a fixed mix with the same average shares. Rules based on volatility often fail in real conditions, and our first cash
  rule failed in 2023-2026.

**Measured** ([gap study](gap/INDEX.md)). Each asset in inverse proportion to its volatility of the past, stocks three times more: about 58 % stocks, 23 % long government bonds, 19 % gold.
| | Return | Volatility | Sharpe | Fall |
|---|---|---|---|---|
| S&P 500, 2010-2026 | 14.2 % | 17.1 % | 0.78 | 34 % |
| The same with bonds and gold, 3 to 1 | 11.0 % | 9.7 % | 0.97 | 23 % |
| Network of section 4 with bonds and gold, 6 to 1 | 12.0 % | 10.5 % | 0.99 | 21 % |
| S&P 500, 2006-2026 | 11.2 % | 19.2 % | 0.56 | 55 % |
| The same with bonds and gold, 3 to 1 | 10.2 % | 10.0 % | 0.84 | 23 % |
| Network as if lived, with bonds and gold, 3 to 1 | 9.9 % | 8.8 % | 0.92 | 19 % |
| American stocks, 1954-2025 | 11.4 % | 15.1 % | 0.52 | 50 % |
| The same with bonds, and gold from 1975, 3 to 1 | 8.4 % | 8.0 % | 0.54 | 27 % |

- **Which stocks go with them?** ([G31](gap/INDEX.md)) At 2 parts of stocks to 1 and 1, 2006-2026, Sharpe ratio: S&P 500 0.86, balanced formula 0.79, **network that starts from the index 0.95** (2010-2026: 0.96, 0.88, 1.04). For an equal loss in falls the index with more bonds and gold beats the balanced formula: they remove the market more cheaply than a choice of stocks. This holds since 2014; before, the formula was ahead (1.01 against 0.88 in 2006-2013).
  *One exception, 2022*, when bonds fell with stocks: the mixes made of the index lost 16 to 17 %, those of the formula 2 to 9 %. That year stands alone: in the 11 other quarters since 1968 when stocks lost 5 % and bonds fell too, calm stocks gave nothing beyond their smaller link with the market (-0.2 point, [G32](gap/INDEX.md)).
- **What holds over 72 years is the size of the falls, not the Sharpe ratio.** When rates rose (1954-1981) the mix did worse than stocks: 0.25 against 0.41. The good years since 2006 come from falling rates, then from gold.
- Following risk day by day beats fixed shares of the same average in 1996-2026 (0.66 against 0.58), not over 1954-2025; a small network does no more than a rule: with 16 great falls in a century there is little to learn. **We keep a rule, not a network.**
- **Usual protections do no better than fewer stocks** ([G12](gap/INDEX.md), real prices of options, 1986-2026): a put bought each month loses 1.2 points a year against stocks and bills at the same volatility, a call sold 2 to 3 points; a trend rule, which the charter forbids, gains nothing. The market pays because it cannot be
  removed for free: one chooses how much of it to hold. Fewer stocks when measured risk is high is the best line (+0.7 a year), not proven (t = 1.4).
- **More stocks in rises and fewer in falls, without delay: no rule does it** ([G25](gap/INDEX.md), 1937-2026, 16 falls beyond 20 %). Someone who knew every peak and trough would earn 19.2 % a year instead of 10.4, but 12.8 if three months late. Rules that read agitation avoid 16 points of the falls and miss 36 points of the rebounds that follow (first 63 days); faster rules, a
  fast return and the VIX do no better. To follow direction would be to forecast returns, which the project does not do. *Kept*: shares of risk between classes, which buy what has fallen when they are brought back, and a floor under the share of stocks, to be tested with bonds and gold.
- **Shares move with agitation, not with opinions** ([G13](gap/INDEX.md)): stocks between 44 and 65 % nine days in ten. Networks that learn the shares lurch between 0 and 100 %. The network of stage 1, given bonds, gold and currencies that it never saw, keeps steady shares of risk, but brought that of bonds from 23 to 28 % (2008-2013) down to 6 to 12 % (since 2023),
  once they had stopped offsetting stocks.
- A second market helps as well: with a quarter of the risk in China, 2008-2026, same return as the S&P 500 (11.4 against 11.2 %) for 16.0 % of volatility against 19.7 %; dead Chinese companies are missing.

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
| Gold, oil, metals, crops; currencies; real estate | 43 funds, from 2002-2007 | **Yes, as a variant** | Too few to form groups among themselves, but they carry risks that stocks share (oil, interest rates) |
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

**What Tiingo will have given at the end of the download**
| Group | Listings | Of which gone | First year | Daily prices, millions |
|---|---|---|---|---|
| America, large exchanges (done) | 9,833 | 4,128 | 1995 | 32.6 |
| China | 5,264 | 266 | 2000, mostly after 2010 | 16.2 |
| Certificates of foreign companies | 2,116 | 614 | 1980, mostly after 2010 | 6.1 |
| Small companies over the counter | 6,614 | 2,459 | 1972 | 21.1 |
| Foreign lines over the counter | 9,839 | 3,248 | 1983 | 25.9 |
| Funds of bonds, raw materials, currencies, countries, real estate | 132 | 4 | 1980 | 0.8 |
| Cryptocurrencies | 22 | 0 | 2011 | 0.1 |

About 33,800 listings and 100 million daily rows (open, high, low, close, volume, dividends, splits): an estimate of 5 GB. Many of the last lines
hardly trade: number is not information. **Missing**: exchanges of Europe, Japan, Korea and India, bonds one by one, futures, options, the dead before 2009.

**Other sources, none bought.** No product gathers all assets, all regions, the dead and the minute for a private person. (Prices read on vendors' pages, December 2026.)
| Source | Assets and regions | From | The dead | Finest step | Price | Opinion |
|---|---|---|---|---|---|---|
| [LSEG Datastream](https://www.lseg.com/en/data-analytics/datastream-and-macroeconomics) and [Tick History](https://www.lseg.com/en/market-data/data-feeds/tick-history) | All, about 175 countries | 1900s; ticks 1996 | 35,000 and more | Tick | Institutions, not found | **The nearest to the ideal**, out of reach without a university or a company |
| [EODHD](https://eodhd.com/pricing) | Stocks, funds, currencies, coins, raw materials; 60 exchanges and more | "30 years"; dead mostly from 2000 | Yes, incomplete before 2018 | Minute, sure in America only | 20 to 30 € a month | **Best single purchase**: one month is enough to count the missing |
| [Norgate](https://norgatedata.com/stockmarketpackages.php) | America, Canada, Australia; futures, currencies | 1950 or 1990 | Yes, 25,000 | Day | 630 to 790 $ a year, futures 270 | Best for the old dead; Windows only; access ends with the subscription |
| [FirstRate](https://firstratedata.com/b/22/stock-complete-historical-intraday) | American stocks, futures, currencies, coins | 2000 | 7,000, incomplete | Minute | To ask; perpetual right | If minutes are needed |
| [QuantConnect](https://www.quantconnect.com/docs/v2/writing-algorithms/datasets/algoseek/us-equities) | 27,500 American stocks | 1998 | Yes | Tick | Free inside their platform | Data cannot leave it |
| [Chinese stocks since 1990](https://github.com/HongyuMaaa/Stock), [Binance](https://github.com/binance/binance-public-data) | China; coins | 1990; - | 350; ? | Day; second | Free, rights to check | To examine |
| CRSP, Compustat, Eurofidai | America; world; Europe | 1925; 1986; 1977 | Yes | Day | Through a university | If you have access |

Proposal: nothing before the campaign, since America and China are enough to choose the method; then one month of EODHD to test Europe and Japan. Minutes add little to a portfolio
held for months; dead companies and old crises add much.

## 7. Rules of comparison
1. **Every effect is measured with everything else equal.** Same steps, same tuning effort. Several choices may change in the same series of runs if
   the plan lets their effects be separated (section 10).
2. **Same data file, same dates, same companies hidden, same portfolio rules, same costs.** The file is named in the results; if it
   changes, the reference models are run again.
3. **Same effort of tuning**: as many settings tried for the simple model as for the network.
4. **At least three runs** with different random draws, as many for each model. Two models are compared **date by date on the same stocks**: what counts is the interval
   of the difference (blocks of a year), not the spread of each.
5. **Forward in time**: learn until year Y, choose the settings on several earlier periods, never one, leave a gap as long as the forecast, judge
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

**How often to train again?** *Known*: on 2022-2026, a network that learned before 2010 keeps 98 % of the gain of one that learned before 2022, in America as in
China. For the network that gives weights, learning again every four or five years beats never (Sharpe ratio 0.77 against 0.71 in 2014-2026, three draws of three). Every year, half year, quarter or month does no better than every four years: 0.62 to 0.63 in 2005-2026 ([G17](gap/INDEX.md)).

**Quick tests and long tests.** Quick: no training, about a minute, run at once, to find errors, causes and leads. Long: all the stocks, all the
periods, three draws, run together, and the only ones that decide.

## 8. How we judge
**One measure decides at each level, the others explain.** The highest return and the lowest volatility never choose the same model.

| Level | What decides | Why this one |
|---|---|---|
| Map and links | **Surprise of the returns** (below) | The most precise: tells two models apart in ten years |
| Memory | Sleeping risks found again in invented markets, at an equal rate of false alarms; surprise during real falls | The first measure punishes memory: a risk that sleeps on the days judged looks like an error |
| Portfolio of stocks | **Volatility and great falls**, then how even its map still is three months later | It is what the map can change |
| Whole project | **Sharpe ratio**, corrected for the number of trials, with no deeper fall than the fixed mix | It joins return and risk |

**How is the error computed, and do we know the true links? No, nobody does.** We never compare a map with "the true links", which cannot be seen.
1. The model gives, before the days judged, all the links *C* between *n* stocks.
2. On each day judged, each return is divided by its volatility, the same for all models.
3. We ask: *if C were true, how surprising would this day be?* In numbers, `(log det C + y' C⁻¹ y) / 2n`, averaged over days: the likelihood of a bell-shaped law. Two
   stocks said to be linked that part company, or said unrelated that move together, cost points.
4. This score has a proven property: on average, no wrong *C* beats the right one, whatever the noise. The noise of the days is the same for all models and cancels in
   the difference between two of them.

*What it does not do*: say how far we are from the truth (its zero means nothing, **so percentages of it mean nothing either**; we give differences and their
intervals); judge the axes of a map; treat great days fairly, since returns have fatter tails than a bell. Three checks go with it: invented markets, where the
truth is known; agreement with the links measured afterwards; volatility of the portfolios. A model that wins the first and loses the three others has not won.

The Sharpe ratio is the aim, but a poor judge of models: to tell apart two portfolios that differ by 0.1 takes about 77 years. The numbers of risks and of stocks are
results, not aims. Costs are always taken off.

All the measures are given each time. *To beat* comes from the last study (2014-2026, before the failed companies were added).

| Measure | What it tells | To beat |
|---|---|---|
| **A. Risks found** | | |
| Forecast error on the links that remain without the market, 49 industries, size, value and momentum | **Decides stage 1**, with the same error on all links: does it see beyond what is known? | PCA at the right sizes and linear model, t > 3 |
| Same error, hidden companies | It is not memory | Same |
| Same error, the other market | It is general | Same |
| Sleeping risks found in invented markets | It remembers | PCA over the whole past |
| Risks that resemble nothing known | Number of common movements, known ones removed, that exist again the next year and among hidden companies | More than PCA |
| Known groups found | Share of the moves of 49 industries rebuilt the next year by combinations of risks: the more, the better | PCA with as many risks: 44 % with 64 |
| Same map from two draws, and from two halves of the stocks | The axes are not arbitrary | Varimax on PCA |
| **B. Portfolio of stocks** | | |
| Largest fall, volatility, each great fall | **Decides whether it is useful**: a tenth less on average, interval below zero | Linear: 23 %, 11.1 % |
| Independent bets; map when built and three months later | Balance of the risks | Linear: 19.4; random axes |
| Sharpe ratio, and its probability corrected for the number of trials | Return for the risk taken | Linear 0.40; index 0.61 |
| Yearly compound return; 100 dollars after every ten years: worst, median, best | The money | Linear 5.9 %; index 13.3 % |
| Time to recover; worst quarter | What it is like to live with | |
| Number of stocks, largest weight, trades, costs | Can it be done? | Linear: 51 stocks, 0.26 % a year |
| **C. Whole, with bonds and cash** | | |
| Corrected Sharpe ratio and largest fall | **Decides stage 2**: better than the mix, no deeper fall. A probability of 95 % after hundreds of trials would ask for a Sharpe ratio near 1.3: given, not required | Fixed mix with the same average shares |
| Worst ten years; return at equal volatility | Aim of the project | S&P 500 |
| **D. Health of the model** | | |
| Learned numbers, time, price; spread between runs | Does complexity earn its place? | The simplest wins ties |
| With a latent layer: number of risks allowed, used, active per stock | Empty risks, or one risk split in many | |
| VAE: error of reconstruction and distance to the prior, apart | A VAE can look good and say nothing | PCA |
| Learning error against choosing error | Learning by heart | |

**Known groups: as many as possible.** Finding more industries never harms the forecast once each risk has its right size (section 2): the two aims do
not fight. 
If a network does not beat the simple model, we say so and decide together.

## 9. Open questions, in order
From the most general to the most particular.

| | Question | What we know | Next | Cost |
|---|---|---|---|---|
| 1 | **What is the map for, once the market is balanced by other assets?** | The calm comes mostly from the share of the market; more evenness between latent risks changes nothing measurable (G30). Bonds and gold lower that share more cheaply (G31); calm stocks are no shelter of their own when bonds fail (G32) | Two uses left: limits on the latent risks of the network that starts from the index, whose share grew to 8 to 11 % of the variance since 2024; one map for all classes of assets, so that a risk shared by stocks, bonds and gold (interest rates) is counted once | Free, then cents |
| 1a | **What is a steady result, in figures?** | The charter asks for it, but section 8 decides on volatility, falls and the Sharpe ratio: no measure of steadiness was fixed before the tests | Proposed: loss in the quarters when stocks lose 5 %, at equal volatility, and variance shared with the index; the Sharpe ratio must not be lower than that of the same mix made of the index by more than a margin set by the owner | Decision |
| 1b | **Is the network that starts from the index better than buying calm stocks?** | On paper, no: the calmest fifth has the same Sharpe ratio (0.78 against 0.77, 2005-2026), and the return of the market with a fifth less volatility since 1963. In the same account after costs, yes: 0.65 against 0.56, not proven ([G11](gap/INDEX.md)) | Find what makes the gap (neither the limit nor the costs: the speed of renewal, or the stocks chosen from); the real funds of calm stocks (USMV, SPLV), after costs | Free |
| 1c | One model for risks and weights? | **No gain** (G27, three draws, 2010-2026): Sharpe ratio 0.74 against 0.71 for map then formula (-0.06 to +0.12), more lost in falls (-4.4 against -3.1). Its better links come only from 1,000 more steps on the 500 stocks held: a control without any portfolio does as well (138 against 137) | The two pieces stay. The map is to be taught again on the stocks to be held | - |
| 2 | **Which shares for stage 2?** | Falls cut by a third to a half, Sharpe ratio unchanged over 72 years; bonds fail when rates rise; options and trend do no better than fewer stocks | A choice of the owner, not a measurement: how much fall is acceptable? A second and a third market in place of part of the bonds | Free |
| 3 | **How far can the network go?** | A quarter more real risks than PCA in America, a third in China. Seven changes of training or form tried on 27 December, none confirmed ([campaign](campaign/INDEX.md)): small changes of recipe do not pay | Closed until the use of the map is settled: longer training learns by heart, one network taught by others does no better, and the average of several is not wanted and hardly useful | - |
| 3b | A transformer that also reads time? | The network kept is already a small transformer *between stocks*. A variant that reads twenty quarters of each stock **failed its exam** on invented markets: -0.06 when sleeping groups wake, where remembering them is worth 3.5 to whoever knows the true groups ([campaign](campaign/INDEX.md)) | Closed for this design. A larger one is not tried: 117 separate quarters | - |
| 4 | **Memory of rare and strong risks** | For links, a register by name, a library, a memory by resemblance add nothing to the present. For the *size of the worst loss*, past episodes replayed on the portfolio add a little to its volatility, but neither long memory nor strong episodes are shown to be the reason ([G21](gap/INDEX.md)) | Strong awakenings taught in half of the steps: perhaps better in the fall of 2020, not in 2022, worse overall ([campaign](campaign/INDEX.md)): dropped. Left: a ceiling on the loss in each replayed episode | Night |
| 4b | **Hold more of the index? Tomorrow's giants?** | More of the index is a dial, not a gain. 92 % of the 20 giants were in the largest tenth ten years before; small companies renewed each year lose 3 points a year to small companies never sold ([G14, G15](gap/INDEX.md)) | Selling less: a network taught to keep what it holds | Night |
| 5 | Was 2008 a sleeping risk? | **No**: the whole market fell, the calmest fifth lost 48 % | Closed | - |
| 6 | Is the map unique? | **Mostly.** Two draws of the network share 48 risks of 60; two halves of the companies 37 (PCA: 23) | Closed, unless the use of the map asks for more | - |
| 7 | Invented markets less neat | Neat blocks favour PCA | Written ([invented.py](../src/risknet/invented.py)); as first lessons they are not adopted (section 10) | Closed, except as an exam where the truth is known | - |
| 8 | False links of the network | Half as large again as those of the linear model | Smoothing between stocks | Free |
| 9 | Risks measured on falls rather than on all days | Links rise in falls | Two maps, ordinary days and bad days | Free |
| 10 | Hours, Europe and Japan, bonds one by one, older dead | Section 6 | After the campaign | About 30 € |

**Perfect links: what would they bring?** Every three months from 2003 to 2026 we build the portfolio that moves least, once with the links of the past two years, once
with the links of the next year **read in the future**. No model can do this, since those links hold luck that nobody foresees: the gap is a ceiling, out of reach, and
the returns mean nothing.

| Volatility, average of three draws | Past links | Links read in the future | Gap |
|---|---|---|---|
| **America, 500 stocks, 5 % at most in each** | 17.7 % | 13.4 % | -24 % |
| Choice among 200 stocks | 18.3 % | 16.4 % | -10 % |
| Choice among 1,500 stocks | 17.6 % | 11.0 % | **-38 %** |
| No limit per stock | 17.2 % | 12.8 % | -26 % |
| 1 % at most | 21.0 % | 18.8 % | -10 % |
| 0.4 % at most | 21.6 % | 21.1 % | -2 % |
| Same risk from each stock | 19.6 % | 19.3 % | -2 % |
| Selling short allowed | 15.9 % | 7.9 % | **-50 %** |
| China, 150 stocks | 24.4 % | 20.0 % | -18 % |
| America, 150 stocks, same dates | 19.1 % | 15.3 % | -20 % |

More stocks to choose from make links worth more; 5 % per stock costs little, 1 % kills the gap; buying only halves it. The fall of 2008 stays between 54 and 70 % in every
case that only buys (America only, with few of the companies that died).

## 10. The campaign: what the first trainings settled, what remains
**What is settled** ([first trainings](pilot/INDEX.md): 25 models, learned on America before 2010, decided on 2010-2013, checked on 2014-2026 and on China). Surprise of the next 63 days less that of the linear model, x 1,000:
| Model | 2010-2013 | 2014-2026 | China | Real risks of 60 | In China |
|---|---|---|---|---|---|
| PCA | +24 | +21 | +22 | 40 (43 on scaled returns) | 21 (21) |
| Linear | 0 | 0 | 0 | 40 | 20 |
| Textbook VAE | +35 | +74 | +39 | - | - |
| VAE, information 200 times cheaper | -6 | -4 | -3 | - | - |
| 64 risks, 1,000 steps | -8 | -7 | -6 | - | - |
| Attention, 1,000 steps, three draws | -7 to -10 | -8 to -13 | -2 to -8 | 46 to 47 | 24 (one draw) |
| **Attention, 3,000 steps, three draws** | **-11 to -15** | **-15 to -17** | **-8 to -12** | **52 to 53** | **27 to 29** |
| 64 risks and weak links, 3,000 steps | -13 | -16 | -12 | 52 | 28 |

1. **Attention first, then length of training**: attention brings 8 to 11, three times more steps 5 more, no other variant anything sure. **Longer is worse**: 9,000 steps lose 3.4 (luck allows 1.95), most of all, relative to the lead, on companies never met ([campaign](campaign/INDEX.md)). A network three times wider is not better.
2. **The map comes out of the model.** 64 risks with the weak links kept beside them, or 250 risks, are as good as a network without any layer of risks. Read in the layer itself, the map holds 54 real risks of 60, against 52 when it is drawn from the links of the same model ([layer.py](latent/layer.py)). *What this layer is*: the main directions of links that the network has first corrected, each with a learned strength; a PCA on better links, not another kind of risk. *Kept as the model of stage 1*: 64 risks and weak links.
3. **This form of VAE is dropped**; another, reading each day of all stocks, is V0 of the [pipeline](pipeline/pipeline.pdf). The charge on information is what kills its risks; the lower the charge, the closer it comes to the plain layer, which it was never shown to beat (1,000 steps only).
4. **Dropped as well, being no better than plain attention**: library of the past, hidden days. 16 risks are too few, for a map as for the forecast.
5. **The average of three networks** beats the average draw on 2010-2013 (-14.8 against -13.0) and each of them on 2014-2026 (-19 against -15 to -17). **It is not kept: the final model is one network.** The average only removes errors of training that differ from one draw to the next, and in use it adds almost nothing (24.2 % of moves told, against 24.0 %). Teaching one network with the average of others, more dates at each step, a longer target: none does better than plain training.
6. **The map does not hang on luck**: two draws share 48 risks of 60. 40 to 42 are found again in the map drawn 240 days later, 39 for PCA, 29 for the linear model ([same.py](latent/same.py)).

**What the campaign answered** ([results](campaign/INDEX.md), 27 December): networks learned until 2017, since the file holds no Chinese stock before 2009; decided on 2018-2021 in America and China, 500 stocks, against four draws of the reference.
| | Choice | Answer |
|---|---|---|
| A | China added to America | Better in China (-15.0 against -12.1), slightly worse in America (-16.0 against -16.9): not confirmed; perhaps for a portfolio that holds Chinese stocks, after a new check |
| B | Simple rival: regression with shrinkage [4] | +6 to +8: behind the linear model; the networks stay 20 to 25 ahead |
| C | Each day counts the same | Adopted by the first rule, not confirmed by new draws |
| D | 600 steps on invented markets first | Not adopted; harm not shown (one failed run makes the effect) |
| E | 600 steps on the 500 most traded first | Not adopted; harm not shown (same run) |
| | Strong awakenings taught in half of the steps | Perhaps better in the fall of 2020, worse overall |
| | 768 stocks at each step | Nothing in America, unstable in China |

**The reference stays.** Its recipe is no longer the place to look for gains. **The model of stage 1 is one network, 3,000 steps, draw 0**, a number fixed in advance; other draws measure luck and are not used.

**How.** The same data, dates and stocks for all. Four choices in eight runs give each main effect free of any pair [8], four draws of the reference give the noise. That noise was too small: other recipes are less steady than the reference, and one failed run made two false or doubtful adoptions. A choice adopted this way is now always checked with three draws of its own.
No genetic search: with some 117 separate quarters of history it would mostly find luck [7].

**Cost.** One run of 3,000 steps takes 5 minutes on Modal ([modal_campaign.py](../scripts/modal_campaign.py)), about 0.15 dollar, against 30 to 35 on the laptop.

**What proves in the end?** 2014-2026 has been looked at many times: it describes. The proof is the sealed groups of Europe, Japan and Asia-Pacific, opened once, then paper trading. *Not to be opened yet*: the use of the map (question 1 of section 9) must be
settled first, since the seal can be broken only once.

**When a choice moves**, [TESTS.md](TESTS.md) marks as "measure again" those that depend on it.

**MetaTrader or a broker?** Not for research: their data hold neither dead companies nor long history ([Interactive Brokers](https://interactivebrokers.github.io/tws-api/historical_limitations.html) refuses securities no longer traded,
[Alpaca](https://docs.alpaca.markets/docs/about-market-data-api) starts in 2016), and the [Python package of MetaTrader](https://pypi.org/project/MetaTrader5/) exists for Windows only. Useful once the model is frozen: paper trading, real costs and
real orders. Interactive Brokers fits best for several markets.

## 11. What became of the first philosophy
[strategy_philosophy.md](strategy_philosophy.md) is kept as written. It was the starting point; several of its figures had no source.

| Principle | Verdict | Why |
|---|---|---|
| Diversify risk, do not predict returns | **Kept** | Forecasts of returns from prices did not pay their costs |
| Let the data reveal the risks | **Kept** | Section 2 |
| Map of exposures, continuous, many risks per stock | **Kept, and reached** | A layer of 64 risks with the weak links beside gives the map without loss (section 10) |
| Memory of sleeping risks | **Set aside** | Three forms tried, a register of old risks, a library read by a network, a memory by resemblance: none adds to what the present tells, falls included (section 2) |
| Industry risks stable above 0.90, styles with half-lives of 25 months | **No source found** | Measured: the first five risks keep 79 % of their size after a year, the next five 57 % |
| Prices to discover, accounts to interpret | **Kept** | Section 3 |
| The VAE finds the number of risks by itself, about 80 | **Refuted for the forms tried** (exposures as latent variables); the VAE that reads one day of all stocks was never tested and is V0 of the [pipeline](pipeline/pipeline.pdf) | The textbook VAE keeps 2 risks of 64 and comes last. With a charge on information 200 times lower it beats the linear model, never the same network without that charge |
| Same contribution from each risk, so large bets on weak risks | **Possible, benefit not shown** | Buying only, one can be even on 30 risks. Useless when the market is left apart; with the market among the risks and a small total, steadier than the index, mostly thanks to the smaller share of the market: section 4 |
| Diversify between risks, and between stocks in each risk | **Kept** | |
| Model of risk and opinion on returns kept apart | **Kept** | |
| Complexity must earn its place | **Kept** | Charter, rule 7 |

## 12. What may be wrong, and references
**Threats to what is written here**
- *Same years seen many times*: about 883 trials are registered, most on 2003-2026.
- *Missing companies*: nearly none of those that died before 2008, 59 % of the failures since 2014. Falls are underestimated.
- *Short lists look safer than they are*: with few stocks, a failure weighs more, and these failures are the ones missing.
- *Few crises*: seven falls since 2008. No statement on rare risks can be statistically strong; invented markets help to reject a model, not to prove one.
- *Invented markets* are ours: neat blocks, one market, known tails.
- *The market removed* is the mean of the stocks: whatever moves all of them is called market, perhaps wrongly.
- *One judge*: the agent writes the code, the tests and this text. Seven other agents reviewed it, the last on 27 December 2026, and found about fifty faults, corrected here or listed in section 9.

**References** (read in full or in the relevant part, unless marked *a*: abstract only)
1. Fortin, Gagliardini, Scaillet, [number of common factors in short windows](https://arxiv.org/abs/2210.16042).
2. Bongiorno and others, [covariance cleaning by a network, end to end](https://arxiv.org/html/2507.01918v3) (preprint).
3. Conlon and others, [autoencoders and PCA for portfolios](https://arxiv.org/abs/2107.13866).
4. Honig, Kircher, [covariances by regression and shrinkage](https://epub.uni-regensburg.de/77199/1/1-s2.0-S0378426625001256-main-1.pdf).
5. Gu, Kelly, Xiu, [autoencoder asset pricing](https://papers.ssrn.com/abstract=3335536) (*a*); its [replication](https://library.utia.cas.cz/separaty/2025/E/nechvatalova-0639180.pdf).
6. Pelger, Xiong, [factors that follow a state](https://arxiv.org/abs/1807.02248).
7. Bailey and others, [probability of backtest overfitting](https://escholarship.org/uc/item/4w1110bb) (*a*); Bailey, López de Prado, [deflated Sharpe ratio](https://papers.ssrn.com/abstract=2460551) (*a*).
8. NIST, [handbook of the design of experiments](https://itl.nist.gov/div898/handbook/pri/section3/pri335.htm); Bouthillier and others, [variance in comparisons of learning methods](https://arxiv.org/abs/2103.03098) (*a*).
9. On balance: Lohre and others, [equal risk over principal portfolios](https://eprints.lancs.ac.uk/id/eprint/161074) (*a*); Meucci and others, [least-torsion bets](https://risk.net/node/2433224) (*a*); DeMiguel and others, [same money
   in each asset is hard to beat](https://econpapers.repec.org/RePEc:oup:rfinst:v:22:y:2009:i:5:p:1915-1953) (*a*).
10. On rare risks: [quantile factors](https://arxiv.org/abs/1911.02173) (*a*); Kelly, Jiang, [common tail risk](https://www.nber.org/papers/w19375) (*a*).
