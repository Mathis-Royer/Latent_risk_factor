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

## Second series of networks that start from the index
Written on 27 December, 1.30 am, after G5 and before the runs. In G5, the three draws of "variance + 2 x variance of the distance to the index" had a better Sharpe ratio than the index in 2010-2013 (1.17 to 1.21
against 0.96) and in 2014-2026 (0.75 to 0.77 against 0.72), with 85 % of its volatility.
| Run | Question | Refuted if |
|---|---|---|
| index2005, three draws, learned on 1997-2004 only | Does it hold in 2005-2013, with the fall of 2008, for a network that has never seen it? | Sharpe ratio of the mean of the draws not above that of the index in 2005-2013 |
| index_pull1, index_pull4 | Does the gain depend on the one value of the pull that was tried? | Only the value 2 beats the index |
| index_long, 3,000 steps | Is it better, as for the links? | Nothing changes: 1,000 steps are kept |

**As if lived** (`direct.py walk`, written at 3.20 am after the second series: it held in 2005-2013, 0.48 against 0.35, and was equal in 2014-2026, 0.71 against 0.72). The same network learned again on all the past before 2005,
2010, 2014, 2018 and 2022, three draws, each used until the next one. No setting is changed. Expected: a Sharpe ratio above that of the index over 2005-2026, and above that of the networks frozen in 2005 after 2014. Refuted if learning again brings nothing.

# X-ray (G10)

Written on 27 December 2026 **after** the run: a description decided on the way, without any expectation registered before. Which latent risks does the index carry, and does the network that starts from it remove them? Map of 60 risks
(risks64linkslong). No portfolio is chosen from it.

# A simple rival (G11)

Written on 27 December 2026, 6.20 am, before the run. The network that starts from the index holds stocks calmer than the market. Would buying the calm stocks do as well? Rival, by months, free of costs: groups of all American stocks (dead ones included) by variance of the past 60 days and by link with the market,
weighted by value (K. French): the calmest fifth, and the two calmest fifths together (by equal halves). Against the network as if lived, 2005-2026, after its costs. We expect the calm stocks to have the same Sharpe ratio, with a larger distance to the index. The network is worth its complexity only if its Sharpe ratio is higher, or
its distance to the index smaller at the same volatility.

# Third series: seven questions of the owner (G12 to G18)

Written on 27 December 2026, 11 am, before the runs. Same accounts, costs and dates as above unless stated otherwise. All free; nothing here is chosen for the final model without a run on years not used to choose it.

| | Question | Expected | Refuted if |
|---|---|---|---|
| G12 `shield.py` | Which usual protections against the market pay? Real indices of the Cboe since 1986: S&P 500 with a put 5 % under the price (PPUT), with a put paid by a call (CLL), calls sold (BXM), puts sold (PUT), calls on fear (VXTH). Against **the same volatility obtained by holding fewer stocks and more bills**, and a rule of measured risk | Puts cost more than they protect: worse than cash at equal volatility. Selling options: smaller return, no better in falls | A protection beats cash at equal volatility with t > 2 |
| G13 `classes.py` | Given stocks, bonds, gold, raw materials and currencies together, does a model keep constant shares or lean to one class by periods? (a) rule 3 to 1; (b) a network that learns the shares; (c) the network of stage 1 reading funds among stocks, least movement and same risk | (a) moves widely with volatility; (b) hardly moves; (c) nearly everything in short bonds, since nothing asks for return | |
| G14 `small.py` | Can we hold tomorrow's giants while they are small? All American stocks, dead included, 1963-2025: what becomes of small companies over ten years, where the giants came from, and three baskets: small ones equal and renewed, small ones **never sold**, small ones that rise | Most giants were already in the first fifth ten years before. Few small ones multiply by ten, half lose to bills. Never selling beats renewing after costs | |
| G15 `more.py` | Hold more of the index while lowering its risks: each company keeps at least a quarter, a half, three quarters of its weight in the index, with and without the limit of 5 % | A dial: return, volatility and distance move together, Sharpe ratio flat. The limit of 5 % matters little before 2020, more since | Sharpe ratio higher in the middle than at both ends in both halves of 2005-2026 |
| G16 `outside.py` | The owner: the market is evident, the other risks are the ones to find. **Once the market is taken out**, does a portfolio built on the map carry less risk, and smaller falls? | Yes, clearly: that is what a map can do. Least latent movement cuts the volatility left by a quarter or more against same risk in each stock; better maps cut more | No difference between maps, or with axes at random |
| G17 `direct.py often` | How often should a network be trained again: never, every four years, year, half year, quarter? | Yearly equals every four years within luck; more often brings nothing: one new quarter against 117 | |
| G18 `../latent/resemblance.py` | A memory tied to **resemblance** and not to names: what moved together among agitated, small, falling stocks in past falls, applied to the stocks that look like them today | A small gain in falls over recent links alone | No more than recent links described in the same way |

The charter forbids a rule that sells on the price alone. A trend rule is shown in G12 to know what this refusal costs, not to be adopted.

# The complete aim of the owner (G19 to G22)

Written on 27 December 2026, 11 am, before the runs. **Correction of G16.** The founding text ([strategy_philosophy.md](../strategy_philosophy.md), principle 7) asks for two things at once: *equal shares of risk, the market being one of the risks, and a small total risk*. `even`, used in G16 and in the first tests, kept only the first half, without the
market: its +19 % says nothing against the owner's aim. The aim of the charter stays.

| | Question | Expected | Refuted if |
|---|---|---|---|
| G19 `balance.py` | The complete formula, least `log variance - a x entropy of the shares of risk`, market included, on stocks alone, then on stocks, bonds, gold, raw materials and currencies. a = 0 is the least movement; a very large is `even` | With several classes of assets, a middle value gives more independent bets than a = 0 and a steadier result than stocks: Sharpe ratio at least that of 3 to 1, smaller gaps between good and bad markets. With stocks alone, little: they all carry the market | No value of a does better than a = 0 and than 3 to 1 in steadiness |
| G20 `small.py` | Objection of the owner: giants were small when they were listed. How large on the first day, and how long before the largest tenth? | Many listed below the middle in the old days, fewer since 1995; ten years or less to the largest tenth | |
| G21 `stress.py` | The owner: a sleeping risk that is strong must stay longer in memory than a weak one. Strong past episodes replayed on a portfolio of today: do they announce its worst quarter better than its forecast volatility? | A small gain, for the worst quarters only | No gain once the volatility forecast is known |
| G22 | Strong episodes taught more often: half of the steps drawn from the tenth of dates when links outside the market changed most, two draws, against the four draws of the reference | Better in falls, a little worse outside | Not better in falls |

Steadiness: spread of the return between the three kinds of quarters (stocks fall by more than 5 %, rise by more than 5 %, between), all portfolios brought to 10 % of volatility; worst year; share of years above bills.

# More stocks in the balanced portfolio (G23), written before the run
Remark of the owner (27 December 2026): rather keep the risk of the market, which cannot be avoided, than hold too few stocks. Test, `many.py`: the rule of G19 (a = 1, market among the risks) with at most 5, 2, 1 and 0.5 % per stock, and the small total risk alone (a = 0) under the same limits. Same stocks, accounts and periods.
Measured: stocks held, number that count (1 / sum of squared weights), volatility a year that comes from the companies themselves (what the 31 risks do not explain, when built), Sharpe ratio, quarters of loss, variance shared with the index.
*Expected*: the risk of the companies falls quickly until 100 stocks, little after; the variance shared with the index rises; the losses in falls grow. *Decision*: keep the lowest limit whose losses in falls stay at least two points better than the index, both at 10 % of volatility, in the two periods 2005-2013 and 2014-2026.

# Risks shared by few companies, and how fast to move between classes (G24, G25), written before the runs
**G24, `breadth.py`.** Remark of the owner: a risk may concern ten companies, another two; balancing them puts as much risk on two companies as on ten. *Measured*: how many companies carry each of the 30 latent risks; how many companies of the portfolio carry each; whether risks shared by few last as well as the others over the next 60 days.
Then five rules (a = 1, market among the risks): no limit per stock; at most 5 %; at most 2 %; **no limit, but each company counts as one more risk to balance** (31 common risks and 500 own risks); at most 2 % with the room of each latent risk in proportion to the number of companies that carry it. *Expected*: narrow risks last less; without a limit, the risk of the companies grows; counting
each company replaces the limit and spreads the money by itself, with weights that differ. *Decision*: counting companies replaces the limit of 2 % if the volatility of the companies is no higher than with 2 %, and neither the Sharpe ratio nor the quarters of loss are worse, in both maps.

**G25, `timing.py`.** Question of the owner: hold more stocks when they rise and fewer when they fall, without a delay that would sell low and miss rebounds. American stocks and bills, daily, 1937-2026; since 1990 with the VIX, the volatility that options announce. *Measured*: share of rises, of falls beyond 20 % and of the 63 days after each trough that a rule catches; what a clairvoyant
loses when late by 5 to 63 days; where the best days fall. Rules read agitation only, never direction (charter): slow, usual, fast, fast to come back, floor of 50 %, VIX. Each against fixed shares of the same average. *Expected*: a few weeks late are enough to lose most of the gain of a clairvoyant; every rule misses part of the rebounds; coming back fast helps a little. *Decision*: a rule replaces the present one if its Sharpe
ratio less that of its fixed twin has an interval above zero over 1937-2026 and in both halves.
**G24, second part, written after the first five rules and before the new ones.** The first part refuted "each company counted as a risk" (5 to 7 stocks that count) and showed that a limit of 2 % leaves nearly all the money at the limit: the limit sets the weights, not the model. New rule: no limit, but a *price on the risk of the companies*, least *log variance - entropy + c x log(sum of the squared own risks)*,
c = 0.5, 1, 2. *Expected*: weights that differ, and for one c the same risk of the companies as with 2 %. *Decision*: it replaces the limit if, at the c whose risk of the companies is nearest to that of 2 %, neither the Sharpe ratio nor the quarters of loss are worse in both maps. c is thus chosen on a risk known when built, never on returns.

# Sell what rises, buy what falls (G26), written before the run
Curiosity of the owner, not a candidate: the charter forbids selling on the price alone. `zigzag.py`: each year 1997-2026, the 500 most traded American stocks, one year each, same money in each at the start. Sold after each day of rise and bought after each day of fall; the same with steps of 5, 10 and 20 % from the last trade; half stock, half bills, brought back each day; the opposite (buy what rises); against
holding, and against holding a fixed share of the same average. Costs 0, 0.05 and 0.1 % per trade. *Expected*: less return than holding, since the money is out half of the time and misses the great rises; a small gain by day before costs (stocks give back part of yesterday's move), lost to costs; the great winners sold too early.

# One network for the risks and the weights (G27), written before the runs
Agreed by the owner. `one.py`. **Today two pieces**: the network with 64 risks draws the map, then a formula is solved at each date (G24, price 0.5 on the risk of the companies). **One network**: the same body draws links and map; eight steps of the same formula, whose lengths are learned, start from the weights of the index and move them *inside* the network; what attention knows of each stock may correct the result. Everything learns together:
`loss = surprise of the next 63 days (as today) + 0.05 x [log variance of the portfolio, seen over the next 63 days - entropy of the shares of risk + 0.5 x log(sum of the squared own risks)]`.
The shares of risk are read on the map without letting the portfolio change it: otherwise the network could draw a false map that looks even. The variance is the true one, and does teach the map. Second form: + 2 x variance of the distance to the index, inside the logarithm of the variance.
- *Data*: 500 most traded American stocks of the day, learned from 1997 to 2009, companies set aside as usual; judged on 2010-2026, already seen many times. Buy only, 5 % at most.
- *Runs*: two more draws of the network with 64 risks (3,000 steps, same recipe), so that the two pieces also have three; then from each, 1,000 steps for each of the two forms. Eight trainings, about two hours and a half, free.
- *Compared*, same accounts: index; two pieces (three draws); one network, two forms (three draws each); the network that starts from the index (G5).
- *Expected*: links as good as before; Sharpe ratio between 0.75 and 0.85; losses in falls closer to those of the two pieces for the first form, of the index for the second. The gain over the two pieces will be small: the formula is already near what the map allows.
- *Decision*: one network replaces the two pieces if, on the mean of the draws, quarters of loss are no worse and the Sharpe ratio is higher in the three draws, with links no worse than those of its starting point (surprise, x 1,000, less than 2 above). Otherwise the two pieces stay.

**Why are the links of the single network better? Written after its first results, before this run.** Its surprise is 136 to 141 (x 1,000), against 148 to 155 for the map it starts from. Either the common aim teaches something, or 1,000 more steps on the 500 most traded stocks, the ones judged, are enough. Control `links`: the same 1,000 steps, same stocks, the weight of the portfolio in the loss set to zero, three draws.
The formula is then solved on these links. *Expected*: the control explains nearly all of the gain (within 2); the portfolio hardly moves, as each time links improved. *If the portfolio improves in the three draws*, Sharpe ratio higher and quarters of loss no worse, the map retaught on the stocks held replaces the present one.

# Volatility of each stock (G28, G29) and what balance is worth (G30), written before G29 and G30
**G28 `room.py`** (describes). What limits the portfolio, links or volatilities? Done first; its answer decides the rest: a perfect volatility is worth twice perfect links, and the past year, used until now, is a poor forecast.

**G29 `volatility.py`. Who forecasts the volatility of a stock best?** Learned before 2010, judged 2010-2026 on the 500 most traded stocks. Past year (today); weights of past variances (`src/risknet/volatility.py`); the same with the 22 descriptions of the networks; with the volatility of the twenty nearest stocks; a small network on all of it (three draws). *Judged*: spread of the error, and volatility of the least moving portfolio with the same links. *Expected*: descriptions and neighbours bring a little, the network hardly more than the weighted sum.
*Kept*: the simplest within luck (t < 2) of the best.

**G30 `budget.py`. Is evenness worth more than simply holding less market?** The gain of G19 in falls may come only from the smaller share of the market. Same accounts, network links 2010-2026, linear links 2005-2026: the formula kept, with the old then the new volatility; the same without evenness (a = 0); the same without evenness but with the share of the market brought to that of the formula by a price. *Evenness between latent risks is worth something* if the formula does better than the last one in quarters of loss and Sharpe ratio, in both periods. *Expected*: no difference. Also measured, as the charter asks: the balance three months after.

# Which stocks go with bonds and gold? (G31), written before the run
G30 shows that what protects is the share of the market, not evenness between latent risks. Then bonds and gold may do the same work more cheaply. `sleeves.py`: three ways to hold stocks (S&P 500; formula of G24 with the new volatility; network that starts from the index), each mixed with long government bonds and gold, stocks counting 1, 2, 3 or 6 parts of risk against 1 and 1 (inverse volatility, daily, 0.05 % per trade), 2006-2026 with the links of the linear model, 2010-2026 with those of the network.
*Question*: for the same loss in quarters when stocks fall, which way earns more, all brought to 10 % of volatility? *The map earns its place* if the formula with bonds and gold has a higher Sharpe ratio than the S&P 500 holding more bonds and gold for an equal loss in falls, in both periods. *Expected*: no.

# Do stocks held for little market protect when bonds fall too? (G32), written before the run
G31 leaves one use to the map: 2022, when bonds fell with stocks. One year. `shelter.py`, by quarters, since 1963: quarters when the American market loses more than 5 %, cut in two, bonds down or bonds up. Held: the calmest fifth of stocks (K. French, 1963-2026), the least moving portfolio of the monthly file with dead companies (1973-2025, `century.npz`: no evenness, a relative of the formula, not the formula). *Question*: beyond what their smaller link with the market explains (link of the past 60 months), do they gain when bonds fall as well? *A shelter* if the part beyond the link is positive with t > 2 in the quarters when both fall, in both portfolios. *Expected*: they lose less only by their smaller link, and 2022 was a year of its own.
