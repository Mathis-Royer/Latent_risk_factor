# First trainings: results

26 and 27 December 2026. Questions, runs and rules of decision were written before each wave: [protocol.md](protocol.md). All the networks learned on American stocks from 1997 to 2009, one company in five hidden, on a laptop. Decisions are taken on
2010-2013 (16 dates); 2014-2026 (48 dates) had been looked at many times and only describes; China was never seen. Every figure: [result.txt](result.txt).

## In short
1. **Training longer is worth more than any variant tried on top of attention.** 3,000 steps in place of 1,000 bring 5, against 8 to 11 for attention itself over the linear model, and nothing sure for a library of the past, hidden days, or more than 64 risks.
2. **A network can give the map itself without losing accuracy**: with 64 risks and the weak links kept beside them, or with 250 risks. The map no longer has to be drawn afterwards.
3. **The VAE comes last, and its price is the reason.** The less its information costs, the closer it comes to a plain layer of 64 risks, never shown better (1,000 steps only).
4. **Better links make a truer map** (51 to 53 real risks of 60, against 43 for PCA given the same returns), **but not a better portfolio.** Balanced on 30 risks or built for the least movement, the portfolios of all models are alike.

## Links: surprise of the next 63 days against the linear model (x 1,000; the more negative, the better)
| Model | 2010-2013 | 2014-2026 | Companies never met, 2014-2026 | China, 2014-2026 |
|---|---|---|---|---|
| PCA | +24 | +21 | +13 | +22 |
| PCA, sizes learned | +14 | +9 | +1 | +8 |
| Shrinkage | +12 | +14 | +6 | +12 |
| *Attention, 1,000 steps*, three draws | -7 to -10 | -8 to -13 | -6 to -8 | -2 to -8 |
| Learning from hidden days | -9 | -11 | -7 | -7 |
| Library of past episodes | -8 | -11 | -7 | -7 |
| 16 risks | -3 | +1 | -5 | +1 |
| 64 risks | -8 | -7 | -6 | -6 |
| 250 risks, three draws | -7 to -10 | -6 to -10 | -4 to -6 | -5 to -8 |
| 64 risks and weak links | -10 | -10 | -7 | -8 |
| Textbook VAE, 64 risks | +35 | +74 | +38 | +39 |
| VAE, information 20 times cheaper | +3 | +8 | -2 | +7 |
| VAE, information 200 times cheaper | -6 | -4 | -6 | -3 |
| VAE on daily returns | 0 | +2 | -5 | +3 |
| **Attention, 3,000 steps**, three draws | **-11 to -15** | **-15 to -17** | -8 | -8 to -12 |
| 250 risks, 3,000 steps | -14 | -16 | -8 | -11 |
| 64 risks and weak links, 3,000 steps | -13 | -16 | -8 | -12 |
| Three times wider, 3,000 steps | -15 | -16 | -7 | -8 |
| **Mean of the three long draws** | **-15** | **-19** | **-10** | **-13** |

One draw unless stated. The spread between draws is 3 to 5 (6 in China): smaller gaps say nothing, and the choices below that rest on them mean "not shown better".

## Decisions, by the rules written before
| Question | Answer |
|---|---|
| Is the gain of longer training real? | Yes, by the rule: the worst long draw (-10.8) beats the best short one (-10.1), narrowly on 2010-2013, clearly on 2014-2026. On average -13.0 against -8.4 |
| Longer still? | **Not tested.** The error is flat after 1,500 to 2,000 steps, but so it was at the end of the short runs: the rate of learning goes down to zero at the end of each |
| Wider? | No: -14.6, not better than the best narrow draw (-14.9) |
| Mean of three draws? | **Kept**: -14.8 against -13.0 for one draw on average |
| Which form gives the map? | 250 risks, or 64 with weak links: both within the spread of the long draws. The second is preferred, being four times shorter to read |
| Library, hidden days | Neither better nor worse than plain attention: dropped, the simplest wins |
| VAE | Dropped: even at a two-hundredth of its price it does not beat the plain layer of 64 risks |

## The map
Three questions, on 60 risks and the 1,000 most traded American stocks ([identity.py](../latent/identity.py), [abroad.py](../latent/abroad.py), [same.py](../latent/same.py)).
| Map from | Real risks, 2010-2026 | In China, 2012-2025 | Still in the map 240 days later |
|---|---|---|---|
| PCA | 40 | 21 | 39 |
| **PCA on returns divided by their expected volatility**, as the networks read them | **43** | **21** | - |
| Linear | 40 | 20 | 29 |
| Attention, 1,000 steps, three draws | 46 to 47 | 24 (one draw) | 32 |
| Attention, 3,000 steps, three draws | 52 to 53 | 27 to 29 | 40 to 42 |
| 250 risks, 3,000 steps | 52 | 28 | 40 |
| 64 risks and weak links, 3,000 steps | 52 | 28 | 39 |
| Three times wider, 3,000 steps | 51 | 28 | - |

**The map can be read in the layer itself** ([layer.py](../latent/layer.py)): 54 real risks of 60 with either form, against 52 when it is drawn afterwards from the links of the same model with 64 risks (t = 4.5); the other long networks are within luck of it.

"Real" is here the question fair to all: one map, followed through two halves of the companies. The severe one, two maps drawn apart, gives 25 for this PCA, 25 for the linear model, 36 to 37 for the long networks. PCA with learned sizes and shrinkage keep the axes of PCA.

Two draws of the same network share 48 risks of 60: the map does not hang on the luck of a training. It shares 33 with PCA. In the last column, both maps read five years of prices, most of them in common.

## Portfolios, buying only
- *Without costs*, 500 stocks drawn at random, 2014-2026: even on 30 risks, volatility from 19.2 to 20.0 % whatever the model (same risk in each stock: 19.4 %); least movement, 13.2 to 14.1 %.
- *With costs*, 1,000 stocks, short networks only: [portfolios.txt](portfolios.txt). All stay below the S&P 500 in return in 2014-2026 (some beat it in 2010-2013); why, and what comes nearer: [gap study](../gap/INDEX.md).
- The better links do not help there either. Index less its risks (pull 2, 2014-2026): Sharpe ratio 0.68 with the linear model, 0.71 with the mean of the long networks, 0.67 with 64 risks and weak links; index 0.72. Index with 50 stocks: distance of
  2.0 to 2.1 % a year with PCA as with the best network.

## Invented markets
"Seen" is above 2. No model sees a group asleep for three years, except raw PCA. **No model sees a group born six months ago** (16 stocks): 1.6 at best with the linear model, 0.7 to 1.1 with the long networks, 0.8 with the model kept. Eight stocks weakly linked are seen by about half of the models, at the limit;
four stocks by raw PCA, barely by the widest network. Networks are thus better on real markets and not on these.

## Limits
- **The fourth wave (768 stocks at each step) gave no answer.** Stopped by hand after 3 h 37, with 200 steps of 3,000 written: 40 minutes of computing, the rest lost to memory written on the disk (13 GB; 3 GB once it was
  stopped). It does not fit on the 16 GB laptop in this form. Whether more stocks at each step help is still open.
- One draw for most lines; three for plain attention, 250 risks, and the long network.
- The decisions rest on 16 dates of a calm period. 2014-2026 agrees with them, but was not blind.
- The simple rivals can be made stronger (regression with shrinkage): to be done before calling the network necessary.
- Most of the companies that failed before 2014 are missing.
