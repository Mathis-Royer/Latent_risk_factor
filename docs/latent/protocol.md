# Stage 1, first study: hypothesis (proposed, nothing trained)

Rules: [CHARTER.md](../CHARTER.md), [DVT.md](../DVT.md).

**Hypothesis.** A network that reads the past prices of all stocks together finds common risks that have no name, and balancing them
makes a portfolio that falls less.
**Why it could be true.** The present network already forecasts common movements better than the linear model and PCA.
**Why it could be false.** That advantage may only be a better view of known risks; and it brought nothing to portfolios that only buy.

## What is compared (same data, same number of steps)
| Name | What it is |
|---|---|
| PCA, linear | Simple models to beat |
| network | Present attention network, no compressed layer, about 23,000 learned numbers |
| network, invented markets first | The same, pretrained on markets where the risks are planted |
| network, known groups first | The same, pretrained to find industries |
| many risks | The same with 256 latent risks of which few are active for each stock |

## Data
Daily stocks since 1997. Learn before 2004, 2010, 2016 and 2021; choose settings on the last two years before; judge what follows until the
next one. One company in five is never shown. Until 2013 most dead companies are missing: risk is judged on those years, returns are not.

## Three questions, in this order
1. **Does it see known groups?** Test of the DVT, section 7. If not: something is broken, stop.
2. **Does it see others?** Remove from future returns the market, the 49 industries, size, value and momentum. Error on the movements that
   remain, against PCA and the linear model, also among unknown companies. Yes if t > 3 and the same sign in the four periods.
3. **Is it useful?** Balanced portfolio, buy only, costs paid: volatility, largest fall, each great fall, against the same portfolio built
   with the linear model. Yes if the volatility or the largest fall drops by a tenth or more, in three periods of four.

Question 2 without question 3: a scientific result, not a better portfolio. We then stop adding risks and go to stage 2.

## Order and cost
1. Invented markets on the Mac: does each network find the planted risks, and down to which size? No charge.
2. Full comparison on Modal: 4 networks x 4 periods x 2 runs = 32 runs, about 6 dollars judging by the previous study (56 runs, 9.30
   dollars). Trials added to [trials.csv](../trials.csv): 4.
