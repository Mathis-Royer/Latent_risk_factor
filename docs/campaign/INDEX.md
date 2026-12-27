# Campaign: results

27 December 2026. Questions, runs and rules were written before each wave: [protocol.md](protocol.md). Networks learned on American stocks from 1997 to 2017 (and Chinese ones from 2009 to 2017 where said), one company in five hidden. Decided on 2018-2021 in both markets, every 63 days, 500 stocks; 2022-2026 describes. These years were looked at in earlier studies.
Surprise of the next 63 days less that of the linear model, x 1,000; the more negative, the better.

## In short
**The reference stays: attention, 64 risks and weak links, 384 stocks at each step, 3,000 steps, ordinary loss, America.** Seven changes were tried, none is confirmed.
1. **China added**: better in China in all three draws (-15.0 against -12.1), slightly worse in America (-16.0 against -16.9). Suggested by these figures, not foreseen by the rule: use it only for a portfolio that holds Chinese stocks, after a new check.
2. **Each day counts the same**: adopted by the first rule, *not confirmed*. The whole effect came from one run (DE) that failed in China.
3. **Invented markets first, narrow market first**: not adopted. No harm is shown either: the bad score comes from DE again; without it the effects are about +0.6 and -0.8, within luck (1.31).
4. **Strong awakenings taught in half of the steps** (idea of the owner, G22): perhaps better in the fall of 2020 (one draw of two beyond the range of the reference), not in that of 2022, clearly worse on the score.
5. **768 stocks at each step**: nothing in America (-0.9), China unstable (+5.9, -7.7, -9.9).
6. **A transformer that also reads time**: failed its exam on invented markets; no real run was made.
7. **Regression with shrinkage**, the stronger simple rival: +6 to +8, behind the linear model. PCA and plain shrinkage were at +9 to +24 in the [first trainings](../pilot/INDEX.md) (other years, other training).

## The runs
| | America 2018-2021 | China 2018-2021 | America 2022-2026 | China 2022-2026 | Fall of 2020 | Fall of 2022 |
|---|---|---|---|---|---|---|
| **Reference, four draws** | -15.8 to -18.2 | -11.2 to -13.1 | -17.6 to -20.4 | -13.0 to -15.7 | -19 to -27 | -19 to -24 |
| Mean of the four | **-18.9** | -14.0 | **-20.6** | -16.1 | -23.6 | -23.8 |
| China added, three draws | -15.6 to -16.3 | **-14.7 to -15.2** | -16.6 to -17.0 | -15.1 to -16.9 | -20 to -26 | -18 to -20 |
| China, equal days, three new draws | -16.1 to -17.0 | -15.3 to -16.0 | -16.2 to -18.1 | -15.1 to -15.8 | -15 to -20 | -15 to -18 |
| Strong awakenings, two draws | -13.4, -14.6 | -0.4, -4.5 | -15.5, -15.7 | -9.9, -12.0 | -25, -30 | -21, -23 |
| 768 stocks, three draws | -17.4 to -18.1 | -9.9 to **+5.9** | -18.9 to -19.2 | -7.0 to -14.0 | -25 to -29 | -19 to -20 |
| Regression with shrinkage | +6.4 | +7.9 | +7.4 | +6.0 | +11.9 | +9.3 |

Effects of the four choices, four runs less four ([result.txt](result.txt)); luck allows 1.31:
| | Score | America | China | First rule | Check with new draws ([check.txt](check.txt)) |
|---|---|---|---|---|---|
| A. China added | -3.75 | -0.6 | -6.9 | adopted | -0.99, luck allows 1.51; America worse by 0.9: **not confirmed** |
| C. Equal days | -2.54 | -1.8 | -3.3 | adopted | -0.59, luck allows 1.01: **not confirmed** |
| D. Invented markets first | +3.10 | +2.5 | +3.7 | no | |
| E. Narrow market first | +1.88 | +0.2 | +3.5 | no | |

**Why the first rule was wrong.** Its error came from the four draws of the reference, which are steady. Other recipes are not: without China in training, some draws fail there (DE +1.5, strong awakenings -0.4, 768 stocks +5.9). One such failure among eight runs is enough to create an effect. *Lesson*: a choice adopted on combined runs is always checked with draws of its own.

**Average of several draws**: -18.9 in America where single draws give -16.9. As in the first trainings, this costs nothing in ideas and gains more in America than any choice tested here; in China it gains 1.9, China added 2.8. One average only, without a measure of luck.

## The transformer that also reads time
On an invented market never seen ([quarters.txt](quarters.txt)), against the reference: -0.17 on all dates, -0.06 when sleeping groups wake (at least -1 was asked). **Could it be passed?** The information exists ([ceiling.txt](ceiling.txt)): for whoever knows the true groups, remembering those of the last five years as well as those of the last quarter brings the surprise from 178.6 to 175.1 on these dates, a gain of 3.5. The network took none of it: 188.9 with and without reading. Whether a network, which must guess the groups, could learn it is not shown.
Its four heads give weight to 6 or 7 quarters of 20, hardly different from a plain average, and for the mean link of a group a plain average of five years is already right (0.233 between stocks of a sleeping group, against 0.238 once awake; 36 groups). *What the exam does not say*: 1,500 steps only, one design; a larger one, or a longer training, was not tried.

## One model instead of an average
The owner wants one model. Four ways to put the gain of the average inside a single network; surprise less that of the linear model, x 1,000, 63 days ahead, 500 stocks, three draws each, learned on America until 2017 ([single.txt](single.txt)):
| | America, 2018-2021 | China, 2018-2021 | America, companies never met, 2018-2026 | China, the same companies, 2018-2026 | Score against its reference | What luck allows |
|---|---|---|---|---|---|---|
| PCA | +18.5 | +29.6 | +16.6 | +18.6 | | |
| *1,000 steps* (reference) | -10.5 | -7.8 | -6.3 | -3.7 | | |
| Taught by four networks | -11.7 | -8.6 | -6.9 | -4.2 | -1.03 | 5.99 |
| 16 dates a step instead of 8 | -10.8 | -7.8 | -6.4 | -3.8 | -0.12 | 6.43 |
| Target of 126 days instead of 63 | -10.2 | -6.7 | -5.3 | -3.1 | +0.69 | 5.44 |
| ***3,000 steps*, four draws (kept)** | **-16.9** | **-12.1** | **-9.0** | **-5.2** | | |
| Taught by three networks | -16.9 | -10.6 | -9.2 | -5.0 | +0.73 | 3.28 |
| 9,000 steps | -14.1 | -8.1 | -6.7 | -1.7 | **+3.42** | 1.95 |
| *Average of the four at 3,000 steps* | -18.9 | -14.0 | -10.6 | -6.8 | | |

- **None is kept. The single model is the reference: 3,000 steps, one network.** To avoid choosing the luckiest, it is draw 0, fixed by its number; the other draws only measure luck.
- **Longer is worse, beyond luck.** Relative to its lead, the loss is largest on companies never met (a quarter in America, two thirds in China). The likely cause is learning by heart: the average of three such networks wins most of it back, so that what each has learned wrongly differs. The best length lies somewhere between 1,000 and 9,000; 3,000 was not tuned.
- **Why does an average help, and does it matter?** Each network is right on the same links and wrong on others; averaging removes part of the second. It gains 2 in this measure, but hardly anything in use: 24.2 % of the moves of other companies told, against 24.0 % for one network ([share.py](../latent/share.py)). Giving it up costs almost nothing.
- *Limits*: short trainings are noisy (their draws differ by 3.6 in America), so that a gain below 5 cannot be seen there: "not kept" does not mean "useless". `taught` at 3,000 steps departed from the rule of its short form; one of its draws failed in China (-8.2).

## Does a network remember a crisis?
Learned on 1997-2009, one draw each, judged on 2010-2026, 121 dates of which 22 in six falls ([memory.txt](memory.txt)):
| | In falls | Outside falls | Difference |
|---|---|---|---|
| Learned on everything, three draws | -12.1 to -14.9 | -14.0 to -14.9 | -1.0 to +2.7 |
| Without the days of 2007-2009 | **-10.6** | -16.2 | **+5.6** |
| Without as many calm days | -13.5 | -13.4 | -0.1 |

**Probably yes, as expected**: the network that never saw the crisis does worse in later falls and better outside. It is the first measured support for the owner's idea that a strong episode deserves to be kept, here in what the network learns, not in a register. *Limits*: one draw of each, six falls; two more draws are needed before it is called shown.

## Limits
- Three figures come from checks whose scripts were not kept: weights of the heads, links of the 36 groups, laptop against rented GPU.
- China 2018-2026 holds about 30 dates; its scores are the least steady.
- The networks compared here were trained on rented GPUs. The same draw trained on the laptop differs as much as another draw does (America -17.5 against -18.2, on eight dates): the whole series was therefore done on one machine.
- Better links, not better portfolios: nothing here measures a return.
