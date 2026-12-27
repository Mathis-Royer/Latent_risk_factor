# Campaign: four choices of training measured together

Written before the runs, 27 December 2026. Free, on the laptop. Fourteen trainings of 3,000 steps: eight that combine the choices, three more draws of the reference, three draws of the assembled model.

## Common to all
Model kept by the [first trainings](../pilot/INDEX.md): attention, 64 risks, the weak links beside them. 8 dates x 384 stocks at each step, one company in five hidden, start from the same linear model.
**Learned until the end of 2017**, not 2009 as in the first trainings: the Chinese file holds 301 stocks in 2009 and none before, so that adding China before 2010 would have measured nothing. These networks therefore cannot be
compared with those of the first trainings, only with one another.

## The four choices
| | Reference | Rival | What we expect | Refuted if |
|---|---|---|---|---|
| A. Markets learned | America, 1997-2017 | The same, and China 2009-2017 for one step in four | Better in China, unchanged in America | China no better, or America worse |
| C. Days | Ordinary loss: agitated days weigh more | Each day counts the same | Small gain on calm years, loss in falls | |
| D. First lessons | None | 600 steps on invented markets, then the rest | Small gain on companies never met and in China | No effect |
| E. From narrow to wide | Everything from the first step | 600 steps on the 500 most traded American stocks, then the rest | No effect: the end of a training counts more than its beginning | A gain |

- *Total steps are equal*: first lessons are taken from the 3,000, they are not a gift.
- *Invented markets* ([invented.py](../../src/risknet/invented.py)): one market of 6,000 days and 1,500 companies. A stock belongs to several groups, with exposures of any size and either sign; groups nest, are born, sleep, wake; agitation comes in waves. Correlation without the market
  has the same profile as in America (eigenvalues 35, 25, 11, 8, 5 against 37, 27, 17, 8, 5 in 2015-2016): it was set by eye on America before 2018, once.
- *Dropped from the list agreed*: half days. The networks already read the night and the day apart; anything finer starts in 2017 and cannot be learned on these years. Its place goes to E, asked by the owner.

**Plan.** Eight runs out of sixteen, with E = A x C x D: each main effect is free of any pair of choices, but mixed up with one triple. Pairs are mixed up two by two (AC with DE, and so on) and will not be interpreted.

## Judging and deciding
Every 63 days, 500 stocks, the same for all, surprise of the next 63 days ([judge.py](judge.py)).
- **Deciding years: 2018-2021.** Score = mean of two gaps with the linear model, in America and in China, companies hidden from training in both markets included.
- *To describe*: 2022-2026; companies never met; the falls of 2020 and 2022; real risks of 60.
- **Rule.** The effect of a choice is the mean of its four runs less that of the four others. Its error comes from the four draws of the reference: 0.71 times their spread. A choice is adopted if the score improves by more than 3.2 times this error (95 %, three degrees of freedom), and neither market gets
  worse by as much. Otherwise the reference stays: the simplest wins ties.
- *What would be too weak to see*: with the spread met in the first trainings (0.002), an effect under 0.0045, about half of what attention itself brings.
- 2018-2026 was looked at in earlier studies, by other models: not blind.

# Memory in the weights

Written on 27 December 2026, before the runs ([memory.py](memory.py)). A register of old risks (by name) and a memory tied to resemblance ([resemblance.py](../latent/resemblance.py)) add nothing to what the present tells. A third form exists without having been
built: what a network learned in a crisis stays in its weights. Two trainings on America before 2010, one without the dates of the crisis of 2007-2009, one without as many calm dates, against the three draws that saw everything.
Expected: without the crisis, the network loses more in the falls of 2011 to 2025 than outside them, and more than the network deprived of calm years. If not, a network needs no crisis to handle one, and the question of memory is closed for links.
