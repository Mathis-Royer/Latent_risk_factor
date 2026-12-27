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

# A transformer that also reads time

Written on 27 December 2026, before the runs ([quarters.py](quarters.py)). The network kept lets each stock listen to the others; time reaches it through fixed windows. New option `quarters`: the last five years of a stock become twenty words, one per quarter (nine figures: agitation, link with the market, return, links outside the market,
resemblance of these links with those of the last quarter and of the five years, days without a move, agitation and links of the whole market). Two layers of attention read them, then four heads choose, *for each stock*, how much each quarter counts. Links are measured again with these weights and join the present ones, with a small weight at the start. Everything else is the reference of the campaign: steps, dates, stocks, starting point.

**First exam, on invented markets**, where the truth is known: learned on two markets, judged on a third never seen. 1,500 steps, reference and variant, two draws each. *Passed* if, on the mean of the two draws, the surprise is lower than that of the reference on the tenth of the dates when most sleeping groups wake (t beyond 2, and by at least 1 x 1,000: a trial of three steps showed that t alone lets a gap of 0.07 pass), and no higher over all dates. Also shown: the link given to pairs of a group
asleep for a quarter at least that wakes in the next 63 days. **If it fails, the real runs are not made.**

**Then real markets**, America until the end of 2017, 3,000 steps, three draws, against the four draws of the reference. Same judge and same score as the campaign (2018-2021, America and China). *Kept* if the score improves by more than 2.57 times the error of the difference between the two means, and neither market gets worse. *Expected*: exam passed by little; on real markets a gain small or nil, more likely in falls. Seven trainings, three hours and a half at most, free.

# Rented GPUs, and more stocks at once

Written on 27 December 2026, before the runs. At the owner's request, what remains of the campaign (DE, AC, AD, CE, draws 2 and 3 of the reference, the two runs on strong awakenings) and the transformer that reads time are trained on Modal ([modal_campaign.py](../../scripts/modal_campaign.py)), same code, data, draws and steps. The draw 0 of the reference is trained there as well: the two machines must
agree within what separates two draws, otherwise the whole series is done again on one machine.
**768 stocks at each step** instead of 384, three draws, three thousand steps, which the laptop could not hold. *Expected*: a small gain, since a network used on 500 to 1,000 stocks learns nearer to its use. *Kept* by the rule of the transformer that reads time. Spending: at most 8 dollars of the free credits of the month, never billed.


# Check of the two choices adopted

Written on 27 December 2026, after [result.txt](result.txt) and before these runs. The rule adopts A (China added) and C (each day counts the same). A holds in all four runs that have it. C does not: its gain comes from one run without it, DE, which fails in China (+1.5 where the others are between -10 and -16); without DE nothing is left of it.
So the assembled model AC gets three new draws (1, 2, 3), and A alone three draws (0, 1, 2), on Modal, same code. *A is confirmed* if A alone beats the four draws of the reference, *C is confirmed* if AC beats A alone: score better by more than the 1 % value of t (4.0 with five degrees of freedom, 4.6 with four) times the error of the
difference, neither market worse. *Expected*: A confirmed, C not. The simplest wins ties. Six trainings, about 1.2 dollars of free credits.

# One model as good as the average of several, short trainings

Written on 27 December 2026, before the runs. The owner wants one model, whose every choice is understood, not an average. Four draws averaged gain 2 in America and in China: the draws are right on the same things and wrong on different ones, so that the gain measures the *noise of training*. Its source: 63 days of returns say little about a link. Three ways to remove it from a single network, against the reference, all of 1,000 steps (screening, agreed by the owner), 384 stocks, America until the end of 2017, three draws each:
- **taught** (distillation): half of the loss is the mean table of links of the four long references, which is smoother than returns; the other half is the usual one;
- **wide16**: 16 dates at each step instead of 8;
- **ahead126**: the target is the next 126 days instead of 63: twice as many days to measure each link, which ages by 5 % in three months.
Judged on 63 days, 2018-2021, America and China, as in the campaign. *Kept for a long training* if the score is better by more than 4.6 times the error of the difference (four degrees of freedom), neither market worse. Also shown: the four short draws' mean. *Expected*: taught gains 2 to 3, the others 1. Twelve runs, about one dollar of free credits; cap of the day raised to 28 dollars metered for the month.
*Not run*: a loss without the market. In a likelihood the market is one direction out of 384: it cannot dominate the learning. *Not run*: Student losses; "each day counts the same" is their limit and was not confirmed.

## Longer, instead of several
Written on 27 December 2026, after the three short tests (none kept, `single.txt`), before the runs. From 1,000 to 3,000 steps the network gains about 6; nobody went further with this recipe (an older one, 512 stocks a step and learned from scratch, gained nothing from 4,000 to 10,000: `docs/risknet/protocol.md`). If the noise of training is what the average removes, a slower descent removes it too, inside one network. **longer**: the reference with 9,000 steps, all else equal (the rate falls to zero over 9,000), three draws, against the four references of 3,000 steps. *Kept* if the score (America and China, 2018-2021) is better by more than 4.03 times the error of the difference (1 %, five degrees of freedom) and neither market is worse. *Expected*: 1 to 2 gained, or nothing if the network begins to learn its companies by heart, which the column "never met" would show. About 1.4 dollars of free credits.

## One network taught by three, at full length
Written on 27 December 2026, after `longer` and before the runs. *What longer showed*: 9,000 steps do worse than 3,000 (+3.4, luck allows 1.95), most on companies never met and in China: the network learns its companies by heart. The average of three such networks wins most of it back (-17.7 against -14.1 in America): what each learns by heart differs. A network that follows the mean table of others cannot learn by heart what they do not share. **real:taught**: 3,000 steps, half of the loss from the mean table of the references 0 to 2, new draws 4, 5 and 6, against the four references. The short form was better in its three draws, not beyond luck (-1.0 for 6.0), so that by its own rule it did not deserve a long training: *this run departs from that rule*, for the reason given, and counts as one more trial. *Kept as the single model* if better by more than 4.03 times the error and neither market worse. *Expected*: most of the gain of the average (2). About one dollar; the month stays under the cap of 28 metered, which closes the paid runs of the month.
