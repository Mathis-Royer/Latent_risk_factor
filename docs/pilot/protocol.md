# First wave of trainings: protocol

Written before the runs, 26 December 2026. A pilot, free, on the laptop: it ranks ideas for the campaign of the [DVT](../DVT.md), section 10. It closes
none: one draw per model, a quarter of the usual length.

## Common to all
Data: `data/panels/market.npz` (failed companies included). Learn from 1997 to 2009, one company in five hidden. 1,000 steps of 8 dates x 384
stocks, same draws for all, start from the linear model, no choice made on the years judged. Judged every 63 days, on 500 stocks drawn at random, the same for all:
- **choosing years, 2010-2013** (15 dates): the only ones on which a decision is taken;
- *2014-2026, to describe*: already seen many times;
- *China*, never seen in training.

## Models and hypotheses
| Run | What changes | We expect | Refuted if |
|---|---|---|---|
| pca, pca sized, shrinkage | Nothing is trained by gradient. "Sized": strength of each rank learned on 1997-2009, fading memory | Sized beats raw by far | |
| linear | | Beats the three above | |
| attention | | Beats linear (t = -8 to -11 before) | t > -2 |
| hidden | attention that learns from hidden days, 63 days being seen after them | Better on hidden days, slightly worse on the next days | Better or worse on both |
| library | attention that also reads the strong movements of every past quarter and year | Sees sleeping groups in invented markets; small gain on real days | Sleeping groups still unseen |
| risks16, bottleneck (64), risks250 | attention, everything through so many risks: gives the map directly | More risks, better | 250 worse than 64 |
| risks16few, risks250few | The same, learning from one company in four | More risks need more data: 250 loses more than 16 | Same loss |
| vae | Textbook, 64 risks, information paid at full price | Almost all risks die | |
| vaelight | The same, information paid at a twentieth | Risks survive; near the bottleneck | Still behind PCA |
| student | VAE on the daily returns of 64 risks | Near the linear model | |

## Measures
1. Surprise of the next 63 days, and of 63 hidden days with days seen on both sides; differences date by date.
2. The same on hidden companies and in China.
3. Groups asleep and small groups in invented markets.
4. The map: links without the market, 30 risks turned to touch few stocks, drawn in the same way for each model; the portfolio even on this map; its number of risks
   when built and three months later; its volatility and falls against the same risk in each stock.

# Second wave

Written after the first wave and before these runs, 26 December 2026. Same data, same judge, same choosing years.

**Correction of the judge.** In the first run, the least-movement portfolio was computed in units of risk: a dying share that moves by 150 % a year
was as good as a calm one, and the portfolio lost 60 % in 2014-2026 with every model. It is now computed in money, 5 % at most per stock, with the same
past volatilities for every model. The cause was found on a matrix that belongs to none of the models judged.

| Run | Question | Decision on 2010-2013 |
|---|---|---|
| linear, attention, risks250, draws 1 and 2 | Are the gaps larger than the luck of a training? | A gap smaller than the spread between draws is no gap |
| risks64links | 64 risks for the map, and the weak links they leave kept beside them: a readable map without the loss of accuracy? | Kept if it equals attention |
| vaelighter | A VAE whose information costs 200 times less than the textbook. If the price is what kills the risks, it joins the 64 risks without draw | A VAE stays in the campaign only if it beats the 64 risks |
| attentionlong, risks250long | 3,000 steps in place of 1,000: is the pilot too short to rank? | The order must hold |

# Third wave

Written after the second wave and before these runs, 27 December 2026, 1 am. Same data, same judge, same choosing years.

**What the second wave showed.** Three times more steps improve attention on 2010-2013 (-0.0149 against -0.0066 to -0.0101 in three draws of 1,000 steps), and as much in China. Its error on companies never met stops falling
after about 1,500 steps, so still longer runs are not worth their hours: the next limits to try are the size of the network and the luck of the draw. Two runs, vaelighter and risks250long, stopped on a rounding error
in the search for the main directions (`main_directions`); corrected, same directions, before this wave.

| Run | Question | Decision on 2010-2013 |
|---|---|---|
| attentionlong, draws 1 and 2 | Does the gain of longer training hold? | Kept if the three draws beat the three short ones |
| risks250long, risks64linkslong | Does the map gain as much from longer training? | Kept as the map if within the spread of the draws of attentionlong |
| widelong | A network three times wider (96) | Kept if better than the best draw of attentionlong |
| vaelighter | The run that stopped | As in the second wave |
| average | The mean of the links of the three draws of attentionlong; nothing trained | Kept if it beats the mean of the three draws |

# Fourth wave

Written after the third wave and before this run, 27 December 2026, 5.30 am. Same data, same judge, same choosing years.

**What the third wave showed.** Three times more steps help every form of the network by the same amount; a wider one is no better; the latent forms lose nothing. What the network reads at once is the limit not yet tried: it learns on 384 stocks and is used on
1,000.

| Run | Question | Decision on 2010-2013 |
|---|---|---|
| attentioncrowd | 768 stocks at each step in place of 384, 3,000 steps, one draw | Worth its fourfold cost if better than the best draw of attentionlong (-0.0149), and more than 53 real risks of 60 |

**Outcome.** Not finished: out of memory on the laptop, stopped at 200 steps. No decision taken.

# Portfolios

Written before the accounts, 26 December 2026. The judge gives volatility without costs; here is the money. Choice among the 1,000 most traded American stocks (failed companies included as far
as the file holds them), buying only, 5 % at most each, renewed every 60 days in two halves, costs and failures as in [the risk study](../risknet/protocol.md).
From the links of each model: least movement, and even on 30 risks. Two networks give the weights without any map (`direct.py`): least volatility of the next 63 days, or best return / volatility,
learned before 2010, 1,000 steps, one draw. Against: the same money, the same risk, the S&P 500.

**What counts**: volatility and largest fall. The Sharpe ratio is given with its interval and decides nothing. We expect the better links to lower volatility by less than one point, and the network that
aims at return to be no better than the others after 2010.
