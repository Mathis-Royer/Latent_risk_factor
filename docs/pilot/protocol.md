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
