# Everything that was tested

Written by `scripts/run_tests.py`: do not edit. Older answers are kept in `docs/tests/`; the number of trials is in [trials.csv](trials.csv).

## Quick tests (data version 3331af)

| Question | Answer | Before | State | Details |
|---|---|---|---|---|
| How many risks per stock, and how many have a known name? | 24 real risks a year, 18 near a known group, 6 without a name; 70 % of the stocks carry two or more | 25 real risks a year, 19 near a known group, 6 without a name; 70 % of the stocks carry two or more | up to date | [heatmap.py](latent/heatmap.py) |
| Does keeping more risks spoil the forecast? | links explained with 10 then 250 risks: raw 21.9 then 14.7 %; learned 27.1 then 27.7 %; known 32.7 then 33.5 % |  | up to date | [how_many.py](latent/how_many.py) |
| Which length of return, from a day to a month, announces links best (2003-2025)? | past links against next year's: 1 d 0.433, 2 d 0.415, 3 d 0.408, 5 d 0.370, 10 d 0.321, 21 d 0.271 |  | up to date | [links.py](latent/links.py) |
| Do hours do better than days (2020-2026)? | agreement, market removed, one year of past: week 0.449, day 0.598, hour 0.635; three months of past: day 0.486, hour 0.591 |  | up to date | [hourly.py](latent/hourly.py) |
| How fast do links change, is an old memory useful? | agreement: ten equal years 0.331, fading over a year 0.379; links three months old lose 5%, one year old 14% |  | up to date | [ageing.py](latent/ageing.py) |
| Do models trained on America work in China? How fast do they age? | attention against linear: America -0.0183 (t -13.1); China -0.0136 (t -10.8) | attention against linear: America -0.0080 (t -5.8); China -0.0043 (t -2.8) | up to date | [transfer.py](latent/transfer.py) |
| Weak permanent risks or strong rare ones: who sees them, does the memory of past falls help? | links of a fall foreseen by: two years 0.475, fading 0.500, previous falls 0.366, 3/4 fading and 1/4 falls 0.501 (calm: 0.420, 0.436, 0.325, 0.431); seen by average, fading, library: always there 6.5, 1.6, 0.2; one day in four 7.1, 2.1, 0.4; one quarter, three years ago 6.8, 0.1, 13.4 |  | up to date | [crises.py](latent/crises.py) |
| How many risks exist in one, ten, a hundred years? | distinct risks among 153 groups (control): 1 year 6 (5), 5 years 20 (13), 10 years 32 (18), 30 years 54 (31), 50 years 64 (38), 100 years 77 (48); awake less than half of the years 78 % (77); stocks: 63 days 8, 126 days 12, 252 days 15, 504 days 21, 1260 days 32 |  | up to date | [lifetimes.py](latent/lifetimes.py) |
| Is a known group one risk found, or a combination of several? | industries more than half explained by one risk, then by all together: 10 risks 8 then 18 %; 30 risks 11 then 34 %; 64 risks 13 then 46 %; 150 risks 14 then 59 %; risks near one industry: 36, 18, 10, 5 % |  | up to date | [naming.py](latent/naming.py) |
| Can a portfolio be even on every risk found, does it last, does it protect? | risks that weigh when built, then after, volatility, fall of 2008: equal 9, 8, 19.7 %, 55 %; neutral 15, 13, 21.5 %, 58 %; even 30, 27, 19.6 %, 53 %; with market 12, 11, 18.7 %, 58 %; decoration 11, 10, 19.5 %, 55 %; least 12, 11, 17.6 %, 58 % | risks that weigh when built, then after, volatility, fall of 2008: equal 9, 8, 19.7 %, 55 %; neutral 15, 13, 21.5 %, 58 %; even 30, 27, 19.6 %, 53 %; with market 13, 12, 21.2 %, 62 %; decoration 11, 10, 19.5 %, 55 %; least 12, 11, 17.6 %, 58 % | up to date | [portfolio_map.py](latent/portfolio_map.py) |
| Should every risk weigh the same, or should its weight depend on its impact? | volatility, return over volatility, fall of 2008: same money risk 19.7 %, 0.68, 54 %; exposure 20.0 %, 0.68, 54 %; even 19.6 %, 0.67, 52 %; bad days 19.7 %, 0.69, 53 %; harm 19.6 %, 0.67, 53 %; strength 19.9 %, 0.67, 55 %; harm of a risk repeats: 0.06 |  | up to date | [budgets.py](latent/budgets.py) |
| Does a crossing of known groups carry a movement of its own? | crossings of two: 18 of 72 have their own movement, link 0.027; crossings of three: 21 of 61 have their own movement, link 0.044 |  | up to date | [combinations.py](latent/combinations.py) |
| Do the risks found on one half of the companies exist in the other half, on later days? | Of 60 risks, different ones seen again on later days in two maps of 500 stocks each, then through the two halves of one map of 1,000 (2010-2026): pca 23 and 40, 31 beyond known groups; pca scaled 25 and 43, 31 beyond known groups; linear 25 and 40, 31 beyond known groups; attention 30 and 46, 35 beyond known groups; attention_s1 28 and 46, 34 beyond known groups; attention_s2 31 and 47, 36 beyond known groups; risks250 29 and 45, 35 beyond known groups; attentionlong 37 and 53, 39 beyond known groups; attentionlong_s1 36 and 53, 37 beyond known groups; attentionlong_s2 36 and 53, 38 beyond known groups; attentionlong_mean 37 and 53, 38 beyond known groups; risks250long 37 and 52, 40 beyond known groups; risks64linkslong 36 and 52, 38 beyond known groups; widelong 35 and 51, 37 beyond known groups | Of 60 risks, different ones seen again on later days in two maps of 500 stocks each, then through the two halves of one map of 1,000 (2010-2026): pca 23 and 40, 31 beyond known groups; linear 25 and 40, 31 beyond known groups; attention 30 and 46, 35 beyond known groups; risks250 29 and 45, 35 beyond known groups; attentionlong 37 and 53, 39 beyond known groups; attentionlong_s1 36 and 53, 37 beyond known groups; attentionlong_s2 36 and 53, 38 beyond known groups; attentionlong_mean 37 and 53, 38 beyond known groups | up to date | [identity.py](latent/identity.py) |
| How much of what other companies will do does each map tell, risks weighed by size? | Share told of the next 126 days of companies not used to read the risks, market removed, then industries and styles removed as well (2010-2026, 1,000 stocks): pca 30 risks 20.9 and 1.7 %; linear 60 risks 20.8 and 1.2 %; attention 60 risks 22.6 and 2.4 %; attentionlong 60 risks 24.0 and 3.3 %; names exchanged 60 risks 0.0 and 0.0 % |  | up to date | [share.py](latent/share.py) |
| Are there common risks beyond industries, even fine ones? | Once market, sector, fine industry and styles are removed, 26 of 60 risks are still seen again (control 0; 37 before removal; 34 for the map of attentionlong_mean) and hold 8.6 % of what is left (luck 2.6 %); 2010-2026 | Once market, sector, fine industry and styles are removed, 26 of 60 risks are still seen again (control 0; 37 before removal; 29 for the map of the network) and hold 8.6 % of what is left (luck 2.6 %); 2010-2026 | up to date | [beyond.py](latent/beyond.py) |
| Does a network that learned on America only find real risks in China? | In China, never seen by the networks (2012-2026, half years), risks seen again among 60: pca 21, pca scaled 21, linear 20, attention 24, attentionlong 29, attentionlong_s1 27, attentionlong_s2 28, risks250long 28, risks64linkslong 28, widelong 28 | In China, never seen by the networks (2012-2026, half years), risks seen again among 60: pca 21, linear 20, attention 24, attentionlong 29, attentionlong_s1 27, attentionlong_s2 28 | up to date | [abroad.py](latent/abroad.py) |
| Does a register of old risks see something that the map of the day misses, above all in falls? | Added to a map of 60 risks, 20 risks of an old register hold 2.20 % of the movements of the next 63 days (2.18 % in falls), 20 more risks of the past two years 2.31 % (2.26 %), 20 of the past 63 days 2.21 % (2.05 %), luck 2.00 % |  | up to date | [register.py](latent/register.py) |
| Does a memory tied to what stocks look like, not to their names, add to the map of the day? | Ten directions added to a map of 60 risks, share of the next 63 days (in falls): next 10 movements of two years 1.19 % (1.17 %), by description, recent two years 1.49 % (1.56 %), by description, everything since 1997 1.48 % (1.55 %), by description, falls 1.48 % (1.54 %), by description, days like today 1.48 % (1.54 %), control: falls, descriptions exchanged 0.75 % (0.71 %) |  | up to date | [resemblance.py](latent/resemblance.py) |
| Can the map be read in the model itself, rather than drawn from its links? | Real risks of 60, map read in the layer of the model or drawn from its links (2010-2026): risks64linkslong, layer 54; risks64linkslong, links 52; risks250long, layer 54; risks250long, links 53 |  | up to date | [layer.py](latent/layer.py) |
| Is the map unique: two draws of the network, and a year later? | Of 60 risks, 48 are the same in two draws of the long network, 33 in it and in PCA; the same a year later: pca 39, linear 29, attention 32, attentionlong 42, attentionlong_s1 41, attentionlong_s2 40, attentionlong_mean 42, risks250long 40, risks64linkslong 39 |  | up to date | [same.py](latent/same.py) |
| Did the map drawn before a great fall tell which stocks would fall together? | In eight falls (2000-2025) stocks lost 27 % on average; the map of the eve held 25 % of their differences beyond market link and volatility (luck 6 %, ordinary days 24 %); the calmest fifth still lost 13 % |  | up to date | [falls.py](latent/falls.py) |
| Which hidden risks are found in an invented market? | truth captured: PCA 10 94 %, linear 91 %, attention 93 %, vae 86 %; group asleep, link 0.4: PCA 10 4.7, attention 0.1 spreads | truth captured: PCA 10 94 %, linear 91 %, attention 93 %, vae 86 %; group asleep, link 0.4: PCA 4.7, attention 0.1 spreads | up to date | [planted.py](latent/planted.py) |
| What would a perfect knowledge of links bring to a portfolio? | volatility, past links then true ones: base 17.7 then 13.4 %; 200 stocks 18.3 then 16.4 %; 1500 stocks 17.6 then 11.0 %; no limit per stock 17.2 then 12.8 %; 1 % at most 21.0 then 18.8 %; 0.4 % at most 21.6 then 21.1 %; China, 150 stocks 24.4 then 20.0 %; America, 150 stocks 19.1 then 15.3 % | volatility, past links then true ones: base 17.7 then 13.4 %; 200 stocks 18.3 then 16.4 %; 1500 stocks 17.6 then 11.0 %; no limit per stock 17.2 then 12.8 %; 1 % at most 21.0 then 18.8 %; 0.4 % at most 21.6 then 21.1 %; China, 150 stocks 24.3 then 20.4 %; America, 150 stocks 19.1 then 15.3 % | up to date | [upper_bound.py](latent/upper_bound.py) |

## Long tests

Run only with the agreement of the owner. A question is never closed by a quick test when a long one could answer otherwise.

| Question | Answer | State | Details |
|---|---|---|---|
| Which model forecasts links best (2014-2026)? | attention without latent layer 0.1848, VAE with 64 daily risks 0.2008, with latent layer 0.2018, linear 0.2096, PCA 0.2264, textbook VAE 0.2972 | **to run again**: failed companies added since | [risknet](risknet/INDEX.md) |
| Does its better forecast make a better balanced portfolio? | No: largest fall 25 % against 23 % for the linear model, 18.4 independent bets against 19.4. One rule of portfolio only | **to run again**: other rules of portfolio | [risknet](risknet/INDEX.md) |
| Balanced stocks over 1973-2025 against the index? | 10.3 % a year, volatility 12.5 %, Sharpe 0.51, largest fall 39 %; index 10.7, 15.5, 0.46, 51 | up to date (monthly file unchanged) | [balance](balance/INDEX.md) |
| Can returns be forecast? | Not from prices alone after costs; accounts add 1.4 % a year, probability 52 % once trials are counted | closed | [signal](signal/INDEX.md) |
| Does learning first on invented markets help? | Lower loss, but these models also learned for longer | **to run again** with equal lengths | archive tag |
| How often should a model be trained again? | Every four years is enough: every year, half year, quarter or month gives the same Sharpe ratio (0.62 to 0.63, 2005-2026) | up to date | [gap](gap/INDEX.md) |
| Which form of network (first trainings)? | 3,000 steps count more than any architecture; 64 or 250 risks give the map without loss; VAE last; mean of three draws best | up to date | [pilot](pilot/INDEX.md) |
| Where does the gap with the S&P 500 come from and can it be closed? | From the size of companies. A network starting from the index: 13.7 %, volatility 14.6 %, Sharpe 0.85, against 14.2, 17.1, 0.78 (2010-2026); not proven | up to date | [gap](gap/INDEX.md) |
| Do options or trend protect better than holding fewer stocks? | No, 1986-2026: put bought -1.2 points a year at equal volatility, call sold -2 to -3 | up to date | [gap](gap/INDEX.md) |
| Can tomorrow's giants be held while small? | 92 % of the 20 largest were in the largest tenth ten years before; never selling is what pays | up to date (monthly file unchanged) | [gap](gap/INDEX.md) |
| Does a map lower the risk left once the market is out? | By 5 % with 30 stocks, 4 % with 100, 1 % with 300 | up to date | [gap](gap/INDEX.md) |
| Does balancing the risks make the result steadier? | Steadier than the index when the market is counted and the total risk small; two thirds come from the small total, the part of balance is not proven (2010-2026) | up to date | [gap](gap/INDEX.md) |
| Can the share of stocks follow rises and falls without delay? | No: rules that read agitation avoid 16 points of the falls and miss 36 points of the rebounds (1937-2026) | up to date | [gap](gap/INDEX.md) |
| Does selling each rise and buying each fall earn more than holding? | No: 9.9 % a year held, 2.0 to 8.2 % otherwise at 0.05 % per trade (1998-2026) | up to date | [gap](gap/INDEX.md) |
| Does a change of training or of form beat the reference network? | None of seven is confirmed (2018-2021, America and China); China added helps in China only | up to date | [campaign](campaign/INDEX.md) |
| Does a transformer that also reads time help? | No: exam on invented markets failed, -0.06, where knowing the true groups gives 3.5 | up to date | [campaign](campaign/INDEX.md) |
| Is one network for risks and weights better than a map followed by a formula? | No: 0.74 against 0.71 (-0.06 to +0.12), more lost in falls (2010-2026, three draws) | up to date | [gap](gap/INDEX.md) |
| Does a network remember a crisis it was taught? | Probably: without 2007-2009 it does worse in later falls (-10.6 against -12.1 to -14.9); one draw | **two more draws needed** | [campaign](campaign/INDEX.md) |
| What limits the portfolio, links or volatilities? | Volatilities: known perfectly they are worth 1.5 to 2 times perfect links (2010-2026, 500 stocks); a weighted sum of past variances already lowers the volatility of the least moving portfolio by 4 %, a network no more | up to date | [gap](gap/INDEX.md) |
| Is evenness between latent risks worth more than holding less market? | Not measurable: at an equal share of the market, 0.56 against 0.54 (2005-2026) and 0.76 against 0.76 (2010-2026); the rule without it is already fairly even | up to date | [gap](gap/INDEX.md) |
| Which stocks go best with bonds and gold? | The network that starts from the index in every mix (0.95 against 0.86 for the index at 2 to 1, 2006-2026), not proven since 2010; the balanced formula 0.79, ahead before 2014, behind since | up to date | [gap](gap/INDEX.md) |
| Do calm stocks protect when bonds fall with stocks? | Not beyond their smaller link with the market: -0.2 in 11 quarters since 1968; 2022 stands alone | up to date | [gap](gap/INDEX.md) |
| Can one network be as good as the average of several? | No way found: taught by others, more dates, longer target, 9,000 steps (worse, beyond luck). In use the average adds almost nothing: one network is kept | up to date | [campaign](campaign/INDEX.md) |

## Every choice of method that may change the final model

Filled by hand in `docs/tests/choices.csv`. Free: measured on forecasts already made. Paid: needs a training. The order of the campaign is in the [DVT](DVT.md), section 10.

### 1. Learning data

| Choice | Values to compare | Today | Cost | Depends on | State | What we know |
|---|---|---|---|---|---|---|
| markets learned | America; America + China; + certificates; China alone | America | paid | stocks per step, size of the network | measured | China added: better in China, slightly worse in America; not confirmed |
| other assets | none; bonds, raw materials, currencies as extra columns | none | paid | markets learned | later | Too few to form groups; carry rates and oil |
| first year | 1997; 2004; 2010 | 1997 | paid | past given to the model | measured once | 2004-2009 alone did as well as 1997-2009 on 2010-2013 |
| companies in the file | dead ones kept; survivors only | dead kept where they exist | rule |  | rule | Charter. Holes before 2014 |
| volume needed to be held | 0.5; 1; 5 M$ a day | 1 M$ | free | stocks to choose from, costs | to do |  |
| cleaning | strict; light; none | strict | paid | loss | later | Measures how much the results owe to our corrections |
| time step | day; night and day; half day; hour | night and day | paid | past given to the model | set aside | The hour is better since 2020, history too short; night and day already read apart |
| other inputs | prices only; + volumes; + accounts | prices; volumes in the VAE of the pipeline | rule |  | rule | Charter; volume scaled on its own past quarter, docs/pipeline/volume.txt |

### 2. What the model receives and aims at

| Choice | Values to compare | Today | Cost | Depends on | State | What we know |
|---|---|---|---|---|---|---|
| past given to the model | 1; 2; 5 years; fading | 5 years | paid | time step | measured in part | For links measured directly, fading over a year is best |
| memory of old risks | none; links of the whole past; library of past episodes | none | paid | latent layer, past given to the model | **measure again**: latent layer changed | A register of old risks adds no more than recent ones, falls included; a library read by the network gets under 1 % of the weight |
| what is guessed in training | hidden days of the same period; next 63; next 126 days | next 63 days | paid | loss, memory of old risks | measured | Hidden days or next days: no difference that counts (2010-2026, one draw) |
| market | kept; removed; its own column | kept | paid | loss | to do | 97 % of the risk of a spread portfolio |
| descriptions of stocks | 22 ranks; none | 22 ranks | paid | markets learned | measured in part | In invented markets, removing them leaves as many false links |
| loss | ordinary; each day counts the same; fat tails; falls count more | ordinary | paid | what is guessed in training | measured | Each day counts the same: not confirmed by new draws |

### 3. Learning before learning

| Choice | Values to compare | Today | Cost | Depends on | State | What we know |
|---|---|---|---|---|---|---|
| first lessons | none; invented markets; known groups; both, mixed or one after the other | none | paid | steps of training, latent layer | measured | Invented or narrow market first: not adopted, harm not shown |
| invented markets | neat blocks; overlapping risks, awake and asleep; drawn from real residues | overlapping, nested, asleep and awake | paid | first lessons | written | Same profile of links as America before 2018 (src/risknet/invented.py) |
| what is kept of the first lessons | all free; first layers frozen; slower rate | all free | paid | first lessons | after first lessons |  |

### 4. Model

| Choice | Values to compare | Today | Cost | Depends on | State | What we know |
|---|---|---|---|---|---|---|
| family | PCA well sized; shrinkage; DCC + shrinkage; linear; linear autoencoder; attention; VAE; student VAE | attention | paid | stocks per step, loss | measured | First trainings: attention first, linear second, textbook VAE last; a cheaper VAE beats the linear model, never the plain layer |
| latent layer | none; 64; 64 and the weak links they leave; 250 risks | 64 and the weak links they leave | paid | memory of old risks, first lessons | measured | At 3,000 steps, 64 with the weak links or 250 equal no layer. 16 lose much, 64 alone a little |
| few risks per stock | free; pushed to zero; varimax afterwards | varimax afterwards | paid | latent layer | to do | Decides whether the map can be read |
| size of the network | small; medium; large | medium | paid | markets learned, steps of training | measured | Three times wider, 3,000 steps: no better |
| strength of each risk | past size; learned size; follows the state of the market | learned size | paid | latent layer, memory of old risks | **measure again**: latent layer changed | Sizing repairs PCA: 14.7 to 27.7 % with 250 risks |
| volatility | apart, past year; apart, weighted past; learned together | apart, weighted past | paid | loss | measured | Weighted past: least moving portfolio 4 % calmer than with the past year; a network does no better (G29) |

### 5. Training

| Choice | Values to compare | Today | Cost | Depends on | State | What we know |
|---|---|---|---|---|---|---|
| stocks per step | 512; 1,024; all | 384 | paid | markets learned, size of the network | measured | 768: nothing in America, unstable in China |
| steps of training | 1,000; 3,000; 9,000 | 3,000 | paid | first lessons, size of the network | measured | From 1,000 to 3,000: the largest gain of the first trainings; the error on hidden companies is flat after 2,000. 9,000 worse than 3,000 beyond luck |
| runs averaged | 1; 3; 5 | 1 | paid | family | measured | Mean of three long networks: -14.8 and -19.0 against -13.0 and -15.9 for one (surprise x 1,000 less the linear model, 2010-2013 and 2014-2026). In use, almost nothing (24.2 % of moves told against 24.0); the owner wants one model |
| training again | never; 4 to 5 years; yearly; monthly; weekly; daily | every 4 to 5 years | paid | markets learned, first year | measured | Links: a network 12 years old loses 2 % of its gain. Weights starting from the index: learning again gives 0.77 against 0.71 since 2014 |
| history when training again | all; last 10 years | all | paid | training again | later |  |

### 6. Map

| Choice | Values to compare | Today | Cost | Depends on | State | What we know |
|---|---|---|---|---|---|---|
| how the map is drawn | layer of the model; taken from the links | layer of the model | free | latent layer | measured | Read in the layer: 54 real risks of 60; from the links of the same network 52; PCA 40 |
| number of risks shown | 10; 30; 60; 120 | 60 | free | how the map is drawn | **measure again**: how the map is drawn changed | Of 60 drawn 53 are real, of 120 about 70 |
| turning of the axes | none; varimax; least torsion | varimax | free | how the map is drawn | **measure again**: how the map is drawn changed | Varimax: found again more often than the order of PCA (25 against 16 of 60) |
| links refreshed | daily; monthly; quarterly; yearly | monthly | free | past given to the model | measured | Three months cost 5 %, a year 14 % |

### 7. Portfolio of stocks

| Choice | Values to compare | Today | Cost | Depends on | State | What we know |
|---|---|---|---|---|---|---|
| rule | same money; same risk per stock; least movement; even on the map; neutral on the map; most bets; the index less its risks; a network that starts from the index | network that starts from the index | free | family, how the map is drawn, number of risks shown, most in a stock, direction, stocks to choose from | **measure again**: how the map is drawn changed | Those that ignore company value lag the index by 3 to 6 points a year; starting from it keeps the return with 81 to 86 % of the volatility |
| market in the balance | apart; one risk among the others; capped | one risk among the others, with a small total risk | free | rule, direction | measured | Apart, 98 % of the risk stays in the market; counted without a small total risk: 18 stocks, deeper fall. At an equal share of the market, more evenness between latent risks changes nothing measurable (G30) |
| stocks to choose from | 200; 500; 1,500; all | 1,000 | free | rule | measured | Links are worth more with more stocks |
| most in a stock | none; 5 %; 2 %; 1 %; tied to volume | 5 % | free | rule, stocks to choose from | **measure again**: rule, stocks to choose from changed | 5 % costs little, 1 % kills the gain; for the balanced portfolio a price on the risk of the companies does as well and lets weights differ (G24) |
| least in a stock | none; 0.1 % | none | free | costs | to do |  |
| most in a group | none; 20 % per industry | none | free | rule | to do | What the map must do by itself |
| number of stocks held | free; 30; 100 | free | free | rule | later | A result, not an aim |
| direction | buy only; short up to 30 %; short up to 100 % | buy only | free | rule, costs | **measure again**: rule changed | Halves the movement again with perfect links |
| life of the portfolio | held; monthly; quarterly; when it drifts; daily | quarterly | free | costs, links refreshed, rule | to do | Passive against active |
| costs | none; by size and volume; doubled | by size and volume | rule |  | rule | Doubled as a check |
| day of trading | several starting days | one | free | life of the portfolio | to do | Luck of the calendar |

### 8. Stocks, bonds, cash

| Choice | Values to compare | Today | Cost | Depends on | State | What we know |
|---|---|---|---|---|---|---|
| mix | none; fixed; by volatility (stocks 1 to 6 times); small network | by volatility, stocks 3 times | free | rule, market in the balance | **measure again**: market in the balance changed | Falls almost halved; same Sharpe ratio as stocks over 1954-2025; a network does no better |
| shelters | long bonds; short bonds; cash; gold; raw materials; inflation bonds; another stock market | long bonds and gold | free | mix | measured | Bonds fail when rates rise; gold helped in 2022-2025; raw materials did not; China lowers volatility |

### 9. Judging (fixed before, never tuned)

| Choice | Values to compare | Today | Cost | Depends on | State | What we know |
|---|---|---|---|---|---|---|
| judge of the map | likelihood of hidden days; of the next days; agreement of links | next days | free | what is guessed in training | to do | All three given; one decides |
| market never seen | China; America; hidden companies | China and hidden companies | free | markets learned | rule |  |
| years judged | 2006-2013 to choose; 2014-2026 to describe; after 2026 to prove | as listed | rule |  | rule |  |
| benchmarks | S&P 500; same money; index + bills at equal volatility; fixed mix; least movement on shrinkage; map with random axes | all | rule |  | rule |  |
| loss when a company fails | 30 %; 100 % | 30 % | free | rule | to do |  |

### Pipeline V0: taken out, to add back one by one

| Choice | Values to compare | Today | Cost | Depends on | State | What we know |
|---|---|---|---|---|---|---|
| E1 open, high, low; night and day | out; in | out | paid |  | later | used by attention, never isolated |
| E2 China | out; in | out | paid |  | later | attention transfers to China |
| E3 Europe and Japan | out; in | out | paid |  | later | no data at Tiingo |
| E4 1,000 or 1,500 stocks | out; in | out | paid |  | later | higher ceiling, more noise |
| E5 expected volatility, clipping, Student likelihood | out; in | out | paid |  | later | first test after V0 |
| E6 window of 504 or 2,520 days | out; in | out | paid |  | later | 1,260 best for PCA |
| E7 market removed first | out; in | out | paid |  | later | done by attention |
| E8 memory of sleeping risks | out; in | out | paid |  | later | three forms, no gain |
| E9 forecast volatility in the covariance | out; in | out | paid |  | later | -4 % of volatility |
| E10 dropout, weight decay, beta | out; in | out | paid |  | later | price of information decisive in older VAEs |
| E11 price on the risk of companies | out; in | out | paid |  | later | 70 stocks that count against 22, like Sharpe ratio |
| E12 weights learned end to end | out; in | out | paid |  | later | no gain measured |
| E13 links at several horizons, denoised, lagged | out; in | out | paid |  | later | never isolated |
| E14 links in falls, shared agitation | out; in | out | paid |  | later | never isolated |
| E15 22 descriptions of stocks | out; in | out | paid |  | later | needed by attention as trained |
| E16 hourly prices | out; in | out | paid |  | later | better links, no past before 2017 |
| E17 bonds, gold, cash | out; in | out | paid |  | later | later stage |
