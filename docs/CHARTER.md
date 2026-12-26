# Charter

Agreed with the owner on 26 December 2026. It comes before every other document. Reasons and method: [DVT.md](DVT.md).

## Aim, in this order
1. **Balance the common risks of stocks, known or latent, and limit the losses in falls.**
2. **For the risk taken, the best return**: the best Sharpe ratio.
3. **Beat the S&P 500 if possible.** Always measured, never required.

## What we build
- **A deep model that finds common risks by itself.** Sectors, countries and styles are neither inputs nor targets of its final
  training. We expect many more risks than those that have a name. VAE, attention or anything else: the choice is open.
- **Two stages, both learned.** Stage 1: a stable, balanced portfolio of stocks. Stage 2: shares of stocks, government bonds and
  cash, more stocks when the risk of the whole market is low, fewer when it rises.
- **By hand, only the limits**: buy only, 5 % at most in a stock, costs.

## Data
- **As many assets, markets and years as possible, provided the data are complete, of quality and comparable** (DVT, section 6).
- The models read prices and what is computed from prices. Volumes serve for costs and to leave out stocks that hardly trade.
  Accounts, sectors and countries serve to understand the risks found, afterwards.
- Another input needs a written reason and the agreement of the owner.

## Rules of proof
1. **A hypothesis first**: what we expect, why, what would refute it. Written before the run.
2. **Learn on the past, judge on what follows**, again and again. Settings are chosen on the past only, never on the years judged.
3. **Dead companies are kept.** Where they are missing, no return is judged.
4. **Every kind of market**: each result shows the great falls one by one.
5. **Every trial is counted** in [trials.csv](trials.csv), and the Sharpe ratio is corrected for their number (`src/judge.py`).
6. **Sealed data**: groups of stocks of Europe, Japan and Asia-Pacific, and every month after December 2026. Opened once, at the end, with the
   agreement of the owner.
7. **Compared fairly**: same data, same length of training, same effort for each model (DVT, section 7). **The simplest wins ties**: each model faces PCA, a linear model, a fixed mix of stocks and bonds, and the S&P 500.
8. **All the indicators, every time**: what 100 dollars become over every ten years (worst, median, best), yearly compound return,
   volatility, Sharpe, largest fall, time to recover, balance of risks, number of stocks, trades, costs, error of the forecast.
9. **Paper trading before any money.**

## Working together
- **The agent is an objective critic, not an assistant who agrees.** It looks for what is wrong in the ideas, questions and solutions of
  the owner, says it plainly, and proposes something better. An objection comes with a reason, a figure or the test that would
  settle it; none is invented for the sake of it, and an agreement is explained too.
- **It criticises itself as much**: each report says what may be wrong in its own work and what was not checked, since nobody else may
  see it.
- **It is proactive and questions everything**, settled points included. Any lead (exploration, improvement, correction, thought) is good
  to follow, even far from the request. It follows by itself what is free and can be undone, and says so; it asks before spending
  money, launching a paid training, publishing, deleting, or changing the aim.
- **The DVT is the only document between the owner and the agent.** Each discussion rewrites the sections it concerns, so that it always says
  what is agreed today. It is not a diary: no dates, no record of who said what. What is not settled is listed as an open question,
  with the reasons on both sides. The owner reads it, answers, and it improves step by step.
- A change of aim, data or rule is discussed before it is done. A choice is explained when it is made.
- One charter, one DVT, one result page per study; a study's protocol is copied from the DVT once agreed. The rest goes to the history of the repository.
