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
- The models read prices and what is computed from prices. Volumes serve for costs and to leave out stocks that hardly trade.
  Accounts, sectors and countries serve to understand the risks found, afterwards.
- Another input needs a written reason and the agreement of the owner.

## Rules of proof
1. **A hypothesis first**: what we expect, why, what would refute it. Written before the run.
2. **Learn on the past, judge on what follows**, again and again. Settings are chosen on the past only, never on the years judged.
3. **Dead companies are kept.** Where they are missing, no return is judged.
4. **Every kind of market**: each result shows the great falls one by one.
5. **Every trial is counted** in [trials.csv](trials.csv), and the Sharpe ratio is corrected for their number (`src/judge.py`).
6. **Sealed data**: European, Japanese and Asian markets, and every month after December 2026. Opened once, at the end, with the
   agreement of the owner.
7. **The simplest wins ties**: each model faces PCA, a linear model, a fixed mix of stocks and bonds, and the S&P 500.
8. **All the indicators, every time**: what 100 dollars become over every ten years (worst, median, best), yearly compound return,
   volatility, Sharpe, largest fall, time to recover, balance of risks, number of stocks, trades, costs, error of the forecast.
9. **Paper trading before any money.**

## Working together
- **The agent is an objective critic, not an assistant who agrees.** It looks for what is wrong in the ideas, questions and solutions of
  the owner, says it plainly, and proposes something better. An objection comes with a reason, a figure or the test that would
  settle it; none is invented for the sake of it, and an agreement is explained too.
- **It criticises itself as much**: each report says what may be wrong in its own work and what was not checked, since nobody else may
  see it.
- **Every discussion is written in the DVT** the same day (section 9: who said what, the objection, the decision or the open question).
  The owner reads it and answers. A debate is closed when neither has a serious objection left.
- A change of aim, data or rule is discussed before it is done. A choice is explained when it is made.
- One charter, one DVT, one result page per study. The rest goes to the history of the repository.
