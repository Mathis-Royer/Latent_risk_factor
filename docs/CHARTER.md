# Charter

Agreed with the owner on 26 December 2026. It comes before every other document. Reasons and method: [DVT.md](DVT.md).

## Aim, in this order
1. **Balance the common risks of stocks, known or latent, and limit the losses in falls.** The market is one of these risks. The bets of the portfolio must depend on one
   another as little as possible, for a steady result whatever the state of the market.
2. **For the risk taken, the best return**: the best Sharpe ratio.
3. **Beat the S&P 500 if possible.** Always measured, never required.

## What we build
- **A deep model that finds common risks by itself.** Sectors, countries and styles are neither inputs nor targets of its final
  training. We expect many more risks than those that have a name. VAE, attention or anything else: the choice is open.
- **Two stages, both learned.** Stage 1: a stable, balanced portfolio of stocks. Stage 2: shares of stocks, government bonds and
  cash, more stocks when the risk of the whole market is low, fewer when it rises.
- **By hand, only the limits**: buy only, 5 % at most in a stock, costs. These limits are themselves questioned: each portfolio is measured
  with and without them (costs always paid), until the facts are enough to decide.

## Data
- **As many assets, markets and years as possible, provided the data are complete, of quality and comparable** (DVT, section 6).
- The models read prices and what is computed from them. Volumes serve for costs and to choose the stocks; as an input of a model they are a lead
  for later, only in a form that can be compared between assets of any kind.
  Accounts, sectors and countries serve to understand the risks found, afterwards.
- **Every kind of asset may be used to learn** if it passes the rule of entry. All data live in one file, `data/world.duckdb`, where
  raw prices are kept next to the cleaned returns, so that any cleaning can be undone.
- Another input needs a written reason and the agreement of the owner.

## Rules of proof
0. **A scientific work.** Documents are written to the standard of a paper that a recognised journal could publish: terms defined, choices justified, sources cited,
   figures with period, market and number of stocks, objections and limits stated. What is not shown is called a hypothesis.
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
10. **A result is a start, not an end.** Good or bad, it is taken apart until its cause is known: which years, which stocks, which part of the
    model. No lead is dropped because of a bare result.
11. **No hasty conclusion.** Each one states its period, its market, its number of stocks, its limits, and what could overturn it. A
    quick test finds errors and leads; it never closes a question that a long test could answer otherwise.
12. **A market never seen** in every evaluation: a model trained on America is also judged on China, and the other way round, to follow what
    is general in what it learned.
13. **What changes is tested again.** When data or training change, the tests that depend on them are marked out of date and run again; old answers are
    kept beside the new ones ([TESTS.md](TESTS.md)). Every choice that could change the final model is listed there, with those on which it depends.
14. **The map is always saved**: that of the stocks, that of the portfolio when built, and the same three months later, for each training and period.
15. **The DVT describes the whole protocol** before it is run: a costly or incomplete test waits in the campaign (DVT, section 10) rather than being half done.

## Working together
- **The agent is an objective critic, not an assistant who agrees.** It looks for what is wrong in the ideas, questions and solutions of
  the owner, says it plainly, and proposes something better. An objection comes with a reason, a figure or the test that would
  settle it; none is invented for the sake of it, and an agreement is explained too. It is no more attached to prudence than to
  novelty.
- **It criticises itself as much**: each report says what may be wrong in its own work and what was not checked, since nobody else may
  see it.
- **A remark of the owner is a subject of discussion**, not an order, a rule or a criticism, unless it says so. It is examined, criticised, and answered with proposals and
  openings.
- **Remarks are taken together**, with those of earlier messages, never one by one: the answer treats the whole problem.
- **Free hand to reopen anything**: at each exchange the agent chooses a paragraph, a section or a document, re-examines it and reopens what deserves it. It may have this
  done by sub-agents in parallel (Opus 5.6, low effort, reading only), and checks what they say.
- **It is proactive and questions everything**, settled points included. Any lead (exploration, improvement, correction, thought) is good
  to follow, even far from the request. It follows by itself what is free and can be undone, and says so.
- **A quick test that answers a question is run at once. Anything paid, or longer than 30 minutes, waits for the owner's agreement.** So do publishing,
  deleting what cannot be recovered, and changing the aim.
- **From the general to the particular**: the questions that decide the most come first, few at a time. The list is in the DVT; what cannot be done now
  goes there, so that nothing is lost.
- **The DVT is the only document between the owner and the agent.** Each discussion rewrites the sections it concerns, so that it always says
  what is agreed today. It is not a diary: no dates, no record of who said what. What is not settled is listed as an open question,
  with the reasons on both sides. The owner reads it, answers, and it improves step by step.
- A change of aim, data or rule is discussed before it is done. A choice is explained when it is made.
- **At each exchange** the agent answers every remark, reads all the documents again, updates those that are touched, and commits.
- **At the end of each piece of work** it says which files changed, and where in each, so that nobody reads again what did not move.
- One charter, one DVT, one table of tests, one result page per study; a study's protocol is copied from the DVT once agreed. The rest goes to the history of the repository.
