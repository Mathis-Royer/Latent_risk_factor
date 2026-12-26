# Project structure

Generated on 2026-12-26 from `git ls-files` (tracked and untracked, not ignored); each description is the first line of
the module docstring or of the Markdown title, so it says what the file claims to do. Regenerate after adding or moving
modules rather than editing by hand. `__init__.py` files and the raw audit reports are omitted.

## Top level

```
AGENTS.md, CLAUDE.md      # agent entry point (CLAUDE.md imports AGENTS.md)
.agents/                  # agent rules: common/ and stacks/ (kit-owned copies), project/ (this project), skills/
.claude/settings.json     # Claude Code adapter: permissions, plugins (hooks come from the agent-kit plugin)
pyproject.toml, uv.lock   # dependencies (uv sync --all-extras)
README.md                 # setup, MOSEK licence, data, usage
ISD_methodology.md        # agent-orchestration method used to write the ISD (process, not strategy)
data/                     # merged panel (Git LFS) + Tiingo metadata; raw per-ticker cache ignored (data.md)
results/                  # run outputs (ignored); runs/ = TensorBoard logs
```

## Code, tests, scripts, notebooks, docs

```
docs/
    Benchmark_latent_risk_factor.md                  # Procédure de Benchmarking — Latent Risk Factor Discovery Strategy
    DVT_strategie_facteurs_risque_latents_v4_1.md    # Latent Risk Factor Discovery Strategy
    ISD_vae_latent_risk_factors.md                   # ISD — VAE Latent Risk Factor Discovery Strategy
    REDESIGN.md                                      # Latent Risk Factor Discovery — Redesign of record
    analyse_critique_strategie.md                    # Analyse Critique de la Stratégie de Facteurs de Risque Latents
    architecture_survey.md                           # Deep latent risk-factor models for factor risk budgeting: a literature-grounded architecture st
    assertions/
        cross_reference_report.md                    # Cross-Reference Report: Test Suite vs Reference Documents
    audit_forecast_vae/
        INDEX.md                                     # Why every model looked alike: audit of the forecast VAE pilots (2026-12-25)
        check1_ladder.py                             # Why do the arms look alike? Ladder of errors, noise of the differences, similarity of the matri
        check2_balance_score.py                      # Is the balance score itself trustworthy? Same portfolios, several referees, ceiling, starting p
        check3_pair_information.py                   # Which price/volume information forecasts FUTURE co-movement of stock pairs (market removed), an
        check4_pair_portfolios.py                    # Which price/volume information forecasts FUTURE co-movement of stock pairs (market removed), an
        check5_cross_quarters.py
        check6_cross_ablation.py
    audit_portfolio/
        INDEX.md                                     # Why a better risk forecast did not give a better portfolio, and what learning the portfolio dir
        cache_matrices.py                            # Save predicted matrices, vol and future returns for the 22 judged quarters
        d1.py
        d10.py                                       # Same forecasts, same goal (lowest variance), only the constraint changes
        d11.py                                       # How much is there to gain? Same classical method fed with better and better knowledge, never ov
        d12.py                                       # Is the monthly refresh gain real once trading is paid? Whole-period daily portfolio, 2006-2021,
        d13.py                                       # Cash when forecast risk is high (cap 100% invested), against the same average amount of cash he
        d14.py                                       # Learning curve: models fitted on more and more years, all judged on the same quarters
        d15.py
        d16.py                                       # Cash rule on every method's own daily returns, 2016-2021 (portfolios of the confirmation run)
        d17.py                                       # Why the cash rule worked in 2016-2021 and not in 2023-2026, and what it does over 63 years of U
        d18.py                                       # Models that never saw a real stock; where pretraining helps; does it reach the large risks?
        d3.py                                        # Ceiling, reliability of the score, optimizer check, sensitivity to cap and alpha
        d4.py
        d5.py                                        # Which score of realised balance is reproducible (odd/even days) and rewards foresight? 2006-201
        d6.py                                        # On the 22 used quarters: old forecasts, new score, new solver. Also solver convergence
        d9.py
    audit_session_40288734/
        INDEX.md                                     # Independent review of the price-only risk experiments
        REPRODUCE.md                                 # Verification record
        checks.py                                    # Small falsification tests for the audited session. No training, network or vendor access
        execution.py                                 # Replay the released backtest, then change only the information cutoff and audit aggregate costs
        forecast.py                                  # Re-score the frozen networks on 43 non-overlapping windows. Run from the repository root
        orders.py                                    # Audit rebalance orders separately from weights already held. Dates match the cash protocol
    audit_session_40288734_claude/
        INDEX.md                                     # Independent audit of session 40288734 (2026-12-25)
        ablation.py                                  # Which part of the frozen network carries its advantage? One part is switched off at a time, not
        books.py                                     # Does a better forecast lower the risk of a book that follows views and hedges the rest?
        checks.py                                    # Small checks behind the audit, each a few seconds to half a minute
        control_training.py                          # The control missing from the pretraining test: same network without latent layer, REAL stocks o
        errors.py                                    # Forecast error of every model, recomputed with independent code and with statistics that allow
        fresh_panel.py                               # Panel of the stocks ranked 501 to 1000 by traded value at each refresh: same rules as the audit
        index_fund.py                                # Same question as books.py for a fund that cannot sell short: long only, judged against the equa
        matrices.py                                  # Store, for every separate quarter from 2016 on, the correlation matrix forecast by each frozen
        shared.py                                    # Statistics and classical estimator shared by the audit scripts (run them from the project root)
        small_models.py                              # Can a small readable model do what the network does? Same panel, years, choice dates and loss a
    audit_theory/
        INDEX.md                                     # Theory audit 2026-11-07 — Index
        REDESIGN.md                                  # Latent Risk Factor Discovery — Systemic Redesign (theory audit, 2026-11-07)
        findings.jsonl
    audit_v5/
        INDEX.md                                     # Strategy re-audit v5 — Index
        REDESIGN.md                                  # Strategy re-audit v5 — Systemic redesign proposal
        findings.jsonl
    cash_rule_protocol.md                            # Single test on 2023+: protocol fixed on 2026-12-25, before any performance after 2021 was compu
    cross_vae.md                                     # Cross-sectional VAE: design and first pilot (2026-12-25)
    cross_vae_final_protocol.md                      # Final test of the cross-stock VAE: protocol fixed on 2026-12-25, before the v2 data were opened
    data_preprocessing_diagnostic.md                 # Data Preprocessing Pipeline Diagnostic
    diagnostic.md                                    # Guide d'Interprétation des Diagnostics
    divergences.md                                   # DIVERGENCES CODE vs DOCUMENTS DE REFERENCE (ISD / DVT)
    forecast_vae.md                                  # Forecast VAE: protocol
    implementation_decisions.md                      # Implementation Decisions Log
    literature_review_idiosyncratic_risk.md          # Idiosyncratic Risk: Literature Review
    literature_review_strategy.md                    # Literature Review: Strategy Analysis
    pretraining.md                                   # Pretraining the cross-stock VAE: rules fixed on 2026-12-25, before any result
    redesign_review.md                               # Independent review of the redesign of record
    risknet/
        INDEX.md                                     # Risk models on every tradable stock: results
        checks.py                                    # Questions asked after the final accounts, to explain them. Run from the project root
        protocol.md                                  # Risk models on every tradable stock: protocol
    sigma_z_ewma_justification.md                    # Justification: sigma_z_ewma_half_life = 0
    signal/
        INDEX.md                                     # A signal that earns more than its costs, buying only: results
        checks.py                                    # Questions asked around the final test, to understand it. Run from the project root
        protocol.md                                  # A signal that earns more than its costs, buying only: protocol
    strategic_paths_post_v2.md                       # Strategic Paths After V2 Diagnostic — Decision Framework
    strategy_comparison.md                           # Strategy Comparison: Uniform Entropy vs Sortino-Budgeted Factor Risk Parity
    strategy_philosophy.md                           # Strategy Philosophy — Latent Risk Factor Discovery
notebooks/
    dashboard.ipynb
    diagnostic_experiments.ipynb
scripts/
    backtest_cash.py                                 # Stocks plus a variable share of cash, judged on the Sharpe ratio above the Treasury-bill rate
    build_market.py                                  # Build the market file, the one data file that every study reads: every stock, every day, from t
    build_monthly.py                                 # Write data/panels/monthly.npz: every ordinary share listed in America since 1963, dead ones inc
    build_panel.py                                   # Build the compact, point-in-time panel used by the forecast VAE from a merged Tiingo Parquet fi
    build_pretrain.py                                # Two markets to pretrain on, from the daily portfolios of Kenneth French (1926 on, dead companie
    compare_styles.py                                # Latent-risk portfolios against portfolios balanced over the classical named factors
    download_sp500.py                                # Download S&P 500 index data for the SP500TotalReturn benchmark
    download_tiingo.py                               # Download US equity daily data from Tiingo API with persistent storage
    evaluate_allocator.py                            # Pool the judged quarters of scripts/train_allocator.py over folds and seeds
    evaluate_cross_vae.py                            # Portfolios of the cross-sectional VAE on the judged quarters of every fold, against its twin an
    evaluate_forecast_vae.py                         # Compare trained models with simple portfolios on dates never used in training
    evaluate_pretraining.py                          # Effect of pretraining on the risk forecast, on the portfolios and on the Sharpe ratio (docs/pre
    evaluate_risknet.py                              # Judge the risk models on years they did not learn from. Every model gets every figure, every ti
    evaluate_signal.py                               # Does a forecast of returns make a portfolio that only buys earn more than its costs? Rules: doc
    modal_job.py                                     # Train the forecast VAE on a Modal GPU, driven from this machine and billed by the second
    modal_risknet.py                                 # Train and judge the risk models on a rented GPU, billed by the second
    run_benchmarks.py                                # CLI entry point for benchmarks only (no VAE training)
    run_diagnostic.py                                # CLI entry point for comprehensive pipeline diagnostic
    run_walk_forward.py                              # CLI entry point for the complete walk-forward validation
    train_allocator.py                               # Learn portfolios end to end, starting from the correlation models, and judge them on years used
    train_cross_vae.py                               # Train the cross-sectional VAE next to its control arms, and judge all on years used for neither
    train_forecast_vae.py                            # Train the arms of the forecast-VAE experiment, one after the other, on any machine (Colab inclu
    train_risknet.py                                 # Train the risk models on every tradable stock
    watch_training.py                                # Show the trainings now running on Modal in TensorBoard: http://localhost:8765
src/
    benchmarks/
        base.py                                      # Abstract base class for all benchmark models
        equal_weight.py                              # MOD-010: Equal-weight (1/N) benchmark
        erc.py                                       # MOD-013: Equal Risk Contribution (ERC) benchmark via Spinu (2013)
        inverse_vol.py                               # MOD-011: Inverse volatility benchmark
        min_variance.py                              # MOD-012: Minimum variance benchmark (Ledoit-Wolf shrinkage)
        pca_factor_rp.py                             # MOD-014: PCA factor risk parity benchmark
        pca_vol.py                                   # MOD-015: PCA + realized volatility variant
        sp500_index.py                               # S&P 500 index benchmark (price return)
    config.py                                        # Centralized configuration for the VAE Latent Risk Factor pipeline
    data_pipeline/
        crisis.py                                    # Crisis labeling via VIX threshold on expanding training window
        data_loader.py                               # Stock data loading: synthetic CSV generation (Phase A) and file loading
        features.py                                  # Trailing realized volatility computation for the data pipeline
        returns.py                                   # Log-return computation with missing value handling and delisting imputation
        tiingo_keys.py                               # Resolve Tiingo API keys without ever hardcoding them in tracked files
        universe.py                                  # Point-in-time universe construction and delisting handling
        windowing.py                                 # Sliding window creation with per-window z-score normalization
    diagnostics/
        e2e_diagnostics.py                           # End-to-end pipeline diagnostics: determinism, alignment, universe tracking
        factor_diagnostics.py                        # Factor model diagnostics: eigenvalue analysis, shrinkage quality, regression stability
        portfolio_diagnostics.py                     # Portfolio optimization diagnostics: budget conservation, gradient analysis, frontier quality
        vae_diagnostics.py                           # VAE-specific diagnostics: posterior quality, KL analysis, sampling significance
    forecast_vae/
        allocate.py                                  # Portfolios learned end to end: the weights come out of the network and are scored on the risk t
        cross.py                                     # Cross-sectional VAE: reads all the stocks of a date together and outputs one coherent correlati
        data.py                                      # Point-in-time, price-only inputs for the forecast VAE
        model.py                                     # Conditional VAE whose decoder is a factor risk model of FUTURE returns
        monitor.py                                   # Decide during training whether to go on, change a setting, or stop
        portfolio.py                                 # Portfolios built from a covariance forecast, and how balanced their risk turned out to be
        train.py                                     # Training loop: resumable, monitored, and steerable from outside through control.json
    inference/
        active_units.py                              # Active Unit (AU) measurement and statistical truncation
        composite.py                                 # Latent factor inference: stride-1 encoding and aggregation to exposure matrix B
    integration/
        action_specs.py                              # Machine-readable action specifications for diagnostic recommendations
        colab_drive.py                               # Google Drive integration for Colab persistence
        composite_scores.py                          # Composite diagnostic scores for the VAE Latent Risk Factor pipeline
        decision_rules.py                            # Decision rules engine for automated diagnostic interpretation
        diagnostic_experiments.py                    # Diagnostic experiments for systematic component substitution and parameter sweeps
        diagnostic_plots.py                          # Diagnostic plot generation for the full pipeline
        diagnostic_report.py                         # Diagnostic report generation in Markdown, JSON, and CSV formats
        diagnostic_schema.py                         # JSON Schema for diagnostic output validation
        diagnostics.py                               # Comprehensive diagnostic collection for the full pipeline
        notebook_helpers.py                          # Notebook helper functions for config assembly, JSON export, and diagnostic execution
        pipeline.py                                  # Full end-to-end pipeline orchestrator
        pipeline_state.py                            # Pipeline state management for incremental checkpointing and resume
        reporting.py                                 # Results compilation and report generation
        statistical_tests.py                         # Statistical tests for walk-forward comparison
        visualization.py                             # Visualization helpers for notebook dashboard display
    portfolio/
        cardinality.py                               # Cardinality enforcement for semi-continuous portfolio constraints
        constraints.py                               # Portfolio constraints and penalty functions
        entropy.py                                   # Two-layer Shannon entropy on factor risk contributions and its gradient
        frontier.py                                  # Variance-entropy frontier computation
        momentum.py                                  # Cross-sectional momentum signal (12-1 month)
        sca_solver.py                                # Sequential Convex Approximation (SCA) solver with Armijo backtracking
    returns/
        account.py                                   # What a portfolio that only buys would have earned, month by month, after its costs, dead compan
        daily.py                                     # The same portfolios on the daily file, with the repaired daily account: orders pass at the clos
        models.py                                    # Three ways to turn the 209 signals of a stock into a forecast of its return over the next month
        monthly.py                                   # Every ordinary share listed in America since 1963, month by month, dead ones included, with 209
    risk_model/
        conditioning.py                              # Conditioning guard for cross-sectional regression
        covariance.py                                # Covariance estimation: Sigma_z (Ledoit-Wolf), D_eps (idiosyncratic), Sigma_assets assembly
        factor_quality.py                            # Factor quality metrics for diagnostic purposes
        factor_regression.py                         # Cross-sectional factor regression (OLS / iterative WLS)
        rescaling.py                                 # Dual rescaling of exposure matrix B_A
    risknet/
        backtest.py                                  # What a portfolio would really have earned, day by day, after everything it has to pay
        classic.py                                   # The estimators every model has to beat: nothing is learned, they read the past through one wind
        data.py                                      # Point-in-time inputs of the risk models, built in batches on the device that trains
        model.py                                     # Forecast of the correlations of all the stocks of a date, from the way they moved together in t
        portfolio.py                                 # Portfolios that covariance forecasts lead to. All the models of a date are solved together, eac
        reference.py                                 # Check the vendor's prices against a reference: the returns of every company, dead ones included
        train.py                                     # One ordinary recipe for every architecture, written before the runs: nothing is chosen on later
        volatility.py                                # Volatility expected for each stock over the coming weeks, shared by every correlation model
    training/
        batching.py                                  # Curriculum batch sampler for VAE training
        early_stopping.py                            # Early stopping with best checkpoint restoration
        scheduler.py                                 # Learning rate scheduler wrapper
        trainer.py                                   # VAE Training loop with curriculum batching, early stopping, and LR scheduling
    utils.py                                         # Hardware adaptation utilities: device detection, backend config, DataLoader kwargs, AMP config
    vae/
        build_vae.py                                 # VAE architecture construction: sizing rules and factory function
        decoder.py                                   # VAE Decoder: Linear projection + Transposed residual body + Output head
        encoder.py                                   # VAE Encoder: InceptionHead + Residual body + Projection to latent space
        loss.py                                      # VAE Loss computation: three modes (P/F/A), crisis weighting, co-movement loss
        model.py                                     # VAEModel: top-level VAE wrapper combining encoder and decoder
    validation.py                                    # Centralized validation utilities for runtime checks
    walk_forward/
        folds.py                                     # Walk-forward fold scheduling
        metrics.py                                   # Walk-forward metrics: 3 layers of evaluation
        oos_rebalancing.py                           # Out-of-sample periodic rebalancing simulation
        phase_a.py                                   # Phase A: Hyperparameter selection via nested validation
        phase_b.py                                   # Phase B: Deployment run
        selection.py                                 # Walk-forward fold scoring and final selection criterion
tests/
    fixtures/
        known_solutions.py                           # Known analytical solutions for verification of portfolio optimization,
        synthetic_data.py                            # Deterministic synthetic data generators for all unit and integration tests
    integration/
        test_e2e_pipeline.py                         # End-to-end integration test: synthetic 100-stock, 16-year pipeline
        test_integration.py                          # Integration tests for MOD-016: E2E pipeline orchestration
        test_pipeline_stages.py                      # Integration tests: verify data flows correctly between pipeline stages
        test_walk_forward.py                         # Integration tests for MOD-009: Walk-forward validation
    unit/
        test_allocate.py                             # Tests of the portfolios learned end to end
        test_backtest_cash.py                        # Tests of the share of cash
        test_benchmarks.py                           # Unit tests for MOD-010 to MOD-015: Benchmark models
        test_build_market.py                         # The market file: errors of the vendor are not returns, and only companies can be held
        test_build_pretrain.py                       # Tests of the pretraining markets
        test_colab_drive.py                          # Unit tests for Google Drive persistence in Colab
        test_compare_styles.py                       # Tests of the portfolios balanced over named factors
        test_composite_scores.py                     # Unit tests for composite diagnostic scores
        test_config_validation.py                    # Tests for config dataclass __post_init__ validation
        test_conventions.py                          # Tests for the 10 project conventions (CONV-01 to CONV-10)
        test_cross_vae.py                            # Tests for the cross-sectional VAE: no look-ahead, valid matrices, starts as its twin, sees who
        test_data_pipeline.py                        # Unit tests for MOD-001: Data pipeline
        test_data_quality.py                         # Data quality and consistency tests for the Tiingo pipeline
        test_decision_rules.py                       # Unit tests for decision rules and causal graph analysis
        test_diagnostic_additions.py                 # Unit tests for the new diagnostic additions
        test_diagnostic_experiments.py               # Unit tests for diagnostic experiments module (src/integration/diagnostic_experiments.py)
        test_diagnostics.py                          # Unit tests for the diagnostics package
        test_divergences.py                          # Tests verifying alignment between the code and the reference documents
        test_download_tiingo.py                      # Tests for the Tiingo download script: quota messages, stock selection, progress file, price fil
        test_edge_cases.py                           # Edge case and defensive tests for pipeline robustness
        test_factor_quality.py                       # Unit tests for factor quality diagnostics module
        test_forecast_portfolio.py                   # Tests for the point-in-time universe, the balanced portfolio and its referee
        test_forecast_vae.py                         # Tests for the forecast VAE: no look-ahead, exact likelihood, learning, monitor rules, resume
        test_inference.py                            # Unit tests for the inference module (src/inference/)
        test_interface_contracts.py                  # Interface contract tests verifying dtype and shape at every pipeline stage boundary
        test_invariants.py                           # P0-priority tests for the 12 critical invariants (INV-001 to INV-012)
        test_loss_function.py                        # Unit tests for the VAE loss computation module (src/vae/loss.py)
        test_monthly.py                              # The monthly base rebuilt from published signals: returns, values and dead companies must come b
        test_oos_rebalancing.py                      # Unit tests for OOS periodic rebalancing simulation
        test_pipeline_state.py                       # Unit tests for pipeline state management
        test_portfolio_optimization.py               # Unit tests for the portfolio optimization module (MOD-008)
        test_reference.py                            # Prices against the reference: who is behind each symbol, and which returns are wrong
        test_returns.py                              # Accounts and models of the monthly study, on a small invented market
        test_risk_model.py                           # Unit tests for the risk model module (MOD-007)
        test_risknet_backtest.py                     # The account of src/risknet/backtest.py, on cases small enough to be checked by hand
        test_risknet_model.py                        # Inputs, models, portfolios and tables of src/risknet on a small artificial market
        test_tiingo_keys.py                          # Tests for Tiingo API key resolution (env var → Colab Secrets → gitignored file)
        test_training.py                             # Unit tests for the VAE training module (src/training/)
        test_utils.py                                # Unit tests for hardware adaptation utilities (src/utils.py)
        test_vae_architecture.py                     # Unit tests for MOD-002: VAE architecture
        test_validation.py                           # Unit tests for centralized validation utilities
        test_visualization.py                        # Unit tests for visualization helper functions
        test_walk_forward_detailed.py                # Unit tests for walk-forward validation details
```

## Data and outputs outside git

`data/tiingo_us_equities.parquet` (469 MB) is versioned with Git LFS (`.gitattributes`); the rest is local only.

| Path | Content | Used by |
|---|---|---|
| `data/tiingo_raw/*.parquet` | one raw Parquet per ticker from the Tiingo API (ignored) | `scripts/download_tiingo.py --phase merge` |
| `results/diagnostic_runs/<timestamp>/` | diagnostic reports, plots, checkpoints (on Drive when on Colab) | `scripts/run_diagnostic.py`, notebooks |
| `~/mosek/mosek.lic` | MOSEK licence | CVXPY solvers |
