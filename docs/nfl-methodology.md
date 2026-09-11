# NFL research protocol v2

The question is whether Neraium's multivariate structural and relational measurements add predictive information beyond ordinary football features and the betting market. Structural change is not inherently good or bad, and a team in `HIGH_SHIFT` is not inherently a bet.

This is a fixed research specification, not a search for profitable historical parameters. Freeze its code, configuration, input snapshots and decision policy before evaluating a new sample. Changing them constitutes a new experiment. No dataset in this repository establishes an NFL betting edge.

## Data and timing

Play-by-play comes from [nflverse release files](https://github.com/nflverse/nflverse-data/releases/tag/pbp); schedules come from [nflverse/nfldata](https://github.com/nflverse/nfldata). Attribution: nflverse contributors. Consult upstream licensing before redistributing the datasets. The [nflverse publication schedule](https://nflreadr.nflverse.com/articles/nflverse_data_schedule.html) describes nightly updates and later corrections.

A raw snapshot is downloaded once, hashed and retained. Acquisition timestamps are factual. Historical game-data availability is **modeled as kickoff + 48 hours**, a deliberately delayed publication proxy. To predict at `decision_at`, a team-game must have both `kickoff < decision_at` and `available_at < decision_at`. The default historical decision is kickoff minus 24 hours. Strict inequality excludes a game at its exact availability boundary. Quote observations may equal the decision time, but must precede kickoff. No final scores, game totals, final quarterback/stadium weather fields or close columns are in predictor allowlists.

Team-game statistics are post-game measurements. Season-to-date and trailing 3/5 states are explicitly rebuilt using only eligible earlier team-games. The season boundary resets history; the pipeline does not quietly assume offseason roster/coach continuity. Rest measures elapsed days since the most recent eligible game, not an invented seven days for a team's first game. Unknown features stay NaN until a training-only imputer handles them.

**Source-vintage limit:** current nflverse downloads contain corrected historical facts and finalized schedules. A 48-hour lag is not proof of the exact original publication time, nor does it reconstruct announcements of later schedule changes. This system prevents downstream future-row/model/quote leakage, but these inputs do not support a certified as-published replay. Research findings would remain conditional on that reconstruction and need confirmation on prospectively archived forecasts/quotes before operational use. Do not relabel a reconstructed sample as point-in-time-certified data.

## Expected points without a future-trained upstream model

Using a freshly regenerated historical EPA column can import the upstream expected-points model's later training vintage. The predictive feature path therefore does **not** consume nflfastR's supplied `epa`, `ep`, `success`, win probability or betting-adjusted fields.

Instead, `PriorSeasonEP` fits only on requested **earlier seasons** and freezes that model for the entire next season. It estimates the signed value of the next score before the end of the half: TD = 7, FG = 3, safety = 2, no score = 0. Fixed TD value abstracts from actual extra points and two-point decisions. Overtime is a separate half. Down, distance (5-yard bins, capped at 30), yard line (10-yard bins), and half time remaining (5-minute bins) identify a state. Each training state mean shrinks toward the historical overall mean with 50 pseudo-observations. Unseen states use the historical mean. First requested season has no prior model and therefore missing EPA.

For a non-scoring play, EPA is the next state's EP, with possession sign applied, minus the current EP. A scoring play terminates the next-score sequence and uses signed score value minus EP. Administrative rows carry forward the next genuine state within the half. Historical next-score labels use later plays **within already completed training games**; they cannot change the fitted EP model for an earlier season.

This is a transparent, approximate next-score EP estimator, **not numerically equivalent to nflfastR EPA**. Sparse state coverage, fixed TD value and simplified overtime affect precision. Its usefulness is an empirical question. It is not presented as a state-of-the-art EP model.

## Football measurements

Scrimmage denominators include run/pass plays on downs 1–4. No-play rows, kneels, spikes and conversion attempts without a numbered down are excluded. Metrics are calculated independently for offense and defense (defensive rates describe what opponents achieved).

| Measurement | Definition and interpretation |
| --- | --- |
| EPA/play | Mean of the frozen prior-season next-score EPA described above. Defensive EPA is allowed EPA; lower is better. |
| Success | Fraction of measured plays with EPA > 0. Missing EPA produces missing success, not failure. |
| Yards/play | Scrimmage yards gained per eligible play. |
| Explosive rate | Pass gain ≥20 yards or run gain ≥10 yards. Scrambles follow the provider's play type for this definition. |
| Turnover rate | Interception or lost fumble on an eligible play; capped at one turnover per play. |
| Early-down pass rate | Dropbacks / eligible first- and second-down plays, including sacks and scrambles marked as dropbacks. |
| Third-down efficiency | Provider third-down-converted flag / eligible third-down scrimmage plays. Does not count penalty-only conversions. |
| Sack and QB-hit rates | Provider sack / QB-hit indicators per dropback. QB hits are a contact metric, **not a complete pressure rate**. Missing charting is not filled with zeros. |
| Passing/rushing efficiency | EPA per dropback; EPA per run that is not a dropback. Scrambles are in the dropback group. |
| Point differential | Team final points minus opponent final points, available only as prior-game history. |
| Opponent adjustment | Offensive EPA minus the opponent's pregame season defensive EPA allowed; defensive EPA minus the opponent's pregame offensive EPA. Requires at least three eligible earlier opponent games. This is a first-order schedule-strength residual, not an iterative ranking. |
| Home/away, neutral, rest | Ordered home/away matchup, actual neutral-site indicator, elapsed time since last eligible game. |

Each football rate has trailing 3-game, 5-game, and season-to-date **equal-game-weighted** means. This treats recent games as state observations rather than letting one overtime game dominate a window. Missing observations are omitted from each mean and overall missingness is reported. Post-game play counts remain available for auditing denominators.

## Structural state

The covariance core uses offensive/defensive EPA, offensive/defensive success, offensive/defensive explosive rate, offensive turnover rate, defensive sack rate, early-down offensive pass rate, and point differential. Rolling duplicates are excluded from this covariance vector.

The first six eligible games define the team's seasonal baseline. Baseline-only median imputation and scaling precede Ledoit–Wolf covariance shrinkage. A dimension needs four observed baseline values; at least four dimensions and sufficient recent coverage are required. Three additional eligible games are needed before scoring: the first structural state occurs with at least nine available games.

The shift is the Mahalanobis distance between the trailing three-game mean and baseline location, divided by the square root of dimension count. The descriptive states are:

- `BASELINE`: standardized RMS shift < 1.
- `ELEVATED`: shift ≥ 1 and < 2.
- `HIGH_SHIFT`: shift ≥ 2.
- `INSUFFICIENT_HISTORY`: baseline, recent data or dimensional coverage unavailable.

These thresholds describe geometry; they are neither significance levels nor bet grades. Velocity is the change between consecutive computable shifts. Persistence is the fraction of the last up to three computable shifts ≥1. Relational change is the RMS difference between off-diagonal baseline correlations and the latest up to five post-baseline games. Stability is `1 - relational_change/2`. Constant columns have zero normalized correlation. Transitions retain the prior/current state pair. Small-window correlations are noisy and must earn their usefulness through validation.

## Matchups and models

Every matchup has both teams' complete available snapshots, home-minus-away football contrasts, rest difference, neutral flag, minimum history count, offensive EPA versus opponent defensive EPA interactions, combined attack EPA, both structural shifts/velocities/persistence/relationship changes, shift asymmetry, relationship asymmetry and regime difference. An attack interaction averages offensive EPA and opponent EPA allowed; positive defensive EPA signifies a more permissive defense.

For each market, a simultaneous two-sided quote produces a proportional no-vig probability from inverse decimal prices. Three probability forecasts are compared:

1. The quote's no-vig primary-side probability, with no fitted parameters.
2. Regularized logistic regression on that market logit, line and ordinary football matchup features.
3. The same regression with Neraium structural/relational features added.

Home is the primary side for spreads/moneylines; over for totals. Football/full regressions use fixed `C=0.1`, training-only median imputation with missing indicators, training-only standard scaling, and a deterministic solver. At least 300 earlier non-push observations and both outcome classes are required **per market**. Models refit once per season/week, with a cutoff at the earliest decision in that slate; every training result must already be available. No later game from the same slate can train that week's model. No random splitting, hyperparameter tuning, retrospective calibration fit or profit optimization occurs.

Predicted win probability is conditional on no push. A Jeffreys-smoothed historical push frequency is fitted on eligible training outcomes. It is a simple market-wide approximation, not a line-specific push model. Both sides' experimental expected net return is `(1 - p_push) * (p_conditional_win * decimal_odds - 1)`. Choose the larger return, with primary-side tie-break; one selection per game/market. This is an experimental estimate until the gates below pass.

## Evidence and A/B/C/PASS

Evidence consists of earlier **out-of-sample forecasts**, never fitted training predictions. Grade evidence uses only completed **earlier seasons**, making the decision criterion independent of in-season outcome checking. Models still refit weekly. New source/code/configuration choices require a new frozen experiment rather than repeatedly searching the same evidence.

Required for any non-PASS grade:

1. At least 500 eligible prior OOS game/market observations from at least two seasons.
2. Positive conservative lower confidence bounds on paired log-loss improvement of the full model over **both** the ordinary-football model and the market probability.
3. At least 150 OOS candidates in the candidate's fixed edge bucket, at least two seasons, and at least 20 season/week clusters. Positive expected-return buckets are `[2%,5%)`, `[5%,10%)`, `[10%,∞)`; smaller estimates are diagnostic only.
4. A positive conservative lower bound on flat-unit ROI in that bucket, and absolute mean forecast/observed win-rate discrepancy ≤5 percentage points on non-push outcomes.
5. Current experimental edge between 2% and 20%, sufficient structural history for both teams, and an eligible current quote.

Bounds use a cluster-robust mean standard error with season/week as cluster and Student-t critical values. Three markets × three positive buckets share a nominal one-sided 1% family error budget. Annual checks further allocate `alpha = (0.01/9)/(k*(k+1))`, with `k = max(1, season-1999)`; the annual allocations sum to at most the original budget. These asymptotic bounds are conservative research gates, not a guarantee: cross-week dependence, small clusters, bucket selection, data revisions and model misspecification still matter. Within-sample threshold changes invalidate the protocol.

Once **all** gates pass, grades describe evidence strength:

| Grade | Prior edge-bucket evidence |
| --- | --- |
| A | ≥1,000 observations and ROI lower bound ≥2%. |
| B | ≥500 observations and ROI lower bound ≥1%. |
| C | All common gates pass, including a positive ROI lower bound. |
| PASS | Any gate fails; validated edge is null and the reason is retained. |

Minimum sample counts and calibration tolerances are conservative design constraints declared in advance, not empirically optimized winning thresholds. The grades depend on measured OOS evidence; there is no hand-weighted form score or arbitrary mapping from drift magnitude to A/B/C.

## Returns, calibration and CLV

One unit is risked, not one unit targeted to win. A winning -110 selection returns `100/110` net units; +150 returns 1.5; a loss is -1 and a push is 0. ROI divides net units by all settled risked units, including pushes. Hit rate excludes pushes. Two-way moneyline ties push; cancellations void. No Kelly staking, parlay returns, promotional odds, assumed fills at unavailable lines or best-book hindsight selection.

Probability comparisons report Brier score and log loss on the same primary-side non-push samples. Calibration bins use the selected side's conditional win probability. Reports separately identify all research candidates and the grade-gated strategy. Market, season, structural bucket, edge bucket and grade breakdowns are descriptive; they are not invitations to select profitable subgroups after seeing returns.

CLV uses a certified later pre-kickoff close at the same book: selected spread handicap minus closing handicap; closing total minus bet total for overs and the reverse for unders. Moneyline CLV is closing raw implied probability minus bet raw implied probability. Positive means a favorable move. Points CLV does not account for changes in juice; moneyline CLV is not de-vigged and is labeled separately. Missing closes stay null. CLV is supporting evidence, not a replacement for predictive validation.

## Operational limits and next evidence

The source build and offline pipeline are usable without a paid odds account. An executable historical return study requires real timestamped historical odds; the repository supplies no such archive or credentials. Collect and retain contemporaneous live quotes, raw football snapshots, recommendations, and settlements to establish a prospective record. Track market availability and missingness as well as performance. No claim of positive or negative structural edge follows from a run with no eligible odds.

The current models omit injury/news feeds, lineup changes and weather forecasts because reliable pre-decision histories are not supplied. The EP estimator, six-game baseline, small correlation windows, offseason reset and conservative thresholds may have little power. Sparse positive-edge buckets may never meet grade requirements. Those outcomes are valid research results and are preferable to manufacturing confidence.
