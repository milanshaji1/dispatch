# Dispatch: a daily brief on Australia's electricity market, checked against its own data

[![Daily brief](https://github.com/milanshaji1/dispatch/actions/workflows/daily.yml/badge.svg)](https://github.com/milanshaji1/dispatch/actions/workflows/daily.yml)
[![Tests](https://github.com/milanshaji1/dispatch/actions/workflows/tests.yml/badge.svg)](https://github.com/milanshaji1/dispatch/actions/workflows/tests.yml)

Every day, Dispatch pulls 5-minute price and demand data for Australia's
National Electricity Market (NEM), forecasts which regions risk a price spike
that day, and has an LLM write a market brief. **The brief is published only if
every figure in it can be reproduced by re-running a query against the source
data.**

[Read the latest brief](reports/briefs/latest.md) · [All briefs](reports/briefs)

> The median NEM spot price is about $76/MWh, but it can hit the market cap within
> minutes: Tasmania reached $23,200 on 13 July 2026. Retailers, large energy
> users and battery operators pay analysts to watch for this and write morning
> briefs.

## How it works

```
AEMO price + demand (5-min) ──┐
Open-Meteo temperatures ──────┴─► Parquet + DuckDB (1.3M rows)
                                    │
                                    ├─► Spike-risk model (LightGBM), retrained daily
                                    │     forecast logged before the day, scored after it
                                    │
                                    └─► LLM analyst (Claude with SQL tools)
                                          │  writes every figure as {{value|SQL}}
                                          ▼
                                        GATE re-runs every query
                                          ├─ pass ─► brief, plus the queries behind it
                                          └─ fail ─► two repairs, then a data-only edition
```

GitHub Actions runs the whole chain once a day and commits the result.

## The gate

The model never writes a bare number. It writes
`{{58.06|SELECT round(avg(rrp), 2) FROM prices WHERE ...}}`, and a draft is
blocked if:

- a query reads no data, or doesn't return the claimed value at the precision it
  was written
- a figure has no query behind it
- a weekday doesn't match its date
- a section is missing, or the text was cut off

Problems go back to the model twice. If a draft still fails, or the API is down,
a data-only edition built from fixed queries goes out instead and the run is
marked as failed so I hear about it. The model's SQL runs on a read-only
connection with file and network access switched off.

The gate can't tell whether a query asks the *right* question. That is why each
brief's queries are saved beside it, in `reports/evidence/`.

## Results

### Spike model

Both tests replay the current model over days it had not seen. Recall is the
share of real spike days caught when alerting on 1 region-day in 5.

| | Dispatch | Climatology | 7-day persistence |
|---|---|---|---|
| **Backtest**, 1 Feb to 3 Jul 2026 (59 spike days) | | | |
| PR-AUC | **0.364** | 0.174 | 0.189 |
| Recall | **69.5%** | 58.4% | 55.7% |
| Brier score (lower is better) | **0.061** | 0.107 | 0.072 |
| **Forward test**, 4 Jul to 24 Dec 2026, refit daily (105 spike days) | | | |
| PR-AUC | **0.336** | 0.130 | 0.231 |
| Recall | **48.6%** | 31.4% | 45.6% |
| Brier score (lower is better) | **0.098** | 0.121 | 0.105 |

The model ranks risky days better than both baselines in both periods: the 95%
intervals on its PR-AUC gain exclude zero. On recall, its lead over persistence
in the forward test is within noise.

Recall fell as the spikes moved. South Australia had 38 of the 59 spike days
before launch. Since then, Tasmania and Victoria have gone from 9 to 51, and the
model had seen few examples there. `make backtest` and `make forward` reproduce
both tests, intervals included.

**What was actually issued.** The first version's live forecasts carried a bug
(below) and understated the risk: from 26 September, the oldest still in the
workflow logs, they averaged 6% while 17% of region-days spiked. They ranked days
better than persistence (PR-AUC 0.37 against 0.28), though over 83 days that gap
is within noise. They are kept in
[`forecasts_first_version.csv`](reports/forecasts_first_version.csv). Every
forecast is now committed on the morning it covers and scored once the day is over.

### LLM analyst

From `reports/run_log.jsonl`, over the 159 briefs published from 3 July to
24 December 2026 with Claude Sonnet 5:

| | |
|---|---|
| Figures checked against the database | 3,753 (median 24 per brief) |
| Cost per brief | $0.077 median ($0.036 to $0.167) |
| Time per brief | 49 seconds median |
| Golden set of 30 questions with SQL-computed answers | 30/30, at $0.005 a question |

## What six months of running it taught me

**"Yesterday" was five minutes long.** AEMO stamps each interval with its *end*,
so 00:00 belongs to the day before. Grouping by the raw timestamp left a
one-reading "today" at the end of the table, and the live model took it for
yesterday. One morning it was told South Australia's previous peak was $33 when
it was $129. The backtest looked fine, because it only scored whole days.
Training and serving now share one loader, and a test holds every day to its 288
intervals.

**A gate only checks what it looks at.** The first version checked cited figures
and nothing else. Uncited numbers got through, 52 of the 59 weekday names up to
25 December were wrong, and one brief was cut off mid-sentence. Each of those is
now a check with a test.

**Schedules slip.** Runs set for 7am started up to a day late, and 64 of the first
158 briefs had no forecast for their own day. Dates now follow market time instead
of the server's clock, and three off-peak slots stop once the day's brief is out.

**Plan for the services being down.** Ten days in November have no brief. On nine
of them the model could not be called, and on the tenth a weather request timed
out. The data still goes out now, and losing one weather source no longer stops
the run.

## Quick start

```bash
make setup        # virtualenv with pinned versions
make test lint    # no data or API key needed
make ingest       # 5-minute prices since July 2024, plus weather
make backtest     # reproduces the first table (a few minutes)
make forward      # reproduces the second
make train        # retrain and log today's forecast
make dashboard    # Streamlit: runs from reports/, no ingest needed
ANTHROPIC_API_KEY=... make brief   # write and check today's brief
ANTHROPIC_API_KEY=... make evals   # run the 30-question golden set
```

157 tests: 146 run on every push against a small synthetic warehouse, and 11 check
the live data each day before anything downstream uses it.

## Data sources

| Source | What | Access |
|---|---|---|
| [AEMO price and demand](https://aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data) | 5-minute spot price and demand per region | Public CSVs, no key |
| [Open-Meteo](https://open-meteo.com/) | Daily temperatures for each capital city | Free API, no key |

Closed months are cached once they hold their final interval, so a normal day
downloads 5 files. If one weather source is down, the run carries on with the
other, since LightGBM handles missing temperatures.

## Design decisions and limits

- **Which days, not which minutes.** The model predicts which days carry spike
  risk, because that is the decision an analyst supports: hedge or alert today,
  or not.
- **Temperatures flatter the tests a little.** Training and testing use the
  day's observed temperature, while the live system only has a forecast. Each
  forecast temperature is now logged, so the gap can be measured.
- **The gate checks facts, not reasoning.** A brief can cite correct prices and
  still blame the wrong cause for them.
- **Some odd data is real.** The quality gates flagged *negative* demand in South
  Australia (-311 MW). It was rooftop solar pushing grid demand below zero, so
  the gate now allows for it.
- **The pattern travels.** [gesture-canvas](https://github.com/milanshaji1/gesture-canvas)
  uses the same idea on live graphics: an LLM proposes a scene, and a schema
  check decides whether it reaches the render.
- **Next:** wind and generator-outage data as features, since the new spikes are
  outside South Australia, and separate calibration per region.

## Repo map

```
src/dispatch/ingest/    AEMO and weather downloads
src/dispatch/models/    features, backtest, training, live scorecard
src/dispatch/analyst/   LLM agent, SQL tools, the gate, golden-set evals
tests/                  gate, serving, leakage, ingest and data-quality tests
dashboard/              Streamlit app
reports/                briefs, evidence, forecast logs, run log, test results
.github/workflows/      daily run, and tests on every push
```

---
*Built by [Milan Shaji](https://milanshaji.com) · [LinkedIn](https://linkedin.com/in/milan-shaji)*
