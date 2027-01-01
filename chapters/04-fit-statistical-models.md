---
chapter_id: fit-statistical-models-per-client
---

# Fit a statistical model for each client

Each of the supplier's clients needs its own day-ahead forecast, and [Chapter 2](#beat-the-naive-baselines)'s seasonal naive gives every one of them the same answer: the same hour yesterday. That rule keeps no estimate of a client's level or its trend, and the clients differ in both. The supplier buys for each client, so each forecast has to be right on its own.

The chapter rests on the two before it: [Chapter 2](#beat-the-naive-baselines) sets seasonal naive as the bar, and [Chapter 3](#backtest-without-looking-ahead) tests it over many cutoffs. Take the lead client, `MT_014`. Its forecast for tomorrow has to follow its evening peak and its level, and seasonal naive follows them only a day late, by copying yesterday.

The state comes first, since a model needs something to estimate. Exponential smoothing adds a level, whose flat forecast shows its limit. ETS then adds a season, and a seasonal ARIMA compares each hour with the same hour yesterday. Here you fit AutoETS and a fixed seasonal ARIMA for each client over the same backtest, score both against seasonal naive, and learn to start a late-starting client at its first reading.

## Why a statistical model comes next {#why-a-statistical-model-comes-next}

[Chapter 2](#beat-the-naive-baselines) set the bar. [Seasonal naive](#forecast-with-seasonal-naive) forecasts each hour as the same hour yesterday, and the scaled error, MASE, compares clients with different loads on one scale. [Chapter 3](#backtest-without-looking-ahead) backtested that forecast over many cutoffs. A [cutoff](#the-case-and-its-data) is the time a forecast is made, and its history ends there. A [window](#the-case-and-its-data) is one cutoff and the 24 hours after it, which is the horizon. Each window's history ends at its cutoff, so no hour is forecast with data from its own day.

{{fig:lead-client-fortnight}} draws the lead client's last two weeks before the first standard cutoff, each hour thin and the 24-hour mean heavy. Within each day the load rises and falls, a similar shape each day. Across the fortnight the 24-hour mean moves more slowly, and it is the line to follow for the level. These two movements are what the loop of Chapter 3 forecasts at every cutoff.

![The load repeats a daily rise and fall, and its 24-hour mean moves more slowly, lowest after Christmas](../examples/figures/lead-client-fortnight.svg "The lead client's load and its 24-hour mean")

[Example: figure-lead-client-fortnight](../examples/figure-lead-client-fortnight.py)

This chapter puts a model into that loop. A statistical model, in forecasting, describes in equations how each value in a series comes from what went before it, with random error added. The numbers in the equations are estimated from past data, and the model then carries the pattern forward as its forecast. Here the past data is the history before a cutoff, and the forecast covers the horizon. Some models read what went before from earlier readings directly. Others sum it up in a state, and what the state doesn't explain is error. Seasonal naive has no such state. It copies yesterday, so it gets a client's level only as well as yesterday did.

The state has three parts. The level of a time series is the value it sits around at a given time, underneath its seasonal swings and random noise. Forecasting methods such as [exponential smoothing](#fit-exponential-smoothing) update it as new readings arrive. It sets the forecast's height, and the trend tilts it. The trend is the long-run direction of a time series, such as sales rising year after year, once seasonal swings and random noise are set aside. In a model it is the slow drift of the level.

The third part shapes the forecast within the day. In a time series, the season is the pattern that repeats at a fixed interval, such as every day, week or year, and also one full cycle of it. Many forecasting methods model it separately from the trend, the slow rise or fall. Here it is the daily shape of the load, and {{fig:lead-client-fortnight}} shows it most plainly: the average day peaks at {{out:figure-lead-client-fortnight:highest hour of the average day}} and bottoms out at {{out:figure-lead-client-fortnight:lowest hour of the average day}}, so a level alone would miss the evening rise and the night low.

The 24-hour mean falls from {{out:figure-lead-client-fortnight:24-hour mean on the first full day, kWh}} kWh on the first full day to its lowest, {{out:figure-lead-client-fortnight:lowest 24-hour mean, kWh}} kWh, on {{out:figure-lead-client-fortnight:day of the lowest 24-hour mean}}, the Christmas dip, with rises in between. A level that updates follows that fall, so this is the boundary of the trend: a holiday dip is not a slow drift, and a model that took it for one would carry it forward. No part of the state names a holiday, so [Chapter 5](#add-calendar-and-holidays) adds one as a feature. From here on, the state of a series means its level, its trend and its season, the parts a model such as [exponential smoothing](#fit-exponential-smoothing) estimates.

In this book, a per-client model is a forecasting model fitted to one client's readings alone, so that each client has its own. It learns nothing from the other clients, and the number of fits grows with the number of clients. The cost is one fit per client per window. The subset this chapter uses, [`SUBSET8`](#the-case-and-its-data), has eight clients. Over the book's three standard cutoffs, Dec 29 to Dec 31, 2014, the last three days of the held-out week and the windows every later chapter reports, that is 24 fits for each model. The code runs the fits in one worker (`n_jobs=1`), which keeps the output identical from run to run. Every model in this chapter gets the same three cutoffs and the same 1,344 hours of history before each one. The cutoffs fall in the held-out week, and the subset holds the one late starter a later section needs.

**Working rule:** Fit one model per client only after a baseline and a backtest are in place. Count the fits before you choose the number of windows: clients, times windows, times refits if you run the model every day. Use the same cutoffs and history for every model in a comparison. Otherwise the comparison measures the windows, not the models.

## Fit exponential smoothing {#fit-exponential-smoothing}

Seasonal naive keeps only yesterday, so the first candidate keeps a level instead. Exponential smoothing is a family of forecasting methods that average past values with weights that shrink the older a value is. Each new reading moves the estimate part of the way toward it, and extended versions also track trend and season. The simplest form tracks the level alone, and updates it as `level_t = alpha * y_t + (1 - alpha) * level_(t-1)`. The forecast for every hour of the horizon is the last level.

Alpha is the smoothing constant in exponential smoothing, a forecasting method built on a running average. It lies between 0 and 1: near 1, the average follows the newest readings closely; near 0, it changes slowly. In the formula, that running average is the level. Unrolled all the way back, the newest reading has weight alpha and each older one the weight before it times `1 - alpha`, so the weights decrease exponentially, as [*Forecasting: Principles and Practice*, section 8.1](https://otexts.com/fpp3/ses.html) puts it. {{fig:smoothing-weights}} draws the weights for two values of alpha, 0.2 and 0.5.

![The newest reading weighs most, and a smaller alpha spreads weight back](../examples/figures/smoothing-weights.svg "The weight each of the last 24 readings carries")

[Example: figure-smoothing-weights](../examples/figure-smoothing-weights.py)

At alpha 0.5 the newest reading carries {{out:figure-smoothing-weights:weight on the newest reading, alpha 0.5}}, and {{out:figure-smoothing-weights:readings that carry half the weight, alpha 0.5}} reading holds half. At alpha 0.2 it carries {{out:figure-smoothing-weights:weight on the newest reading, alpha 0.2}}, and {{out:figure-smoothing-weights:readings that carry half the weight, alpha 0.2}} readings hold at least half.

The weight past a day is {{out:figure-smoothing-weights:weight left on readings older than a day, alpha 0.2}} at alpha 0.2 and {{out:figure-smoothing-weights:weight left on readings older than a day, alpha 0.5}} at alpha 0.5. At alpha 1 the level is the last reading, so the forecast is the [naive](#three-baselines-to-beat) one. Near alpha 0 the level barely moves. At any alpha the forecast is flat and cannot follow {{fig:lead-client-fortnight}}'s daily rise and fall, so ETS adds a season.

ETS (error, trend, seasonality) is a family of forecasting models that update a level, and where needed a trend and a seasonal pattern, with each new reading, giving recent readings more weight. It extends simple exponential smoothing, which tracks the level alone. Each part is chosen from a short list. The trend can be none, additive or damped. The error can be additive or multiplicative, and the season can be none, additive or multiplicative. A name such as ETS(A,N,A) reads in that order: additive error, no trend, additive season. ETS(M,Ad,M) has a multiplicative error, a damped trend and a multiplicative season.

[AutoETS](#forecast-with-a-statistical-model) chooses the ETS form for you. Its default criterion is [AICc](#forecast-with-a-statistical-model), the corrected Akaike information criterion, which charges a model for each parameter and corrects for small samples, as the `AutoETS` docstring in statsforecast {{version:statsforecast}} (`statsforecast/models.py`) says. Two of its defaults matter for hourly demand. The season length defaults to 1, which means no season at all, and the model gives no warning when you leave it that way. The `model` argument defaults to `"ZZZ"`, which lets the model choose all three parts. For hourly demand with a daily pattern, the call sets `season_length=24`.

Which form does AutoETS pick for each client, and do its forecasts beat seasonal naive? The lines it prints answer both.

[Example: autoets-subset-backtest](../examples/autoets-subset-backtest.py)

The chosen form changes from client to client, and for some clients from one cutoff to the next. Across the 24 fits, AutoETS chose ETS(A,N,N), with no season, for {{out:autoets-subset-backtest:fits that chose ETS(A,N,N)}} of them, and ETS(A,N,A), with an additive season, for {{out:autoets-subset-backtest:fits that chose ETS(A,N,A)}}. ETS(A,Ad,A), a damped trend with an additive season, came up in {{out:autoets-subset-backtest:fits that chose ETS(A,Ad,A)}} of the fits. The other fits used a multiplicative part, in the error, the season or both. The lines under the totals give each client's three forms. Three clients, `MT_014`, `MT_064` and `MT_370`, take the flat form at all three cutoffs. `MT_014` is the lead client, the one [Chapter 1](#forecast-tomorrows-demand) met.

A flat form winning looks odd when the seasonal form contains it. ETS(A,N,N) is ETS(A,N,A) with the seasonal part switched off, so the best seasonal fit cannot have a lower likelihood than the flat fit on the same history. Fitting both forms on each of the 24 windows shows whether that happens.

[Example: flat-form-check](../examples/flat-form-check.py)

The seasonal fit loses on likelihood, not only on AICc. Its log-likelihood is lower in {{out:flat-form-check:seasonal fit has the lower log-likelihood}} of the {{out:flat-form-check:windows}} windows, and its AICc is higher in {{out:flat-form-check:seasonal fit has the higher AICc}}. Those are the same nine windows in which the default run chose the flat form. AICc charges a model for each parameter, and the seasonal form has 24 more. That charge adds to the gap; it does not cause it, because the seasonal fit's likelihood is already lower before any charge. The seasonal fit most likely stopped short of its best value, and the flat form won by default. The book does not chase the optimiser; it tests the choice with a forced season.

[Chapter 1](#forecast-with-a-statistical-model) forced an additive season on the lead client, with `model="ZZA"`, and seasonal naive still had the lower error there. Does that hold across all eight? The forced run covers the same eight clients, beside the default.

[Example: autoets-forced-season-backtest](../examples/autoets-forced-season-backtest.py)

On mean MASE, forcing the season brings AutoETS within a hair of seasonal naive, though not below it: {{out:autoets-forced-season-backtest:MASE ZZA}} against {{out:autoets-subset-backtest:MASE AutoETS}} for the default and {{out:autoets-subset-backtest:MASE SeasonalNaive}} for seasonal naive.

The forced season helps some clients and hurts others. It lowers the lead client's MASE, from {{out:autoets-subset-backtest:MASE MT_014 AutoETS}} to {{out:autoets-forced-season-backtest:MASE MT_014 ZZA}}, and `MT_064`'s too, but it raises `MT_370`'s, from {{out:autoets-subset-backtest:MASE MT_370 AutoETS}} to {{out:autoets-forced-season-backtest:MASE MT_370 ZZA}}. So forcing the season is a change to test on each client, not a fix to apply to all of them.

**Working rule:** Start with AutoETS for hourly demand with `season_length=24`, and print the chosen forms in every backtest. When a client takes a flat form, check that its seasonal form is not failing. If the seasonal fit has the lower likelihood, force the season with `model="ZZA"`, and score both forms on earlier windows before you keep either: cutoffs before the held-out week that the report does not score, such as the four ordinary days in late November and early December 2014, which [Chapter 5](#choose-on-decision-windows) sets aside for choices. The standard cutoffs show the comparison here, but they do not decide it. When a forecast gets worse, look first for a form that changed between cutoffs.

## Fit a fixed seasonal ARIMA {#fit-a-fixed-seasonal-arima}

The second candidate models what seasonal naive leaves behind. The backtests of Chapter 3 are the test for what it adds. ARIMA, short for autoregressive integrated moving average, is a family of forecasting models that predict a series' next value as a weighted sum of its past values and past errors. If needed, the model works on the changes between values instead of the values themselves.

Taking those changes has a name of its own. Differencing, in time series, replaces each value with its change from an earlier one: the value one step before, which takes out a trend, or the one a season earlier, such as the same hour yesterday, which takes out a repeating pattern. What's left is steadier, and easier for a model to fit.

The model is written ARIMA(p,d,q)(P,D,Q)[m]. The non-seasonal part has p autoregressive terms, d differences and q moving-average terms. The seasonal part has the same three, at lags that are multiples of the season length m.

ARIMA's d counts the ordinary difference, each reading minus the one immediately before it, which [*Forecasting: Principles and Practice*, section 9.1](https://otexts.com/fpp3/stationarity.html) calls differencing. D counts the seasonal difference, each reading minus the reading one season earlier.

The book's model is ARIMA(1,0,0)(1,1,0)[24]. It has one autoregressive term, no ordinary difference, no moving-average term, one seasonal difference at lag 24, and one seasonal autoregressive term at lag 24.

Writing the model out takes one more symbol. The step back operator, usually called the backshift or lag operator and written B, replaces a value in a time series with the one before it: applied to today's value, it gives yesterday's. It is used to write forecasting models compactly. So B y_t is y_(t-1), and B^24 y_t is the reading 24 hours earlier. The model is then:

`(1 - phi1 B)(1 - Phi1 B^24)(1 - B^24) y_t = e_t`

The term `(1 - B^24)` replaces each reading with its change from the same hour yesterday. The lag of 24 is the point of the model for hourly demand. Each hour is compared with the same hour yesterday, which is the comparison seasonal naive makes, and the autoregressive terms then model what that comparison leaves behind. The seasonal difference removes the level, so the model has no mean term. statsforecast's `ARIMA` leaves the mean off for differenced series by default (`statsforecast/models.py`, the `ARIMA` docstring).

{{fig:seasonal-difference}} shows the load above its change from the same hour yesterday, over the same fortnight as {{fig:lead-client-fortnight}}, and in the bottom panel the change swings around zero.

![The load rises and falls within each day, and its change swings around zero](../examples/figures/seasonal-difference.svg "The load and its change from the same hour yesterday")

[Example: figure-seasonal-difference](../examples/figure-seasonal-difference.py)

Over the eight weeks the model reads, the figure drawing only the last two, the change averages {{out:figure-seasonal-difference:mean change from the same hour yesterday, kWh}} kWh, against {{out:figure-seasonal-difference:mean load, kWh}} kWh for the load, so the difference removes the level, and by its formula it also removes whatever repeats exactly from one day to the next. The spread falls from {{out:figure-seasonal-difference:spread of the load (standard deviation), kWh}} kWh for the load to {{out:figure-seasonal-difference:spread of the change (standard deviation), kWh}} kWh for the change, so the difference removes only part of it.

What remains is what the two autoregressive terms model: over those eight weeks, the change still moves with the hour before it, at a correlation of {{out:figure-seasonal-difference:correlation of the change with the hour before}}, and little with the same hour yesterday, at {{out:figure-seasonal-difference:correlation of the change with the same hour yesterday}}. That is what this client's history shows, not proof that the order is right.

We fix the order rather than search for it, and [the section on automatic search](#why-the-book-avoids-autoarima) explains why. Before the order goes into a backtest, fit it once with statsmodels {{version:statsmodels}} on the lead client's history before the first standard cutoff, and print the names of the fitted parameters. That shows whether the model has the terms you wrote down.

[Example: arima-summary-look](../examples/arima-summary-look.py)

The list has three names: `ar.L1`, `ar.S.L24` and `sigma2`. The first is the autoregressive term, which says how much an hour's change from the same hour yesterday carries into the next hour. The second is the seasonal term at lag 24, which says how much a day's change at an hour carries into the same hour the next day. The third is the variance of the error. The list has no intercept. statsmodels adds one to a seasonal ARIMA only when `trend` is set, so the list would show none whether or not the series is differenced, and the seasonally differenced model needs none in any case. A full statsmodels summary also gives each value. This book does not quote them. The values change with the window and the library version, so a reader needs what each term means more than its number.

The fixed model is then one more candidate in the backtest, beside AutoETS and seasonal naive. Its scores come in the [comparison section](#compare-models-on-the-same-cutoffs) below.

**Working rule:** When a search is too slow to run at every cutoff, fix the order and write it in the call. Print the summary once, and check that the terms it lists are the ones you meant. Refit the fixed order at every cutoff, as you would refit any model. The order stays fixed. The coefficients do not.

## Compare models on the same cutoffs {#compare-models-on-the-same-cutoffs}

Four forecasts now cover the same 24 hours at the same three cutoffs, from the same eight weeks of history, for the same eight clients: seasonal naive, AutoETS, AutoETS with the season forced, and ARIMA. Each backtest is a separate script, so each finishes well inside the 45 seconds the book allows an example on two CPUs.

One score is still missing: the fixed ARIMA's, on the same windows and measures.

[Example: arima-subset-backtest](../examples/arima-subset-backtest.py)

MAE is in kilowatt hours, and [RMSE](#score-on-a-held-out-week), the root mean squared error, punishes large misses more. Both are computed for each client over its 72 scored hours, then averaged over the eight clients, so each client counts once. [MASE](#scale-errors-with-mase) divides each client's MAE by the MAE that seasonal naive makes in its own history, over every reading before Dec 29, 2014, from each client's first reading and with the clock-change hours left out, then averages over clients. A MASE of 1 means the model is as accurate as seasonal naive was on its own past. The [coverage](#why-one-number-is-not-enough) of AutoETS is the share of scored hours that fall inside its 95% [prediction interval](#why-one-number-is-not-enough), the range the model gives for each hour.

| Model | MAE (kWh) | RMSE (kWh) | MASE | Clients beating seasonal naive on MASE |
| --- | --- | --- | --- | --- |
| SeasonalNaive | {{out:autoets-subset-backtest:MAE SeasonalNaive}} | {{out:autoets-subset-backtest:RMSE SeasonalNaive}} | {{out:autoets-subset-backtest:MASE SeasonalNaive}} | not applicable |
| AutoETS | {{out:autoets-subset-backtest:MAE AutoETS}} | {{out:autoets-subset-backtest:RMSE AutoETS}} | {{out:autoets-subset-backtest:MASE AutoETS}} | {{out:autoets-subset-backtest:clients where AutoETS has lower MASE}} |
| AutoETS, season forced (ZZA) | {{out:autoets-forced-season-backtest:MAE ZZA}} | {{out:autoets-forced-season-backtest:RMSE ZZA}} | {{out:autoets-forced-season-backtest:MASE ZZA}} | {{out:autoets-forced-season-backtest:clients where ZZA has lower MASE}} |
| ARIMA | {{out:arima-subset-backtest:MAE ARIMA}} | {{out:arima-subset-backtest:RMSE ARIMA}} | {{out:arima-subset-backtest:MASE ARIMA}} | {{out:arima-subset-backtest:clients where ARIMA has lower MASE}} |

Read the last column as a count out of the eight clients, not as a score. The AutoETS intervals cover {{out:autoets-subset-backtest:coverage 95 AutoETS}} of the scored hours, and the forced-season intervals cover {{out:autoets-forced-season-backtest:coverage 95 ZZA}}. The nominal share is 0.95, so the intervals are a little narrow on this sample. Coverage checks the intervals, not the point forecast. An interval that covers too little is too narrow, and a planner who buys to it will be short more often than its label says. Chapter 8 returns to intervals and shows how to calibrate them on earlier windows.

The two measures disagree about AutoETS. Its mean MAE is the lowest of the four rows, and its mean MASE is the highest. MAE in kilowatt hours gives more weight to the clients with large loads, because their errors are large. MASE scales each client's error by that client's own history, so every client counts about the same. The per-client lines in the AutoETS run show where the MASE comes from. `MT_064` has a MASE of {{out:autoets-subset-backtest:MASE MT_064 AutoETS}}, against {{out:autoets-subset-backtest:MASE MT_064 SeasonalNaive}} for seasonal naive, and it is one of the flat-form clients. `MT_217` has {{out:autoets-subset-backtest:MASE MT_217 AutoETS}}, against {{out:autoets-subset-backtest:MASE MT_217 SeasonalNaive}}, and its form changes from one cutoff to the next. The ranking depends on the measure, so the choice of measure is part of the decision.

Three windows are a small sample, as [Chapter 3](#why-one-test-week-misleads) explains. AutoETS beats seasonal naive on {{out:autoets-subset-backtest:clients where AutoETS has lower MASE}} of the eight clients, and ARIMA on {{out:arima-subset-backtest:clients where ARIMA has lower MASE}}. ARIMA is better than seasonal naive on both measures, and on MASE by {{out:arima-subset-backtest:MASE gap, SeasonalNaive minus ARIMA}}. Three windows can't settle a gap that small.

**Working rule:** Score every candidate on the same cutoffs, with the same history and the same scale, and report MAE and MASE side by side. When the two disagree, say which one the decision needs. We recommend more windows before choosing between two models that differ by less than about a tenth of MASE. That threshold is a judgement from this sample, not a measurement.

## Meet the late starters {#meet-the-late-starters}

One client in the subset starts late. In this book, a late starter is a client whose first meter reading comes after the dataset begins. The hours before it are recorded as zeros, which a model would take for real demand of zero. `MT_115`'s first non-zero reading is at 00:00 on Jan 14, 2014, and the data flags the zeros before it `before_first_reading`. They are not low use. When that first reading falls inside the history its model reads, the model learns a level the client does not have. The fix is the start rule: a series begins at its first reading. This matters for the supplier's decision. A level pulled low means buying too little for that client, the costlier of the supplier's two errors.

At the December cutoffs the eight weeks before each one are all readings, so this section uses February cutoffs: Feb 1, 2014, Feb 15, 2014 and Feb 28, 2014. Their eight-week histories still reach back before the first reading, so the case is in them. [Chapter 6](#forecast-many-clients-at-once) applies the same rule to all thirty clients.

### A history that starts with zeros {#a-history-that-starts-with-zeros}

Start with the raw history, the eight weeks before each February cutoff with its zeros included. The share of zero hours in that history is {{out:late-starter-trim:zero percent before 2014-02-01}}% on Feb 1, 2014, {{out:late-starter-trim:zero percent before 2014-02-15}}% on Feb 15, 2014 and {{out:late-starter-trim:zero percent before 2014-02-28}}% on Feb 28, 2014. The share falls as the cutoff passes the first reading.

Starting the history at the first reading may fix it. Fitting AutoETS twice at each February cutoff, once on the raw eight weeks and once on the start history, which begins at `MT_115`'s first reading, shows whether it does, scored on the 24 hours from each cutoff.

[Example: late-starter-trim](../examples/late-starter-trim.py)

The damage is in the level, and it is worst on Feb 1. AutoETS fits the raw history without an error and forecasts without a warning. On Feb 1, 2014 it chooses the flat form, {{out:late-starter-trim:raw form 2014-02-01}}, and its forecast averages {{out:late-starter-trim:raw mean forecast 2014-02-01}} kWh an hour over the day. The readings that followed average {{out:late-starter-trim:raw mean actual 2014-02-01}} kWh. The MAE on that day is {{out:late-starter-trim:MAE raw 2014-02-01}} kWh. The likely cause is the zeros: they pull the level down, and the model cannot tell that they are not use.

On the other two days the raw history's errors are much smaller, at {{out:late-starter-trim:MAE raw 2014-02-15}} kWh on Feb 15, 2014 and {{out:late-starter-trim:MAE raw 2014-02-28}} kWh on Feb 28, 2014. So the damage depends on how many zeros the window holds. The rule is right whatever the zero share, because leading zeros are not use.

### Start each series at its first reading {#start-each-series-at-its-first-reading}

In this book, the start rule says that each time series begins at its first non-zero reading, and the zeros before it are dropped, because they mean that the meter hadn't started, not that demand was zero. It keeps every reading after that, zeros included, because the zeros after the start are real low use and a model needs them. A window that begins after the first reading keeps all its hours, since the rule removes leading zeros only. The rule lives in `examples/lib/starts.py`, so later chapters call the same code. Its function `history_from_start(df, cutoff)` returns one cutoff's history under the rule: the readings in the eight weeks before the cutoff, from the first reading onward. It finds that first reading from the rows before the cutoff only, so no reading after the cutoff reaches the model. It raises an error if a client has no reading before the cutoff, or fewer than 48 hours of history.

Before the rule is used, check that it does what the flag says. `check_start_rule` counts the rows the rule would drop across the whole series, and raises an error unless those rows are exactly the rows flagged `before_first_reading`. On the subset, the rule drops {{out:late-starter-trim:start rule drops, SUBSET8}} hours, and the flag marks {{out:late-starter-trim:flagged before_first_reading, SUBSET8}}. They match. The only late starter in the subset is `MT_115`.

The rule shortens the history most at the first cutoff, {{out:late-starter-trim:start history hours 2014-02-01}} hours against 1,344, and less as the cutoff moves past the first reading: {{out:late-starter-trim:start history hours 2014-02-15}} hours on Feb 15 and {{out:late-starter-trim:start history hours 2014-02-28}} on Feb 28.

The start history picks {{out:late-starter-trim:start form 2014-02-01}} at all three cutoffs, a form with multiplicative error, damped trend and additive season. The raw history changes its form between days, from the flat form on Feb 1 to {{out:late-starter-trim:raw form 2014-02-15}} on Feb 15, 2014 and {{out:late-starter-trim:raw form 2014-02-28}} on Feb 28, 2014.

The three-window MAE falls from {{out:late-starter-trim:MAE raw, three windows}} kWh to {{out:late-starter-trim:MAE start, three windows}} kWh. The gain is uneven across the windows, and all of that gain comes from Feb 1, where the MAE falls from {{out:late-starter-trim:MAE raw 2014-02-01}} to {{out:late-starter-trim:MAE start 2014-02-01}} kWh.

On Feb 15 the rule does worse, and on Feb 28 it does a little better. Over those two days together the raw history does slightly better, with a mean MAE of {{out:late-starter-trim:MAE raw, 2014-02-15 and 2014-02-28}} kWh against {{out:late-starter-trim:MAE start, 2014-02-15 and 2014-02-28}}.

The fits show how the rule loses on Feb 15. The start history is still short, {{out:late-starter-trim:start history hours 2014-02-15}} hours, and its damped trend forecasts lower than the raw fit does: {{out:late-starter-trim:start mean forecast 2014-02-15}} kWh an hour on average, against {{out:late-starter-trim:raw mean forecast 2014-02-15}} for the raw fit, when the readings averaged {{out:late-starter-trim:raw mean actual 2014-02-15}} kWh. That low forecast is the cost the case warns about. One client and three days are a small sample, so the figures illustrate the rule rather than prove it.

**Working rule:** When a client's history holds zeros, check whether its first non-zero reading falls inside the history. If it does, apply the start rule before any model sees the history, whatever the zero share, because leading zeros are not use. Run `check_start_rule` on the whole series first, and if it fails, find out why before you trim anything. Print the history length at each cutoff, because a short history is the first sign that the rule has taken too much.

## Why the book avoids automatic ARIMA at season 24 {#why-the-book-avoids-autoarima}

AutoARIMA is a procedure that chooses the form of an ARIMA model, which forecasts a series from its past values and past errors. The procedure sets how many of each to use, and how many rounds of differencing (taking step-to-step changes), mostly by a score that weighs fit against complexity. Those are the orders that [the book's model](#fit-a-fixed-seasonal-arima) fixes in the call. AutoARIMA runs a stepwise search over candidate orders, picks the best by AICc, which is its default, and stops after at most 94 candidate models (statsforecast {{version:statsforecast}}, `statsforecast/models.py`, and the stop message in `statsforecast/arima.py`). Each candidate is a full state-space fit. With a season of 24, each candidate that has seasonal terms at lag 24 is slow, and the search tries dozens of them, so it takes far longer than the fits in this chapter.

On the book's pinned setup, two CPUs with statsforecast {{version:statsforecast}}, one window for one client took about 75 seconds. That was one run on `MT_014` at the first standard cutoff. The subset needs 24 such windows, so one backtest of it would take about half an hour, against the 45 seconds the book allows an example. That is this book's own measurement, not an example in it, and it depends on the setup, so time it on your own machine before you plan a schedule around it. The fixed order costs one fit per window, which is the difference that matters here. Its weak point is a client whose pattern differs from the order's assumptions. The backtest is the check for that, and the [scores in the comparison section](#compare-models-on-the-same-cutoffs) are the place to look.

A fixed order is a judgement, not a finding. We chose (1,0,0)(1,1,0) with a season of 24 because the data has a daily pattern and the backtests in this chapter need a model that finishes. The order sits in the call, where a reader can see it and change it. Later chapters compare against it on the same windows, so a change to the order shows up in the scores.

**Working rule:** Do not run an automatic search with a season of 24 on hourly data in a schedule that refits every day. Time the search on one client before you commit to it. If it is too slow, fix the order and test that order in the backtest.

## What goes wrong in production {#what-goes-wrong-ch4}

- **A missing season.** A season length left at 1 gives a model with no daily pattern, and no error. The sign is that every client chooses a form with no season, such as ETS(A,N,N). A few clients doing so is a different case: a seasonal fit that fails, which the flat-form check in [the exponential smoothing section](#fit-exponential-smoothing) tests. Log the chosen forms at each refit.
- **A late starter's zeros.** A client that begins inside the history has its level pulled down until its first reading leaves the window. The sign is a forecast that runs low for days after the start. Count the zero share of each client's history before each refit, and apply the start rule to any client whose first reading falls inside the history.
- **Forms that change.** The chosen form can change between refits for one client. That is not wrong in itself, but a switch from a seasonal form to one with no season is worth checking against the readings. Keep the forms in the run log.
- **Costs that add up.** Fits scale with clients, times windows, times refits. Count them before you add clients to a schedule.
- **Intervals that miss.** The AutoETS intervals covered {{out:autoets-subset-backtest:coverage 95 AutoETS}} of hours on this sample, short of the nominal 0.95. Chapter 8 shows how to calibrate bands on earlier windows, and until a band is calibrated that way, do not present it as a 95% range.
- **How you would notice.** Run seasonal naive beside every statistical model on each day's windows, and log the MASE gap. A gap that changes sign from day to day is the signal to look at the model, not a result to report.

## Decisions this chapter made {#decisions-ch4}

- **AutoETS with a season of 24.** The default `model="ZZZ"` and the forced-season run, `model="ZZA"`, are both reported, because a flat choice can be a failed seasonal fit. This chapter makes no choice between the two forms: the standard-cutoff comparison is reported, not used to choose, and the choice belongs on earlier windows. [Chapter 1](#forecast-with-a-statistical-model) forced `ZZA` on the lead client, and this chapter shows the forced run for all eight.
- **A fixed ARIMA(1,0,0)(1,1,0)[24], with no search.** This is a stated judgement, and the backtest is what tests it.
- **Eight clients, not thirty.** Chapter 6 fits all thirty clients with one model. A per-client fit of AutoETS for all thirty over three windows takes about 97 seconds on the pinned setup, against the 45 seconds the book allows an example, so this chapter uses the subset.
- **The subset, the cutoffs and the scale.** `SUBSET8`, the three standard cutoffs, Dec 29 to Dec 31, 2014, 1,344 hours of history, and seasonal naive as the bar in every comparison. The MASE scale reads each client from its first reading, with the clock-change hours left out.
- **The clock-change hours.** Every subset example masks them and fills them from history, as [Chapter 3](#mark-clock-change-hours-as-missing) sets out. None of the three windows holds a clock-change hour, so the masking changes no forecast and no scored hour. It does change the MASE scale, because the scale reads all history before Dec 29, 2014, and it counts `MT_115` from Jan 14, 2014.
- **Late starters: February cutoffs and the start rule.** The December cutoffs do not meet `MT_115`'s late start, so the February cutoffs do. Chapter 6 applies the rule to all thirty clients.
- **Coverage for the two AutoETS runs only.** The ARIMA backtest is scored without intervals here.
- **No fitted values quoted.** The ARIMA script prints parameter names only, and the flat-form check prints counts only. Errors are rounded to two decimals and coverage to three.
- **A statistical baseline for Chapter 5.** The per-client AutoETS and ARIMA scores on these windows are the bar the gradient boosting model must beat.
- **What to carry forward.** A flat form can be a failed seasonal fit, so read the chosen forms beside every score. MAE and MASE can rank models differently, so say which one the decision needs. Start each series at its first reading, and add windows before choosing between close models.
