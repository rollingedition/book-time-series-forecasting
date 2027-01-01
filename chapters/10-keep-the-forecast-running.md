---
chapter_id: keep-the-forecast-running
---

# Keep the forecast running

Once a forecast runs every day, the question changes from whether it scored well to whether it still holds on the day it's used. This chapter builds the loop that answers that question. You'll refit a forecast on a schedule, log each day's forecast before its readings exist, check that the log used only what had arrived, score the readings as they come in, flag a day whose error is out of line with the backtest, and say when a model should be retired.

The stake is the next buying round. The supplier commits to power for the next day from the forecast, so a forecast that has gone wrong without anyone noticing costs money in that purchase. This chapter does not reduce that risk to zero. It makes the risk visible on the day it appears, using only what the supplier knew at the time.

The earlier chapters checked the supplier's forecast on past data. Each method was scored after the fact on the last days of 2014, with every reading in hand. In operation the order runs the other way. The supplier buys power for Dec 29, 2014 from a forecast made at 00:00 on Dec 29, the day's cutoff, using only what it knows at that time, and it learns what happened a day later. A forecast that held up on the backtest can drift. The clients change, a holiday falls inside the window, or a meter feed stops for a few hours. The supplier needs to see that before the next buying round, not in a review at the end of the quarter.

This chapter runs the loop for the last seven days of 2014, from Dec 25 to Dec 31. Each day gets one forecast for each of the thirty clients, made from its own midnight cutoff. Every time in this chapter is a data time. A [cutoff](#the-case-and-its-data) is 00:00 of its day, and a reading arrives at the end of its hour. The decision and calibration runs start on Nov 25 and Dec 9, 2014, and the refit cycle is anchored to Monday, Nov 24, 2014. All of these start after Jan 16, 2014. That is the first midnight at which the start rule admits all thirty clients into one model: `MT_115`'s first reading is at 00:00 on Jan 14, 2014, and the rule needs 48 hours of history from it, as [Chapter 6](#apply-the-start-rule-to-every-client) sets out.

A forecast says what the readings will do. It does not say why they do it. The loop can tell the supplier that demand has moved away from the forecast. It cannot tell the supplier which habit, price or weather caused the move, and this chapter does not try. A forecast that holds up is not a causal claim, and no flag in this chapter turns into one.

## Refit on a schedule {#refit-on-a-schedule}

A refit is fitting a forecasting model again on data that includes newer readings, so that its parameters keep up with change. It's often done on a schedule, such as once a week, and between refits the parameters stay as they are. Here the parameters are the model's trees, estimated again on the history known at a cutoff. Each forecast still reads the most recent readings to build its lag inputs, so the forecast reflects the last hours even when the trees do not.

One detail is often missed. mlforecast {{version:mlforecast}} fits each client's scaling again whenever it predicts from a new history: `predict` with `new_df` fits the target transforms on that history (`forecast.py` lines 1374 to 1412, and `core.py` lines 536 to 540 of the pinned release). Each client's mean and spread therefore come from the history known at every cutoff, and only the trees wait for a refit. That is not leakage, because that history is known at the cutoff.

The word needs one caution. In Hyndman and Athanasopoulos's *Forecasting: Principles and Practice*, 3rd ed. (FPP3), `refit()` applies a fitted model without re-estimating it ([FPP3, Chapter 13](https://otexts.com/fpp3/practical.html)). Here, "refit" means re-estimating the trees.

A refit must not use the readings it is about to forecast. A refit at cutoff `c` may read only readings that arrived by `c`. The loop enforces this by construction. The history for a refit, and for every forecast, holds only readings that had arrived by the cutoff, so the actuals of the day being forecast are never in it.

The cadence is the choice that remains. We considered two cadences, a refit every day or a refit every seven days. Both forecast every day from its own cutoff, with the same global model from [Chapter 6](#one-model-for-many-clients): one scaled LightGBM over the thirty clients, with lags of 24 and 168 hours and the client identifier. The global model runs here because it is the best choosable model on the decision windows: the recorded models in Chapter 9 have no forecasts there, so they cannot be chosen. They differ only in how often the trees are re-estimated. The weekly cycle is anchored to Monday, Nov 24, 2014, so its refits fall on Mondays: Nov 24, Dec 1, Dec 8 and so on. A run's refit dates therefore do not depend on the day the run starts. Each forecast uses the model fitted on the Monday on or before its cutoff.

We choose between the cadences on the four ordinary [decision windows](#choose-on-decision-windows), Nov 25, Nov 26, Dec 2 and Dec 3, 2014. None of them is a Portuguese holiday, and the held-out week is not used. The rule is the lower mean [MASE](#scale-errors-with-mase) on those windows. Every run in this chapter uses one scale per client, read from readings before Nov 25, 2014 under the rule in [Chapter 2](#take-the-mase-scale-from-history). The decision windows, the calibration windows and the held-out week share that yardstick. The decision and calibration histories reach back over the clock change of Oct 26, 2014. The loop fills that 01:00 hour from the hours either side, as [Chapter 3](#the-october-hour-that-holds-two) does.

Both cadences run on the four decision windows. Because the weekly model is one or two days old there, a model of each age from 0 to 6 days also forecasts those days.

[Example: refit-cadence-decision](../examples/refit-cadence-decision.py)

On the decision windows the weekly cadence has the lower mean MASE, by {{out:refit-cadence-decision:mean MASE, daily minus weekly}}, and it needs half as many fits on those four days: the daily cadence runs {{out:refit-cadence-decision:refits, daily}} refits, and the weekly cadence {{out:refit-cadence-decision:refits, weekly}}. Each refit reads {{out:refit-cadence-decision:rows read by one refit}} rows, which is thirty clients times 1,344 hours of history. In operation a weekly cadence needs one seventh of the fits.

A model up to six days old scores near a fresh one on the decision windows, and that is all the age check claims. Its mean MASE runs from {{out:refit-cadence-decision:mean MASE, model aged 3 days}} at three days, the lowest of ages 0 to 6, to {{out:refit-cadence-decision:mean MASE, model aged 5 days}} at five, the highest, with a fresh model at {{out:refit-cadence-decision:mean MASE, model aged 0 days}}. Age shows no trend, and the spread across all seven ages is wider than the gap between the two cadences. That gap is small, and four days cannot separate the cadences, so the example does not show that weekly is better. A reader with a larger model or a longer horizon should run the same check on their own decision windows.

The rule picks weekly, because its mean is lower. That gap sits inside the spread that model age alone produces, so the two cadences are close. When they are, the working rule takes the one with fewer refits, and the book says so here: weekly.

**Working rule:** Choose the refit cadence on ordinary days that come before the held-out week, scored on one scale that was read before the first of those days. Take the cadence with the lower mean MASE, and when the two are close, take the one with fewer refits and say so. Never refit on readings from the day you are forecasting.

## Log every forecast before its actuals arrive {#log-every-forecast-before-actuals}

A forecast log is a table that stores every forecast as it was made: the time, the model behind it and the predicted value. Once the real values arrive, they are compared with it to track accuracy. The supplier's log has one row for each client and hour. Each row holds the cutoff the forecast was made at, the time the row was written, the client, the hour, the forecast, its lower and upper bounds, the refit day of the model, two arrival times described below, and the count of readings filled for that forecast. The log has one job. It proves what the forecast said at the time, and what the loop could see when it said it. Without it, nobody can tell whether a later report used the forecast that was made, or a forecast rebuilt afterwards from a newer model and the actuals.

In this book, a rebuilt log is a record of past forecasts that was made afterwards, by running a model over old dates, instead of being saved at the time. It can contain information nobody had then, and so make the forecasts look better than they were. That is leakage in disguise, because the answers were already in when it was written.

The band in each row is built the way [Chapter 8](#build-intervals-from-residuals) builds one. It is the forecast plus the scaled residuals of the same hour, taken from the calibration windows, Dec 9 to Dec 20, 2014. They come before every held-out day and are fixed before the week begins. Each hour's residuals are pooled over the thirty clients, so each hour has {{out:rolling-refit-seven-days:calibration residuals per hour, pooled over clients}} of them, not twelve. Chapter 8's client bands pool the same residuals and are offered at 95% as well. This loop logs the 80% level only, because the retirement trigger in the last section reads the 80% band, and one level keeps the log and the trigger in step. The band is computed from the logged forecast and the fixed calibration residuals, so it needs no reading from the day it covers.

A log proves less than it appears to unless its checks can fail. The rule is that a model and a forecast read only readings that had arrived by the time they were made. The log therefore records two arrival times for each row. `fit_read_by` is the last arrival among the readings the model was fitted on, and it must be no later than the model's refit day. `read_by` is the last arrival among the readings the forecast read, and it must be no later than the cutoff. A comparison of `written_at` with the arrival of a reading would not test this. The replay writes `written_at` as the cutoff, so that comparison passes for any code. In production, `written_at` would come from the append-only store's clock. A replay can only label it. Both checks run on every row of the held-out week, and the model's check runs again on a deliberately leaky week, which it must catch.

[Example: rolling-refit-seven-days](../examples/rolling-refit-seven-days.py)

The log has {{out:rolling-refit-seven-days:log rows}} rows, one for each of thirty clients' 24 hours on seven days, and {{out:rolling-refit-seven-days:log rows whose model read only readings in by its refit day}} pass the model's arrival check, and {{out:rolling-refit-seven-days:log rows whose forecast read only readings in by its cutoff}} pass the forecast's. The week uses two models. The one fitted on Monday, Dec 22, serves Dec 25 to Dec 28, and the one refitted on Monday, Dec 29, serves Dec 29 to Dec 31, so the refit falls inside the week.

A check that never fails tells you little, so the week also runs with a leak. In that run, each day's model is refitted on the next day's readings, so it has seen the day it forecasts, and the model's check fails for every row: {{out:rolling-refit-seven-days:leaky log rows whose model read only readings in by its refit day}} rows pass. The leak also flatters the forecast. Its MAE on Dec 25 is {{out:rolling-refit-seven-days:leaky MAE 2014-12-25}} kWh, against {{out:rolling-refit-seven-days:MAE 2014-12-25}} kWh for the honest run. The check is the thing to keep. An edit that moves a refit onto the next day's readings turns the printed count to zero, and the recorded output then fails.

**Working rule:** Write each forecast's rows at its cutoff, from the readings that have arrived by then, with the refit day and both arrival times beside them. Never rebuild a past log from a newer model or from the actuals. If a day's rows are lost, mark that day as missing in the log, and do not fill it in afterwards.

## Score the log as actuals arrive {#score-the-log-as-actuals-arrive}

A reading scores the forecast logged for its hour when it arrives. The day's score is its daily MASE.

Daily MASE is the mean absolute scaled error of one day's forecasts: for each series, the day's average absolute error divided by the average absolute error that a simple baseline made on past data, then averaged over the series. The division makes series of different sizes comparable, and lower is better. Here the series are the thirty clients, the baseline is seasonal naive, and its error is the client's scale:

`daily MASE = mean over clients of (MAE over the day's 24 hours / scale)`

The scale is the one set in the [refit section](#refit-on-a-schedule), read from before Nov 25, 2014, and it does not change from day to day. A reading enters the score for its own day, and only after it has arrived, so the score never uses a value the supplier did not have at the time. That is the second half of the leakage rule in the [log section](#log-every-forecast-before-actuals). A day is scored once its last reading is in. For Dec 29, that is 00:00 on Dec 30.

Most days arrive whole. The held-out week has one day that does not. The lead client's last six readings of Dec 28, 2014, from 18:00 to 23:00, arrive at 09:00 on Dec 29. That is nine hours after the Dec 29 cutoff, so the Dec 29 forecast has to be made without them. The rule for this case is the book's own choice, and no source supports it:

- A reading that has not arrived at a cutoff is left out of that day's refit.
- For the forecast at that cutoff, the missing value is filled with the reading of the same hour a week earlier, which had arrived. The log counts how many values were filled.
- The forecast is not redone when the reading arrives.
- The reading is scored when it arrives, and its day is scored once its last reading is in.

The first option tried was to leave the missing values as they were. The library refused them. At the pinned version, {{version:mlforecast}} raised this error when the forecast was made:

```
ValueError: y column contains null values.
```

There are two ways to fill the gap. Forward fill is a way to handle missing values in a time series: each gap takes the last value seen before it. It uses only the past, so it leaks nothing from the future, but it stays flat through a long gap. Here it repeats the last reading that arrived. That flattens the evening, because the lead client's 18:00 to 23:00 values all become the 17:00 value, and lag 24 carries that flat evening into the next day's evening forecast. Filling from the same hour a week earlier keeps the evening's shape. We picked the fill on the decision windows, not the held-out week. There the same six readings are made late before each decision cutoff, and both fills forecast from them.

[Example: late-fill-decision](../examples/late-fill-decision.py)

The week-earlier fill is the more accurate of the two. Over the lead client's hours from 18:00 to 23:00, across {{out:late-fill-decision:hours scored, week fill}} forecast hours, its mean absolute error is {{out:late-fill-decision:MAE, lead client hours 18 to 23, week fill}} kWh, against {{out:late-fill-decision:MAE, lead client hours 18 to 23, forward fill}} kWh with forward fill. The book uses it in every run.

The held-out week shows the rule at work. {{out:rolling-refit-seven-days:readings that arrived late}} readings arrived late, and the Dec 29 forecast filled {{out:rolling-refit-seven-days:forecast inputs filled, Dec 29}} inputs. The Dec 29 refit left the same six readings out, so the branch that leaves a reading out of a refit runs in this week too. Dec 28 was complete at {{out:rolling-refit-seven-days:Dec 28 complete at}}.

A single day's MAE does not say whether the day was bad, because the level of demand changes from day to day. That is why the flag in the next section divides by a reference.

**Working rule:** Score each day when its last reading arrives, against the forecast logged at its cutoff, on the chapter's one scale. When a reading arrives late, score it then, count it in the log, and leave the logged forecast alone. Never change a forecast after its cutoff, even when the change would improve the score.

## Flag drift against the backtest {#flag-drift-against-the-backtest}

The daily scores from the [last section](#score-the-log-as-actuals-arrive) need a line that says when a day is out of line. A flag, in model monitoring, marks a period in which the model's error passed a set limit, such as twice its usual level, so that someone looks into it. Here the period is a day, and the flag is a question about it, not a verdict. The rule asks whether a day's daily MASE is out of line with what the model did before. A day is flagged when its daily MASE is above twice a reference. The reference is the median daily MASE of the calibration windows, Dec 9 to Dec 20, 2014. Those days are earlier than every day the flag judges. None of them is a Portuguese holiday, although Dec 9's lag-24 readings reach back to Dec 8, Imaculada Conceição, a national holiday. That echo is one day's worth, and the median damps it.

The factor of two is the book's rule of thumb. We know of no published threshold for this kind of flag, so the number is ours, and we label it as one. We checked it on the decision windows, where the four ordinary days test whether the flag fires without a known cause.

[Example: drift-flag-rolling](../examples/drift-flag-rolling.py)

No ordinary decision day is flagged at a factor of two ({{out:drift-flag-rolling:decision days flagged}} flagged). The largest decision day is {{out:drift-flag-rolling:largest decision day, times the reference}} times the reference. A smaller factor, such as 1.5, would leave little margin over that day, so a slightly unusual ordinary day could be flagged. We kept two for its margin. Four ordinary days cannot show how often ordinary days get flagged.

{{out:drift-flag-rolling:held-out days flagged}} of the seven held-out days are over the line, Dec 25 and Dec 26. Their daily MASE is {{out:drift-flag-rolling:MASE 2014-12-25}} and {{out:drift-flag-rolling:MASE 2014-12-26}}, against a flag line of {{out:drift-flag-rolling:flag above, MASE}}. Dec 31, New Year's Eve, comes next, below the line.

Both flags have a known cause. Dec 25 is Christmas Day, a Portuguese holiday. The model has no holiday input. [Chapter 5](#measure-what-each-feature-adds) tried calendar and holiday columns on the subset's decision windows, the holiday ones among them, and none beat plain lags, so [Chapter 6](#one-model-for-many-clients) gave the global model none. Dec 26 is not a holiday in Portugal, but its lag-24 reading is Dec 25. The forecast for each hour of Dec 26 reads the same hour on Dec 25, so the holiday's pattern carries into the next day. These are calendar effects, not drift, and the loop cannot tell the difference. It only flags the days. A person reads each flag and checks the calendar.

One day is not a verdict. A single high day can come from a holiday, a storm or a reading that was entered wrongly. Two flags in a row, with no calendar cause, are a reason to look at the model. The next section says what to do then.

**Working rule:** Flag a day when its daily MASE is above twice the median of the earlier calibration windows, and then ask whether a calendar cause explains it. Record the cause beside the flag when there is one. Treat two unexplained flags in a row as the start of a retirement check, never as proof that the model is broken.

## Know when to retire a model {#know-when-to-retire-a-model}

Retiring a model is taking it out of use for good, usually after another has taken over its work. A common reason is that its errors stay high even after it's fitted again on newer data. A refit is the lighter move, and it comes first. This chapter names three triggers for either move, and each one reads a number the loop already logs. They are sustained drift, an uncovered band, and a change in a library the model depends on.

In this book, sustained drift is a rise in a model's error that lasts for several periods in a row, with no passing cause such as a holiday. It is a sign that the data has changed, and that the model needs retraining or replacing. As the first retirement trigger, it means flags on consecutive days with no calendar cause.

The second trigger reads the bands. In this book, an uncovered band is a forecast range that contains far fewer of the real values than it promises, for several days, which is a sign that the model needs refitting or replacing. Here that is the 80% band covering well under 80% of readings on several days.

That trigger needs a sense of what ordinary coverage looks like. On the ordinary days, Dec 27 to Dec 31, coverage at 80% stays between {{out:rolling-refit-seven-days:coverage 80 2014-12-31}} and {{out:rolling-refit-seven-days:coverage 80 2014-12-27}}. Dec 29, when the late readings arrive, and Dec 31, New Year's Eve, count as ordinary days here. Dec 25 is lower, at {{out:rolling-refit-seven-days:coverage 80 2014-12-25}}, and Dec 26 is at {{out:rolling-refit-seven-days:coverage 80 2014-12-26}}, for the reason the flags gave. Dec 25 is the holiday, and Dec 26 reads it through lag 24. The bands are a little narrow even on ordinary days, as [Chapter 8](#calibrate-on-earlier-windows) found. So a day between 0.70 and 0.80 is normal here, and a day far below that is not.

To show what the flags and bands do, the chapter stages a change. It is invented for the test, not a fact about the supplier's data. From Dec 27, 2014, every reading of all thirty clients is multiplied by 0.6, as if demand had dropped by 40%. The held-out week then runs on the changed readings, with the same cadence, reference, rule and bands as before.

[Example: drift-after-a-change](../examples/drift-after-a-change.py)

All {{out:drift-after-a-change:held-out days flagged}} held-out days are flagged. Dec 25 and Dec 26 are flagged for Christmas and its echo, as before, and each day from Dec 27, the first changed day, is flagged too. On Dec 27 the daily MASE is {{out:drift-after-a-change:MASE 2014-12-27}}, and coverage falls to {{out:drift-after-a-change:coverage 80 2014-12-27}} that day, the lowest of the week.

One scheduled refit did not clear the flags. The refit on Monday, Dec 29, is the only step in this test that refits on changed readings, and it read Dec 27 and Dec 28 at the lower level. Its daily MASE fell by about 40%, from {{out:drift-after-a-change:MASE 2014-12-28}} on Dec 28 to {{out:drift-after-a-change:MASE 2014-12-29}} on Dec 29, but Dec 30 and Dec 31 stayed above the line. Coverage recovered to {{out:drift-after-a-change:coverage 80 2014-12-29}} on Dec 29 and {{out:drift-after-a-change:coverage 80 2014-12-31}} on Dec 31, still far below 80%.

{{fig:drift-flags}} draws the held-out week's daily MASE twice, as recorded and after the stated test, against the flag line of {{out:figure-drift-flags:flag line, MASE}}, twice the reference of {{out:figure-drift-flags:reference, median daily MASE}}. The two lines are the same through Dec 26, before the test starts. From Dec 27 the as-recorded line stays under the flag line, while the after-the-test line stays above it on every day. A holiday's flags lift after a day or two, but a change holds, which is what the first retirement trigger reads.

![As recorded, only Dec 25 and Dec 26 are above the flag line; after the stated test, every held-out day is](../examples/figures/drift-flags.svg "The daily MASE of the held-out week, as recorded and after the stated test")

[Example: figure-drift-flags](../examples/figure-drift-flags.py)

A run of flags like this, with coverage that low, is a case for an early refit, and the book's rule is to refit early. We did not test an early refit on a day of its own, so that rule is a rule of thumb and not a measured result.

The third trigger is a library change. Libraries release often, and a later release can change an output even when the code stays the same. The loop depends on {{version:mlforecast}} and {{version:lightgbm}}. Prophet, which Chapter 9 pins at {{version:prophet}}, is not part of this loop, but it is another pinned library, and its release history shows how often such a library moves ([PyPI release history](https://pypi.org/pypi/prophet/json)). A release is a reason to run this chapter's checks again. It is not, by itself, a reason to retire a model.

These checks are the forecast log, the flags and the coverage of the bands. They are not a monitoring system. A monitoring system is the set of checks, alerts and dashboards that watch software or data in use, together with the people who respond to them. It's there to catch failures and slow declines before users do. For the supplier it would also cover data quality across many feeds. A later book on monitoring models in production can continue this case, and this chapter ends where that book would begin.

**Working rule:** Refit early when flags run on several days in a row with no calendar cause, or when the 80% band covers far below 80% of readings on several days, and record the trigger with the log. Retire the model when an early refit does not clear the flags. Re-run this chapter's checks when a pinned library is released, and keep the pins until the checks pass on the new version.

## What goes wrong in production {#what-goes-wrong-ch10}

A feed can stop in the middle of a history. The loop does not fill a reading the feed never delivered. A gap in the middle would shift every lag, so the code raises an error instead. Only the clock-change hours are filled, by [Chapter 3's rule](#mark-clock-change-hours-as-missing). A reading still missing at the end of a history is different, and the [late-data rule](#score-the-log-as-actuals-arrive) handles it.

A refit can leak. If a refit reads the readings of the day it is about to forecast, the backtest looks better than the live run will be. You would notice it as live MASE well above the backtest's for the same days. The loop prevents this by its history rule, and that rule is the one thing to keep when the loop is rewritten. Keep the leak checks from [Chapter 3](#check-a-backtest-for-leakage), the shift test, and from [Chapter 7](#split-a-total-by-share), the poisoning check. In this book, the poisoning check is a test for leakage from the future: it replaces every value from a cutoff on with a wrong one, then confirms that whatever should depend only on earlier data stays the same. Here that means the shares, the total's MASE scale and the start-rule history.

A flag on the mean of thirty clients can hide a change in one client. A large change in one client moves the daily MASE only by the change in that client's daily MASE divided by thirty. The stress example moves every client at once, so the flags fire. We did not test a change in one client alone. You would notice it as that client's own MASE far above its calibration median. That is the first gap we would close, perhaps with a second flag on each client's own MASE.

A pinned library can still change behaviour when the pin is updated. The null-value error in [the scoring section](#score-the-log-as-actuals-arrive) is behaviour of mlforecast {{version:mlforecast}}. A later version could fill, drop or accept the gap, and the forecast would change. Updating the pin is a change to the forecast, and it needs the checks to run again.

The last failure is the log written after the fact. Nothing in an example stops a team from rebuilding a log later, and the rebuilt output would look correct. The two arrival columns and their checks are what show it. When those checks are removed, the log stops proving anything.

**Working rule:** Keep three checks in every run: the history rule that keeps the future out of each refit and forecast, the two arrival checks on each log row, and the leak checks from Chapters 3 and 7. When one of them fails, stop the loop and fix the cause before the next forecast. Do not repair a history or a log by hand, because a hand repair is the kind of change the checks exist to catch.

## Decisions this chapter made {#decisions-ch10}

- **Refit cadence:** every seven days, on Mondays. Weekly had the lower mean MASE on the decision windows, by {{out:refit-cadence-decision:mean MASE, daily minus weekly}}, a gap inside the spread that model age alone produces, so the tie-break applies and the book takes the cadence with fewer refits.
- **One MASE scale:** read from the readings before Nov 25, 2014, and used for every run in this chapter, following the rule in [Chapter 2](#take-the-mase-scale-from-history). A decision day, a calibration window and a held-out day are therefore scored on one yardstick, and no scored hour helped set it.
- **Flag rule:** a day is flagged above twice the median daily MASE of the calibration windows, Dec 9 to Dec 20, 2014. The factor of two is a labelled rule of thumb, kept for its margin over the ordinary decision windows.
- **Bands:** 80% only, because the retirement trigger reads that level; [Chapter 8](#calibrate-on-earlier-windows) also offers 95%. The bands use the scaled residuals of the same hour, pooled over the thirty clients, from the twelve calibration windows, fixed before the held-out week. No total forecast, total band or purchase quantile is logged, so the log checks the client forecasts and not the purchase that Chapter 8 makes against the total. A supplier who buys against the total would add that quantile to the log.
- **Late readings:** left out of the refit, filled from the same hour a week earlier for the forecast, counted in the log, scored when they arrive, and never used to redo a forecast. The fill was chosen on the decision windows. The rule has no source and is the book's own.
- **Scope:** seven days for thirty clients. A week holds a holiday, a late reading and a weekly refit that falls inside it, so it shows each rule. A longer run would measure how often ordinary days get flagged, which this chapter does not measure.
- **Monitoring boundary:** this chapter's checks only. The monitoring system that would watch them over time is outside this book.
- **Your own case:** the book's last decision hands the work back. The supplier's case ends here: a weekly refit, a log that checks what each forecast read, scoring as the readings arrive, and a flag against the backtest. Your case needs these decisions made again on your own data: the refit cadence on your ordinary decision windows, the late-data rule on the feed you actually receive, the flag factor on your calibration windows, and the band level your buying rule needs. Make each one on days before your held-out week.
