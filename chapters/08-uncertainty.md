---
chapter_id: quantify-forecast-uncertainty
---

# Quantify forecast uncertainty

This chapter puts a range around each day-ahead forecast, so you can say whether a purchase can rely on it. You'll calibrate prediction intervals on days that come before the days you score, measure how often they hold, and choose the level to buy at from the two costs of an error.

## Why one number is not enough {#why-one-number-is-not-enough}

The forecasts so far give one number for each client and hour, and a single number is not enough to buy on. The supplier cannot buy an expected value. It buys an amount of power a day ahead for each hour, so it needs a range around each forecast. Each kWh it buys is either used or not. Buying short means buying the rest later at a premium, and buying long means paying for power that nobody uses. The two errors cost different amounts, so the right purchase is usually not the forecast itself. Take one hour. Suppose the forecast is 100 kWh. If the reading turns out 10 kWh higher, the supplier is short and pays the short cost on those 10 kWh. If it turns out 10 kWh lower, the supplier has 10 kWh it pays for and does not use. When the short cost is three times the unused cost, a purchase above the forecast costs less on average, because it makes the expensive error less likely. How far above the forecast the purchase should sit depends on that ratio, and on how wide the errors are.

This chapter states two costs as assumptions. A kWh bought short costs {{out:buy-ahead-level-by-cost:cost of a kWh short}} cost units, and a kWh bought and not used costs {{out:buy-ahead-level-by-cost:cost of a kWh unused}}. These numbers are illustrative. They are not prices, and the book does not claim that any real supplier faces them. [A later section](#choose-the-level-from-the-cost-of-error) shows how they set the purchase.

A prediction interval is a range that should contain a future value with a stated probability, such as 90%. It shows how uncertain a forecast is, which a single number can't. Here it gives a lower and an upper bound for each hour, and this chapter also calls it a band. A prediction interval's level is the percentage of future values that it's meant to contain, such as 80% or 95%. A higher level gives a wider interval. The outputs write it as a plain number, 80 or 95.

Coverage, for prediction intervals, is the share of actual values that fall inside their intervals. Over many forecasts, 90% intervals should cover about 90% of them; less means that the intervals claim too much certainty. Coverage belongs to many forecasts made the same way, not to one. One day's band either contains the readings or it does not. Across the {{out:buy-ahead-level-by-cost:scored hours}} hours of three days, the share inside the band is a measurement. Across a year of days, it becomes a track record. A 95 percent band whose hours fall inside it 90 percent of the time has undercovered, but no single day shows it. Only the average over many hours shows it, and that average is what we measure.

Quantiles connect the bands to the costs. The lower bound of a central 80 percent interval is the 0.1 quantile of the forecast's distribution, the value that the reading falls below one time in ten. The upper bound is the 0.9 quantile. The purchase that minimises the expected cost is also a quantile, and [Choose the level from the cost of error](#choose-the-level-from-the-cost-of-error) derives which one.

In the case, the range that matters is the total's, because the total is what the supplier buys. [Chapter 6](#one-model-for-many-clients) forecast the thirty clients with one global model, and the total is the hourly sum of those forecasts. Each client has its own range, but the total's range cannot be read off the clients' ranges by adding them. [Choose the level from the cost of error](#choose-the-level-from-the-cost-of-error) compares the two.

**Working rule:** Ask for a range wherever the costs of the two errors differ, and choose its level from those costs rather than from a number that looks reassuring. Report coverage as the share of hours inside the band over many windows, never as the chance that one day falls inside.

## Build intervals from residuals {#build-intervals-from-residuals}

A range needs bounds, and the simplest bounds come from past errors. A residual is the gap between an observed value and what a model gave for it: observed minus predicted. It's often measured on the data the model was fitted to, where patterns left in the residuals show what the model missed. Here a residual is the error of an earlier forecast: the reading minus the forecast, `e = y - f`.

Conformal prediction is a method that puts a range around any model's prediction, sized from its errors on data it wasn't trained on. If there are enough of those errors, and new data behaves like the data they came from, the range holds the true value about as often as promised, such as 90%. In this chapter, the errors are the residuals of forecasts made the same way on earlier days, in calibration windows.

A calibration window is a stretch of past data that a model forecasts without having been fitted on it, so that its errors can be measured. Those errors then set how wide the ranges around later forecasts should be. The window always comes before the cutoffs being forecast, and it is never one of the windows that are scored.

To build a band, take the residuals of a set of calibration windows, group them by horizon step, and read off the quantiles you need. A day-ahead forecast made at 00:00 has one horizon step for each hour of the day, so the group is the hour alone. For a level `L` in percent, the bounds for a forecast `f` made at a given step are:

```text
lower = f + Q((1 - L/100) / 2)
upper = f + Q((1 + L/100) / 2)
```

where `Q(p)` is the empirical p-quantile of the calibration residuals at that step. The method assumes no model of the errors. It only assumes that the calibration residuals resemble the residuals to come, which [a later section](#calibrate-on-earlier-windows) tests.

The library that does this for the book's model is mlforecast, at version {{version:mlforecast}}. Its class `PredictionIntervals` takes a number of windows, a horizon and a method, and it has four conformal methods: `conformal_error`, `conformal_distribution`, and their weighted versions. The two unweighted methods score the absolute residuals, `|y - f|`, so their bounds are symmetric around the forecast (mlforecast {{version:mlforecast}}, `mlforecast/conformal_prediction.py`, function `compute_conformity_scores`). The default, `conformal_distribution`, works one client and one horizon step at a time. For each client and step it takes the calibration windows' absolute residuals, makes the paths of the forecast plus and minus each one, and reads the quantiles of those paths. Nothing is pooled across clients. The statistical library, statsforecast at version {{version:statsforecast}}, names its interval class `ConformalIntervals`, not `PredictionIntervals`.

To see what the library does with a short calibration history, run its class with three calibration windows. It scores the three standard cutoffs, Dec 29 to Dec 31, 2014, each at 00:00. Those are the held-out week's last three days, and the days this chapter scores. mlforecast refits the global model at each cutoff and calibrates each one on the three before it.

[Example: conformal-three-windows](../examples/conformal-three-windows.py)

The output shows the failure before any fix: across the {{out:conformal-three-windows:scored hours}} client-hours, the bands at the 80 level cover {{out:conformal-three-windows:coverage at 80}} and at the 95 level {{out:conformal-three-windows:coverage at 95}}. Both fall short of their labels, and the bands at 80 are {{out:conformal-three-windows:mean width at 80}} kWh wide on average.

The design sets a ceiling, and the 95 result sits on it. With three windows, each client and hour has three absolute residuals, and the band reaches no further than the largest of them. For exchangeable errors, the test error is the largest of four absolute errors one time in four, so the band misses it that often. The highest coverage three windows allow is {{out:conformal-three-windows:highest coverage three windows allow, any level}}, at any level. Under the same exchangeable assumption, the band's expected coverage is {{out:conformal-three-windows:simulated coverage at 80, exchangeable errors}} at 80 and {{out:conformal-three-windows:simulated coverage at 95, exchangeable errors}} at 95. The simulation draws normal errors, with the same construction. The measured figures are a little above those expected values, so the calibration windows did not have smaller errors than the scored days. Calm calibration windows would push coverage below the expected value, not above it. The shortfall is the construction's.

The coverage by day shows where the shortfall sits. At the 80 level it is {{out:conformal-three-windows:coverage at 80 on 2014-12-29}} on Dec 29, {{out:conformal-three-windows:coverage at 80 on 2014-12-30}} on Dec 30 and {{out:conformal-three-windows:coverage at 80 on 2014-12-31}} on Dec 31. The forecast errors on those days were {{out:conformal-three-windows:mean absolute error on 2014-12-29}}, {{out:conformal-three-windows:mean absolute error on 2014-12-30}} and {{out:conformal-three-windows:mean absolute error on 2014-12-31}} kWh on average. Dec 31 has the largest errors and the lowest coverage, and three days cannot separate day-to-day variation from the design.

A second problem comes from the calibration. Each cutoff calibrates only on days before it: the bands for Dec 31 use Dec 28, 29 and 30. But Dec 29 and Dec 30 are scored days too. So the three scored windows are not independent, because one window's calibration contains the readings of another scored window. No band uses its own day's readings, and the rule is right for operation, where those readings are known. For a test it weakens the result. Fixing it would need a separate calibration fit for each cutoff, which is more than a one-argument change, so the chapter's own bands use a fixed calibration set instead, as [Calibrate on earlier windows](#calibrate-on-earlier-windows) shows.

**Working rule:** Build each band from the residuals of windows that come before its cutoff, and check the coverage it reaches on windows it did not use before you trust it. Read the level a design can reach before you read the coverage. Three residuals per client and hour cannot reach either label, so the fix is a larger calibration set, not a different reading of the output.

## Calibrate on earlier windows {#calibrate-on-earlier-windows}

The calibration windows must come before the windows you score, and they must not share a target hour with them. The book adds one more rule: a calibration window must not fall on a Portuguese public holiday, because a holiday's load follows the calendar rather than the week before it. The rule applies to the decision windows as well. The held-out evaluation calibrates on twelve ordinary days, Dec 9 to 20, 2014, which end four days before the held-out week. Both examples in this section print the holiday hours and the shared hours in their calibration, and both counts are zero.

Twelve windows with thirty clients give {{out:conformal-earlier-windows:calibration residuals per hour of the day}} residuals for each hour of the day. They come from twelve days, though, and the thirty clients share each day's weather and calendar. So a day-level error is still a sample of twelve. The pooled residuals have a second problem. The clients differ enormously in size. In the scored week the largest client, {{out:conformal-earlier-windows:largest client}}, averages {{out:conformal-earlier-windows:mean hourly load of the largest client}} kWh an hour over the three scored days. Pooled residuals in kWh are dominated by such clients, so the bands fit the large clients and misfit the small ones. The fix is to divide each client's residuals by that client's scale before pooling, and multiply the bound back by the scale of the client being forecast. The scale is the seasonal naive error on the history before the first calibration cutoff, the same kind of scale the book uses for MASE. With the scale, the thirty clients count alike.

Two choices in this design were made on the decision windows, not on the held-out evaluation. The [decision windows](#choose-on-decision-windows) are the four cutoffs from Nov 25 to Dec 3, 2014. Their calibration is Nov 9 to 20, 2014, twelve holiday-free days that end four days before the first decision cutoff, the same shape as the held-out design. The windows are scored on their own, and the held-out evaluation is not read. The choices are judged by the interval score and the lowest client's coverage. The interval score measures how good a prediction interval is: its width, plus a penalty when the actual value falls outside it, larger the further out the value is and the surer the interval claims to be. Lower is better, which rewards narrow intervals that hold the actual values as often as they claim. For a reading that misses the band, the penalty is the distance of the miss times 2 over the miss rate the level allows ([Gneiting and Raftery (2007)](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf), eq. 43). Those windows settle both choices, as the measurements below show.

[Example: conformal-decision-windows](../examples/conformal-decision-windows.py)

{{fig:client-coverage-scaled}} sorts each client's coverage at 80, circles unscaled and squares scaled. Counted for this figure only, not as a judging measure, {{out:figure-client-coverage-scaled:unscaled residuals, clients within 0.1 of 0.8}} clients sit within 0.1 of the 0.8 target unscaled, and {{out:figure-client-coverage-scaled:scaled residuals, clients within 0.1 of 0.8}} scaled.

![With the scale, more clients' coverage at 80 sits near the dashed target line](../examples/figures/client-coverage-scaled.svg "Each client's coverage at 80 on the decision windows, sorted")

[Example: figure-client-coverage-scaled](../examples/figure-client-coverage-scaled.py)

Scaling wins on the two measures the variants were judged by, and loses only on the pooled coverage at 80. The worst-covered client's coverage at 80 rises from {{out:conformal-decision-windows:unscaled, lowest client coverage at 80}} to {{out:conformal-decision-windows:scaled, lowest client coverage at 80}}, and the interval score at 80 falls from {{out:conformal-decision-windows:unscaled, interval score at 80}} to {{out:conformal-decision-windows:scaled, interval score at 80}}. It falls at 95 as well, as the output shows.

We judged the variants by these two measures because the pooled figure hides clients. We chose them after seeing the decision numbers, so the pooled figure is reported beside them. At 80 the pooled coverage is closer to its label without the scale, at {{out:conformal-decision-windows:unscaled, coverage at 80}} against {{out:conformal-decision-windows:scaled, coverage at 80}}. The scale stays.

Finite-sample levels are the slightly more extreme quantile levels used to build a prediction interval from a limited number of past errors. The small shift outward allows for the next error, which isn't among them. It is meant to keep the interval's average coverage at the promised level, and it assumes that new errors behave like the past ones. Each new residual is one more among n + 1, so each quantile level moves to `floor((n + 1) * a) / n` for the lower bound and `ceil((n + 1) * (1 - a)) / n` for the upper, where `n` is the number of residuals and `a` the tail share.

The finite-sample levels stay out of the bands. Their effect on the scaled coverage at 80 is small, from {{out:conformal-decision-windows:scaled, coverage at 80}} to {{out:conformal-decision-windows:scaled, finite, coverage at 80}}, and the interval score at 80 gets worse, from {{out:conformal-decision-windows:scaled, interval score at 80}} to {{out:conformal-decision-windows:scaled, finite, interval score at 80}}. It gets worse at 95 too, as the output shows. The correction widens the bands and does not help, so the bands do not use it.

The held-out evaluation applies the same design to the standard cutoffs, which are the days the rest of the chapter scores.

[Example: conformal-earlier-windows](../examples/conformal-earlier-windows.py)

The scaled bands still fall short of both labels on the standard cutoffs: they cover {{out:conformal-earlier-windows:coverage at 80}} of client-hours at 80 and {{out:conformal-earlier-windows:coverage at 95}} at 95. Their mean widths are {{out:conformal-earlier-windows:mean width at 80}} kWh and {{out:conformal-earlier-windows:mean width at 95}} kWh.

The scores are {{out:conformal-earlier-windows:interval score at 80}} at 80 and {{out:conformal-earlier-windows:interval score at 95}} at 95. They are in kWh, so the large clients dominate them. Lower is better.

The pooled bands still have to be read per client. The lowest client coverage at 80 is {{out:conformal-earlier-windows:lowest client coverage at 80}}, for the client the scaled bands fit least well. With unscaled residuals, the largest client is covered in {{out:conformal-earlier-windows:largest client coverage at 80, unscaled residuals}} of its hours at 80. The pooled kWh bands were set by the large clients, and they miss the largest client entirely.

Two more checks on the standard cutoffs test the design. Calibrating on only the three days nearest the scored week, Dec 18 to 20, gives {{out:conformal-earlier-windows:coverage at 80 from three calibration days}} at 80, against {{out:conformal-earlier-windows:coverage at 80}} with all twelve. Three days are a smaller sample, and the coverage is a little lower. The finite-sample levels give {{out:conformal-earlier-windows:coverage at 80 with finite-sample levels}} at 80, a small change that agrees with the decision windows: the correction does little for the client bands.

**Working rule:** Calibrate on windows that come before the scored ones, with no holiday in them, and scale each client before pooling its residuals. Make each design choice on windows that are not the ones you report. Report how many windows and residuals went into the bands and the coverage they gave on the scored days, even when that coverage falls short of the level.

## Measure coverage on held-out days {#measure-coverage-on-held-out-days}

Coverage is measured on days that the calibration never used. The standard cutoffs give three days, and each day gives 24 hours for each client, so the {{out:conformal-three-windows:scored hours}} client-hours are not that many independent observations. The thirty clients share the calendar and the weather, so the hours of one day agree with one another. For day-level errors the sample is three days, which cannot measure a coverage level. Three days can show that a band fell short on those days, but they cannot say by how much a band falls short over a longer period.

The supplier buys the total, so the total's coverage matters most. Its bands are built from its own residuals over the same twelve days, with the quantiles read directly, and are offered at 80 only, because twelve residuals cannot support 95. With signed bounds, the band from the smallest residual to the largest covers at most {{out:buy-ahead-level-by-cost:highest coverage the total's residuals allow}} of the time, if the residuals are exchangeable, and a 95 band, or a 90 band, asks for more.

The total's bands cover {{out:buy-ahead-level-by-cost:total coverage at 80}} of its {{out:buy-ahead-level-by-cost:scored hours}} scored hours at 80. For exchangeable errors, the same construction covers {{out:buy-ahead-level-by-cost:simulated coverage at 80, exchangeable errors}}, so most of the gap to 80 comes from the twelve-residual sample. [The section on cost](#choose-the-level-from-the-cost-of-error) puts these bands to use.

The total's errors vary by day. The mean absolute error of the total was {{out:buy-ahead-level-by-cost:mean absolute error of the total, calibration days}} kWh on the calibration windows and {{out:buy-ahead-level-by-cost:mean absolute error of the total, scored days}} kWh on the scored days. Dec 31 accounts for most of the gap between the scored days and the calibration windows.

| Scored day | Error of the total, kWh | Coverage at 80 |
| --- | --- | --- |
| Dec 29, 2014 | {{out:buy-ahead-level-by-cost:total mean absolute error on 2014-12-29}} | {{out:buy-ahead-level-by-cost:total coverage at 80 on 2014-12-29}} |
| Dec 30, 2014 | {{out:buy-ahead-level-by-cost:total mean absolute error on 2014-12-30}} | {{out:buy-ahead-level-by-cost:total coverage at 80 on 2014-12-30}} |
| Dec 31, 2014 | {{out:buy-ahead-level-by-cost:total mean absolute error on 2014-12-31}} | {{out:buy-ahead-level-by-cost:total coverage at 80 on 2014-12-31}} |

The coverage does not follow the errors. Dec 29 has the lowest coverage with a middle-sized error, and Dec 31 has the largest error with a middle-sized coverage. Each day has 24 hours, and three days are too few to tell the two apart.

The finite-sample levels would change the total's figure. On the scored days they give {{out:buy-ahead-level-by-cost:total coverage at 80 with finite-sample levels, not used}} at 80. The choice was made on the decision windows, where the correction widened the total's bands and worsened their interval score, so the bands do not use it. The decision windows also show that the direction of the gap is not fixed. There the total's 80 bands covered {{out:conformal-decision-windows:total, coverage at 80}} of hours, more than their label, and the finite levels pushed that to {{out:conformal-decision-windows:total, finite, coverage at 80}}.

[Angelopoulos and Bates (2022)](https://arxiv.org/pdf/2107.07511) show that split conformal prediction covers the test point with probability at least `1 - alpha` when the calibration and test points are independent and identically distributed, or more generally exchangeable. They also note that adjacent points in a time series are not exchangeable, using a temperature series as the example. The same holds for hourly load: each hour carries the one before it, and a day's hours share the weather and the calendar.

A coverage gap is the shortfall between how often prediction intervals promise to contain the true value and how often they do. In conformal prediction it can appear when new data no longer behaves like the data that the intervals were set on. [Barber and co-authors (2023)](https://arxiv.org/abs/2202.13415) use the name for the loss in coverage when exchangeability fails. Their bound on it does not assume a particular joint distribution. It is small when recent calibration points are weighted in a way that matches the test point's distribution, as in slow drift. That result is theoretical, and this chapter does not test it. A 2026 preprint, [a survey of conformal methods for dependent series](https://arxiv.org/abs/2601.18509), states that temporal dependence violates the exchangeability assumption. It is not peer reviewed, and we cite it only for that point.

Dependence also decides when the misses fall, which a coverage figure cannot show. A band can cover close to its label on average and still miss in long stretches. A 2026 preprint on gridded temperature forecasts, [Distribution-Free Uncertainty Quantification for Weather Forecasting](https://arxiv.org/abs/2611.24329) (arXiv:2611.24329v1, read Nov 21, 2026), measures this. Its author reports that conformal bands fitted cell by cell reach near their nominal coverage of 2 m temperature from the ERA5 reanalysis. Yet the share of cells covered varies from day to day about 3 to 10 times as much as independent cells would give, and the misses cluster in time, both for a small CNN and for the ECMWF HRES forecast. It is one preprint, on one variable and one coarse grid, so we take only the caution from it and test it on the total's bands at 80.

[Example: total-band-miss-runs](../examples/total-band-miss-runs.py)

The total's misses come in runs. The longest is {{out:total-band-miss-runs:longest run of missed hours}} hours outside the band in a row. The same hours in shuffled order give a longest run of {{out:total-band-miss-runs:longest run of missed hours, shuffled, mean}} on average, and only {{out:total-band-miss-runs:share of shuffles with a run this long}} of the shuffles reach one that long.

The hour after a miss points the same way, because it missed too in {{out:total-band-miss-runs:misses followed by a miss}} of cases, against {{out:total-band-miss-runs:misses followed by a miss, shuffled, mean}} once the order is broken. So report how misses persist beside the coverage, such as the longest run of missed hours, since a supplier short for several hours in a row pays for all of them before the next day's purchase can respond.

{{fig:total-band-misses}} marks each missed hour; the longest run starts {{out:figure-total-band-misses:longest run starts}}.

![The total's misses cluster in runs, the longest late on the last scored day](../examples/figures/total-band-misses.svg "The total's band at 80, its actual hours, and the hours outside the band")

[Example: figure-total-band-misses](../examples/figure-total-band-misses.py)

So the book promises nothing about coverage that it does not measure. The coverage in this chapter is what three days showed, under the calibration described in [Calibrate on earlier windows](#calibrate-on-earlier-windows).

**Working rule:** Report coverage on windows that the calibration never used, with the number of windows and the coverage of each. Keep the same measure in a running log once the forecast runs every day, as [Chapter 10](#keep-the-forecast-running) does. Read three scored days as a warning, not as a measurement of the level you were promised.

## Choose the level from the cost of error {#choose-the-level-from-the-cost-of-error}

The supplier buys one amount for each hour, and the costs of the two errors set that amount. Let `cu` be the cost of one kWh bought short and `co` the cost of one kWh bought and not used. Let `F` be the distribution of demand. Differentiating the expected cost with respect to the purchase `q` gives `co F(q) - cu (1 - F(q))`, which is zero where `F(q) = cu / (cu + co)`, the smallest expected cost.

That level has a name. The critical fractile is the share of demand outcomes that the best stock level should cover: the cost of one unit too few, divided by that cost plus the cost of one unit too many. It comes from the newsvendor model of ordering. Here the stock is the power bought for one hour, and the fractile is `cu / (cu + co)`. The [HKUST IEEM 101 notes on the newsvendor model](https://ieda.ust.hk/dfaculty/ajay/courses/ieem101/lecs/inventory/newsvendor-proof.pdf) give the same proof, writing the cost of excess as `c0`. This chapter writes it `co`. The purchase is therefore the quantile at level `tau = cu / (cu + co)`.

With the illustrative costs from [Why one number is not enough](#why-one-number-is-not-enough), `tau` is {{out:buy-ahead-level-by-cost:critical fractile}}. The rule says to buy the quantile of the demand at that level, for each hour.

Quantile loss, also called pinball loss, is a score for a forecast of a quantile, such as the level that demand stays under 90% of the time. It charges each unit of a miss at the quantile's level when the actual value is above the forecast (0.9 in that case) and at one minus the level when it is below (0.1), then averages over the forecasts. Lower is better. For one hour here, it is `tau * (y - q)` when the reading `y` is at or above the purchase `q`, and `(1 - tau) * (q - y)` when it is below. The quantile at level `tau` is the purchase that minimises it, as [Gneiting and Raftery (2007)](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf) show. The quantile loss is not a cost in kWh or in money. It is the rule that the quantile minimises, and it has the same shape as the supplier's cost. Multiplying it by `cu + co` gives the cost exactly, which the example prints beside the mean cost.

Does buying at the critical fractile cost less than buying at the median or higher, on days the bands never saw? Below, the purchase is set for each hour from these costs, and the scored days answer the question. The level 0.95 is not offered, as [Measure coverage on held-out days](#measure-coverage-on-held-out-days) explains.

[Example: buy-ahead-level-by-cost](../examples/buy-ahead-level-by-cost.py)

The identity holds: multiplied by the sum of the two costs, the quantile loss at the critical fractile is {{out:buy-ahead-level-by-cost:quantile loss at critical fractile, times both costs}}, the same as the mean cost at that level, {{out:buy-ahead-level-by-cost:mean cost at 0.75}}. The rule is correct as arithmetic.

| Level | Mean cost | Hours short |
| --- | --- | --- |
| 0.50 | {{out:buy-ahead-level-by-cost:mean cost at 0.50}} | {{out:buy-ahead-level-by-cost:hours short at 0.50}} |
| {{out:buy-ahead-level-by-cost:critical fractile}}, the critical fractile | {{out:buy-ahead-level-by-cost:mean cost at 0.75}} | {{out:buy-ahead-level-by-cost:hours short at 0.75}} |
| 0.90 | {{out:buy-ahead-level-by-cost:mean cost at 0.90}} | {{out:buy-ahead-level-by-cost:hours short at 0.90}} |

The result on the scored days is less comfortable. The rule chose the critical fractile, and on these three days 0.90 cost less, at {{out:buy-ahead-level-by-cost:mean cost at 0.90}} against {{out:buy-ahead-level-by-cost:mean cost at 0.75}}. At the critical fractile the purchase was short in {{out:buy-ahead-level-by-cost:hours short at 0.75}} of the hours, where a calibrated level would fall short in one hour in four. That is the coverage shortfall from [Measure coverage on held-out days](#measure-coverage-on-held-out-days) seen as money. We do not move the level to 0.90. The three scored days are the test, and a level chosen because it wins on them has been chosen on the test. The honest reading is that the bands were too narrow here, so the purchase was too low, and that the level is right only when the bands are.

Should the purchase follow the clients' bounds instead? Summing each client's bound at the critical fractile gives a bound of {{out:buy-ahead-level-by-cost:mean hourly total bound from the sum of client bounds}} kWh an hour, against {{out:buy-ahead-level-by-cost:mean hourly total bound from the total}} from the total's own residuals. Summed quantiles equal the total's quantile when the errors move together perfectly. For an upper quantile, with errors that partly cancel, the sum usually sits above it, as it does here.

On the scored days the summed bound did better, with hours short at {{out:buy-ahead-level-by-cost:hours short at critical fractile, sum of client bounds}} against {{out:buy-ahead-level-by-cost:hours short at 0.75}}, and a mean cost of {{out:buy-ahead-level-by-cost:mean cost at critical fractile, sum of client bounds}} against {{out:buy-ahead-level-by-cost:mean cost at 0.75}}. That advantage comes from its higher level, not from a better calibration, and the scored days cannot show that it holds in general. We keep the total's own bound, because the purchase is made against the total's residuals, and we do not switch to the bound that did better here.

**Working rule:** Set the buy level from the two costs, as `tau = cu / (cu + co)`, fix it before you score the days, and calibrate the total's bands on the total's own residuals. Show the realised cost at other levels as a check, but never move the level to whichever one would have won on the days you score.

## What goes wrong in production {#what-goes-wrong-ch8}

- **The calibration season is not the scored season.** Holidays are kept out of the calibration, which keeps the test honest, but the total's errors vary from one window to another, and they can be larger in the scored days than in the calibration windows. A band calibrated in a calm period misses a harder one. Notice it by comparing coverage with the nominal level every day and watching the running average. A coverage that falls below its label for a week is the sign, and the errors of that week are the first place to look.
- **Pooled bands hide clients.** Bands pooled in kWh are set by the largest clients. With unscaled residuals, the largest client's bands cover {{out:conformal-earlier-windows:largest client coverage at 80, unscaled residuals}} of its hours at 80. With scaled residuals the lowest client coverage at 80 is {{out:conformal-earlier-windows:lowest client coverage at 80}}, so even the scaled pool hides a client that misses. Read coverage per client, not only the pooled figure.
- **Three days say little.** A coverage figure from three scored days can look like a finding, but it is three observations of the day-level error. Use the coverage over many windows, and treat a short run as a reason to look, not as a result.
- **Dependence breaks the simple guarantee.** Hourly load is autocorrelated, and the calibration residuals of neighbouring hours are not independent. The bands carry no guarantee from the textbook theorem. Their coverage can drift when the weather or the calendar changes, and only the measured coverage tells you when that happens. A run of days whose errors share a sign is the pattern to watch for, and the running log is where it shows up.
- **The total has few residuals per hour.** A calibration window gives one residual for the total in each hour, so twelve windows give twelve. With signed residuals, the highest coverage twelve residuals allow is {{out:buy-ahead-level-by-cost:highest coverage the total's residuals allow}}, so the total's bands stop at 80, and a level check should come before any band is offered. More calibration windows would give the total a larger sample, but each must be an ordinary day before the scored week.
- **Rolling calibration can use the days you score.** The built-in rule in [Build intervals from residuals](#build-intervals-from-residuals) calibrates each cutoff on the three cutoffs before it. In operation that is fine, because those readings are known. In a test, it makes the scored windows depend on each other. Keep the calibration set fixed and earlier than every scored window.

## Decisions this chapter made {#decisions-ch8}

- **Calibration windows.** Twelve ordinary days, Dec 9 to 20, 2014, before the held-out week. Holidays are excluded, and no calibration hour is scored. The decision windows use twelve days too, Nov 9 to 20, 2014. The length is a choice, not a result: the data do not show that twelve days is the best length.
- **Scale before pooling.** Each client's residuals are divided by its seasonal naive error on the history before the first calibration cutoff, the same scale the book uses for MASE. The decision windows settled it, and the total needs no scale.
- **No finite-sample correction in the bands.** The correction was tested on the decision windows, for the clients and for the total, and it did not improve the interval score. It is used only to read off which levels a set of residuals can support.
- **Signed residuals.** The bands and the purchase quantile use signed residuals, so the lower and upper bounds need not be symmetric. mlforecast's conformal methods use absolute residuals and give symmetric bands. The built-in run in [Build intervals from residuals](#build-intervals-from-residuals) is there for comparison.
- **The purchase is for the total.** The buy level and its quantile are set on the total's residuals. The clients' bands are for reading the forecasts, not for buying.
- **The costs are assumptions.** The costs of {{out:buy-ahead-level-by-cost:cost of a kWh short}} and {{out:buy-ahead-level-by-cost:cost of a kWh unused}} are stated in [Why one number is not enough](#why-one-number-is-not-enough), as judgement, and not measured.
- **The statistical library's interval class.** statsforecast's class is `ConformalIntervals`. Its name differs from mlforecast's `PredictionIntervals`, and this chapter uses each name for its own library.
- **A third example.** The purchase decision needed its own measurement, so `buy-ahead-level-by-cost` was added, along with `conformal-decision-windows`, which makes the design choices on windows the held-out evaluation does not use.
- **Holiday coverage is not claimed.** Dec 25, 2014 is in the held-out week, but it is outside both the calibration and the scored windows. The book reports nothing about how the bands cover the holiday itself.
- **Bands before levels.** A purchase level is only as good as the band under it, and a band only as good as the windows that set it.
