---
chapter_id: compare-prophet-and-a-foundation-model
---

# Compare Prophet and a foundation model

Once you finish this chapter, you can fit Prophet on the book's three standard cutoffs, load a recorded foundation model (Chronos-2) and a recorded neural model (NHITS), and score all of them on one MASE scale against the same readings.

Readers meet Prophet and neural forecasting models outside this book, each with its own claims. This chapter asks what each of them does on the supplier's clients, on the standard cutoffs, Dec 29 to 31, 2014. The supplier needs something narrower from any model: a day-ahead forecast for each client, and a range it can buy against. [Chapter 8](#calibrate-on-earlier-windows) calibrated such ranges on earlier windows. The ranges here are not calibrated that way, so this chapter checks their coverage and does not fix it. Every model is scored against seasonal naive from [Chapter 2](#three-baselines-to-beat) and the global model from [Chapter 6](#one-model-for-many-clients), on the same hours and one MASE scale. Two of the models are recorded rather than run.

## Where Prophet fits {#where-prophet-fits}

Prophet is the first model a reader tries beyond the baselines, so we test it first, and its assumptions decide where it can help.

Prophet is an open-source forecasting library from Meta that models a series as a trend plus seasonal patterns, holiday effects and error. It's made for business data with strong seasons, and for analysts who want to adjust a forecast by hand. The seasonal patterns are Fourier terms. The authors describe it as a modular regression model whose parameters an analyst can read and adjust ([Taylor and Letham (2018)](https://doi.org/10.7287/peerj.preprints.3190v2)).

A maximum a posteriori estimate is the single most probable set of a model's parameter values, given the data and prior beliefs about them. It's found by optimisation, so it gives one answer, not the spread of plausible ones that sampling would. That is how Prophet fits by default. The code of version {{version:prophet}} sets that default in its optimisation call (`models.py`, lines 172 and 179), and its `mcmc_samples` argument defaults to 0 (`forecaster.py`, line 146). Both are in the [Prophet source distribution for the pinned version](https://files.pythonhosted.org/packages/e7/70/a790b86bd45006e245885f7cde620660d114ea3bef4086e9343a95288afe/prophet-1.6.0.tar.gz). Each client gets its own fit, so Prophet does not learn from the other clients.

Prophet does several things well. It needs no interpolation of missing observations: the code drops rows whose `y` is missing before the fit (`forecaster.py`, line 1425). The clock-change hours are missing in the history by [the rule in Chapter 3](#mark-clock-change-hours-as-missing), so Prophet leaves them out without any extra code.

It also takes holidays as an input. A holiday table is a list of named holidays with their dates, past and future, given to a forecasting model such as Prophet. The model estimates how far each named holiday moves the series from its usual pattern and applies that to future dates. The table this chapter tests holds the Portuguese national holidays for 2013 and 2014, all under one name, so Prophet fits one effect for them all. The authors report that, on their own series with default settings, Prophet had lower error than auto.arima, ETS, seasonal naive and TBATS ([Taylor and Letham (2018)](https://doi.org/10.7287/peerj.preprints.3190v2)). That result rests on their data, so we cite it as the authors' result and do not use it as evidence about this case.

Several defaults get in the way here. Yearly seasonality turns on only with at least 730 days of history (`forecaster.py`, line 1244), so it stays off with eight weeks. The default interval is 80%, not 95% (`forecaster.py`, line 147). It covers trend uncertainty and observation noise, not the seasonal pattern, unless the model is fitted with full sampling ([Prophet documentation](https://meta.github.io/prophet/docs/uncertainty_intervals.html)). Its coverage therefore makes a narrower claim than the word "interval" suggests. Prophet also assumes that the future trend changes as often, and by as much, as it did in the history ([Prophet documentation](https://meta.github.io/prophet/docs/uncertainty_intervals.html)). With eight weeks of history there is little to learn trend changes from, so in our reading that assumption carries most of the forecast.

**Working rule:** Use Prophet per client when a reader needs its trend and seasonal settings as parameters they can read, and when its scored forecasts beat seasonal naive on the decision windows you chose before scoring. Set its interval width in code, and read its default 80% interval as an 80% interval, never as a 95% range. Check its coverage against the level it claims.

## Run Prophet on the same cutoffs {#run-prophet-on-the-same-cutoffs}

The last section named Prophet's assumptions. This one fixes its settings and runs it on the same hours as every other model.

The comparison uses the three standard cutoffs, at 00:00 on Dec 29, Dec 30 and Dec 31, 2014. These are the windows [Chapters 4 to 8](#meet-the-late-starters) score. Each window's history is the 1,344 hours, eight weeks, before its cutoff, with the start rule applied, so a late starter's history begins at its first reading. Prophet is fitted once for each client and cutoff, which makes 90 fits.

We chose the holiday table on decision windows, not on the standard cutoffs. The ordinary decision windows hold no holiday in their scored hours, so they cannot test a holiday table at all, while the holiday decision windows can. So the choice uses both kinds. A run with the table and one without it shows what the table does on those windows for `SUBSET8`: the [four ordinary days](#choose-on-decision-windows) and seven holidays, Apr 18, Apr 20, Apr 25, May 1, Jun 10, Aug 15 and Dec 8, 2014. All of them come before the held-out week, and none has Christmas Day in its history.

[Example: prophet-holiday-decision](../examples/prophet-holiday-decision.py)

On the decision windows the table makes Prophet worse. Over the eleven of them, its mean per-client MASE is {{out:prophet-holiday-decision:mean MASE WithHolidays}} with the table and {{out:prophet-holiday-decision:mean MASE NoHolidays}} without it, against {{out:prophet-holiday-decision:mean MASE SeasonalNaive}} for seasonal naive.

A setting is kept only if it lowers the decision-window MASE, and a tie keeps the simpler model. The example's verdict on keeping the table is {{out:prophet-holiday-decision:holiday table kept}}, so the table stays off.

The holiday windows hold {{out:prophet-holiday-decision:holiday hours in the decision windows}} client-hours of holiday, and they are the only place the table can change a forecast. {{out:prophet-holiday-decision:hours where the forecasts differ}} of the {{out:prophet-holiday-decision:scored hours}} scored hours differ between the two variants.

The standard cutoffs tell a different story, which we report without using it to choose. Their histories include Christmas Day, and the holiday windows' histories do not. That is a likely reason for the gap, but we did not test which holiday causes it. With the table on, Prophet's mean per-client MASE on the standard cutoffs would be {{out:prophet-thirty-clients-backtest:mean MASE Prophet with holidays, not chosen}}, against {{out:prophet-thirty-clients-backtest:mean MASE Prophet}} with it off. A team that wants the table should test it on its own decision windows before it scores anything.

Daily and weekly seasonality are on, and yearly is off. These are the choices Prophet makes for itself on eight weeks of hourly data: yearly needs at least 730 days, weekly at least two weeks, and daily at least two days of sub-daily data (`forecaster.py`, lines 1244, 1299 and 1313). We set them explicitly and did not tune them. The interval is 95%, set in code and printed as `Prophet interval level`, so coverage sits beside the recordings' 95% ranges. Prophet draws its interval samples from numpy's global generator, so the code sets the seed (`SEED`) before each predict. The fit itself is deterministic.

Every model is scored on [the book's one MASE scale](#take-the-mase-scale-from-history): the seasonal naive error in sample, over every reading before Dec 29, 2014, with the clock-change hours masked. A [MASE](#scale-errors-with-mase) below 1 means the model's error on the scored hours is smaller than seasonal naive's in-sample error. Each client has its own scale, so a large client does not outweigh a small one. The next run fits Prophet for all thirty clients and scores it beside seasonal naive and the global model on this scale, which is the comparison every later result in the chapter uses.

[Example: prophet-thirty-clients-backtest](../examples/prophet-thirty-clients-backtest.py)

On these cutoffs Prophet has a higher mean per-client MASE than seasonal naive: {{out:prophet-thirty-clients-backtest:mean MASE Prophet}} over the thirty clients, against {{out:prophet-thirty-clients-backtest:mean MASE SeasonalNaive}} for seasonal naive and {{out:prophet-thirty-clients-backtest:mean MASE Global}} for the global model.

The loss is on most clients too, not only on average: Prophet beats seasonal naive on only {{out:prophet-thirty-clients-backtest:clients where Prophet beats seasonal naive}} of the thirty clients, and the global model on {{out:prophet-thirty-clients-backtest:clients where Prophet beats the global model}}.

Pooled over every scored hour, Prophet's RMSE is {{out:prophet-thirty-clients-backtest:RMSE Prophet}} kWh, against {{out:prophet-thirty-clients-backtest:RMSE SeasonalNaive}} for seasonal naive, so it makes fewer very large misses. It loses to seasonal naive on MAE and MASE, and to the global model on every measure. Its 95% interval covers {{out:prophet-thirty-clients-backtest:coverage 95 Prophet}} of the readings, and its interval score is {{out:prophet-thirty-clients-backtest:interval score 95 Prophet}}. Coverage below 0.95 means the interval is too narrow for its stated level on these hours.

**Working rule:** Set Prophet's seasonality, holidays and interval width in code before you score it, and choose any of them on decision windows, never on the standard cutoffs. Keep the holiday table only if it lowers the MASE on the holiday decision windows. Compare Prophet with seasonal naive and the global model on the same windows and the same scale, and list the clients it loses. Set the seed before each predict, and check that a second run prints the same lines.

## Load a recorded foundation model's forecasts {#load-a-recorded-foundation-model}

Prophet fits each client from its own eight weeks. A foundation model brings what it learned from other series, and this section shows how the book holds its forecasts.

A foundation model is a large model trained once on broad data, then used for many tasks or datasets without training from scratch. In forecasting, it's trained on many time series and predicts new ones from their recent history. That recent history is its context, and here the model is applied to it with no fitting on that series.

Chronos-2 is a pretrained forecasting model from Amazon. Given a stretch of past values from a time series, it predicts a range of likely next values, as quantiles, with no fitting to that series first. It is an encoder-only transformer ([Ansari et al. (2025)](https://arxiv.org/abs/2510.15821); the earlier Chronos model is described in [Ansari et al. (2024)](https://arxiv.org/abs/2403.07815)). Its weights are published as `amazon/chronos-2` on Hugging Face under the Apache-2.0 licence, not gated ([model card](https://huggingface.co/amazon/chronos-2)).

Its pretraining covers this dataset, which limits how far its score can be read. The Chronos-2 report lists the electricity dataset in its pretraining corpus. Appendix A, Table 6 gives "Electricity", with 370 series in the energy domain ([Ansari et al. (2025)](https://arxiv.org/abs/2510.15821)). Those series match the UCI ElectricityLoadDiagrams20112014 dataset the book reads, and the book's thirty clients are drawn from them. The report notes partial overlap with some GIFT-Eval training portions. For strictly zero-shot results it points to a variant trained only on synthetic data, in its Section 5.4. We have not run that variant. The report does not show which readings of these clients the model saw, so the scores below are upper bounds, not out-of-sample results.

We do not run Chronos-2 in an example. Its forecasts are recorded: the model ran once, outside the examples, on a CPU, with the revision pinned to `29ec3766d36d6f73f0696f85560a422f50e8498c`, and the examples read the saved output. The recording is dated Nov 10, 2026. Examples must run offline and give the same output every time, and a model call does neither. A downloaded model can change, and a reader's machine may not hold the files at all.

The input for each client and cutoff is the 1,344 hours before the cutoff, with the start rule applied. None of the standard cutoffs needs that step. Their histories begin on Nov 3, 2014 or later, after the autumn clock change, and the three late starters had their first readings before Nov 3, 2014. The manifest counts no missing values in the contexts, so the clock-change handling changes no scored number here. The package builds a mask from missing values and scales around them ([chronos-forecasting source](https://files.pythonhosted.org/packages/79/0e/f205d4a1841e3740045c40e9e8caeff584937eb561831144ca7b93a29d49/chronos_forecasting-2.3.2.tar.gz), `chronos2/model.py`, line 398). The 90 contexts went in one batch, with each series kept separate. Cross-learning, in a pretrained model such as Chronos-2, is forecasting several time series together, so that patterns in one can inform the forecasts of the others. The alternative is to forecast each series from its own history alone. Cross-learning is off by default, and the recording does not turn it on (`chronos2/pipeline.py`, line 833). So the Dec 30 context does not inform the Dec 29 forecast.

The output is, for each client, cutoff and hour, five quantiles for the next 24 hours: 0.025, 0.1, 0.5, 0.9 and 0.975. That is {{out:recorded-chronos2-check:rows}} rows in all. The manifest lists the SHA-256 of the output and of `inputs.csv.gz`, which keeps the exact context each window was given, along with the package versions and the machine, described only as a 4-vCPU Linux container with no GPU.

Not every requested quantile is trained. The package is trained on 21 levels, from 0.01 to 0.99 ([Ansari et al. (2025)](https://arxiv.org/abs/2510.15821)). The levels 0.1, 0.5 and 0.9 are among them, so they are read directly. The levels 0.025 and 0.975 are not, so the package interpolates each one linearly between the two nearest trained levels: 0.01 and 0.05 for the lower, and 0.95 and 0.99 for the upper. The code is `interpolate_quantiles` in `chronos/utils.py`, called from `predict_quantiles` in `chronos2/pipeline.py` ([chronos-forecasting source](https://files.pythonhosted.org/packages/79/0e/f205d4a1841e3740045c40e9e8caeff584937eb561831144ca7b93a29d49/chronos_forecasting-2.3.2.tar.gz)). The manifest names the interpolated levels, and a 95% range built from them is partly the package's interpolation.

Before any score reads the recording, run the check. It hashes each output and compares it with `manifest.json`, counts the rows, clients and cutoffs in the forecast file, and looks for quantiles that run out of order.

[Example: recorded-chronos2-check](../examples/recorded-chronos2-check.py)

The recording is intact: {{out:recorded-chronos2-check:hash mismatches}} of its {{out:recorded-chronos2-check:outputs checked}} outputs fail their hashes, and {{out:recorded-chronos2-check:rows with quantiles out of order}} rows have quantiles out of order. The check verifies the output files, not the prompt hash, which covers the input and the configuration.

The licence decides which weights the book can run or record: this book uses only Apache-2.0 or MIT weights. Chronos-2's weights and the `chronos-forecasting` package are Apache-2.0 ([model card](https://huggingface.co/amazon/chronos-2); [package metadata](https://pypi.org/pypi/chronos-forecasting/2.3.2/json)). Two other families were considered and are not used. The TimesFM 3.0 weights carry a non-commercial licence, which allows non-commercial and non-production use only ([TimesFM 3.0 licence](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE)). TimesFM 2.5 is Apache-2.0 ([TimesFM 2.5 card](https://huggingface.co/google/timesfm-2.5-200m-pytorch)), so the licence depends on the version named. The Moirai R-series checkpoints are tagged CC-BY-NC-4.0, which is also non-commercial ([Moirai 2.0 card](https://huggingface.co/Salesforce/moirai-2.0-R-small)).

A later edition can run Chronos-2 live once its weights and package fit the release service's limits. Until then the recording stands in for the live run.

**Working rule:** Record a foundation model only with its script, its pinned revision, its package versions and a manifest that hashes every output. Read the recorded outputs in every example, and check the hashes before any score reads them. Check the licence of the weights, not only the licence of the package, and name the model version in any licence sentence.

## Score the recordings on the same cutoffs {#score-the-recording-on-the-same-cutoffs}

The recordings mean something only when they are scored on the same hours as Prophet and the baselines.

A forecast with five quantiles can be scored in two ways. The median, the 0.5 quantile, is a point forecast, scored with MASE on the book's scale. The 0.1 and 0.9 quantiles form an 80% range, and the 0.025 and 0.975 quantiles form a 95% range. Each range is scored by [coverage](#why-one-number-is-not-enough), the share of readings inside it, and by the [interval score](#calibrate-on-earlier-windows), which adds the width to a penalty for each reading outside it. The penalty is 2 divided by the nominal miss rate, 0.05 for a 95% range, times the distance outside. [Chapter 8](#calibrate-on-earlier-windows) defines the interval score with its source. Each quantile is also scored by its [quantile loss](#choose-the-level-from-the-cost-of-error), which charges tau for each kWh a reading falls above the quantile and one minus tau for each kWh below it ([Chapter 8](#choose-the-level-from-the-cost-of-error)).

Two examples score the recordings, one for each model, on the same thirty clients, cutoffs and MASE scale as [the Prophet run](#run-prophet-on-the-same-cutoffs). Each rebuilds the global model and seasonal naive instead of copying them from [Chapter 6](#score-thirty-clients-on-the-same-cutoffs), so every model goes through one scoring path.

[Example: recorded-chronos2-score](../examples/recorded-chronos2-score.py)

[Example: recorded-nhits-score](../examples/recorded-nhits-score.py)

| Model | Mean MASE, ALL30 | Mean MASE, SUBSET8 | MAE, ALL30 (kWh) |
| --- | --- | --- | --- |
| Seasonal naive | {{out:recorded-chronos2-score:mean MASE SeasonalNaive}} | {{out:recorded-chronos2-score:mean MASE SeasonalNaive SUBSET8}} | {{out:recorded-chronos2-score:MAE SeasonalNaive}} |
| Global model (Chapter 6) | {{out:recorded-chronos2-score:mean MASE Global}} | {{out:recorded-chronos2-score:mean MASE Global SUBSET8}} | {{out:recorded-chronos2-score:MAE Global}} |
| Chronos-2, median | {{out:recorded-chronos2-score:mean MASE Chronos}} | {{out:recorded-chronos2-score:mean MASE Chronos SUBSET8}} | {{out:recorded-chronos2-score:MAE Chronos}} |
| NHITS, median | {{out:recorded-nhits-score:mean MASE NHITS}} | {{out:recorded-nhits-score:mean MASE NHITS SUBSET8}} | {{out:recorded-nhits-score:MAE NHITS}} |
| Prophet, point forecast | {{out:prophet-thirty-clients-backtest:mean MASE Prophet}} | {{out:prophet-thirty-clients-backtest:mean MASE Prophet SUBSET8}} | {{out:prophet-thirty-clients-backtest:MAE Prophet}} |

Chronos-2 has the lowest mean per-client MASE of the five models on both sets of clients: {{out:recorded-chronos2-score:mean MASE Chronos}} over the thirty clients and {{out:recorded-chronos2-score:mean MASE Chronos SUBSET8}} on `SUBSET8`. It beats seasonal naive on {{out:recorded-chronos2-score:clients where Chronos beats seasonal naive}} of the thirty clients. The global model from [Chapter 6](#score-thirty-clients-on-the-same-cutoffs) is second on both sets. [Chapter 4's fixed seasonal ARIMA](#fit-a-fixed-seasonal-arima), on the same eight clients, cutoffs and scale, scores {{out:arima-subset-backtest:MASE ARIMA}} on `SUBSET8`, between the global model and seasonal naive.

NHITS is third on the thirty clients and fourth on `SUBSET8`, where it is narrowly behind seasonal naive, {{out:recorded-nhits-score:mean MASE NHITS SUBSET8}} against {{out:recorded-chronos2-score:mean MASE SeasonalNaive SUBSET8}}. Prophet has the highest mean on both sets.

A ranking on thirty clients can only separate gaps above a certain size, and the idea of a board's resolution, the smallest gap it can tell apart from chance, comes from a 2026 workshop preprint by Sikder and Pillutla, ["What a Forecasting Leaderboard Can Establish"](https://arxiv.org/abs/2611.31619). The test that follows is the book's own computation on these thirty clients. It takes each client's Chronos-2 MASE minus its MASE under the other model, and flips the signs of the thirty differences in every combination, more than a billion of them, which gives an exact p-value for the mean difference without assuming how the differences are spread. It also prints the smallest mean difference the test would detect at 80% power and a 5% two-sided level, taken from a normal approximation around the exact test's critical value.

[Example: chronos2-paired-mase-test](../examples/chronos2-paired-mase-test.py)

The thirty clients separate Chronos-2 from seasonal naive with room to spare, but from the global model only narrowly. Chronos-2's mean MASE is {{out:chronos2-paired-mase-test:mean MASE difference Chronos minus Global}} against the global model, with a p-value of {{out:chronos2-paired-mase-test:sign-flip p-value Chronos vs Global}}, and the smallest gap this test detects reliably is {{out:chronos2-paired-mase-test:smallest detectable mean difference Chronos vs Global}}, so a lead much smaller than this one would not show on these clients. Against seasonal naive, the gap in the table is well past the {{out:chronos2-paired-mase-test:smallest detectable mean difference Chronos vs SeasonalNaive}} that test can resolve.

One 2026 study, by [Bonkoungou et al.](https://arxiv.org/abs/2612.16959) (an arXiv preprint of a paper accepted at AAAI-27, with open code), scored foundation models on yearly crop-yield series and found that a pretrained tabular model on lag features matched them. On that evidence, a narrow lead over a boosted-tree baseline, which is what the global model is, may reflect pretrained priors in general rather than the time-series architecture. This book has not run a tabular foundation model, and the study's data and horizon differ from this chapter's hourly demand, so read it as a caution from one study and not as a result on these clients.

The lead needs its caveat. Chronos-2's pretraining corpus includes this dataset ([the recording section](#load-a-recorded-foundation-model)), so these readings may have been part of its training, and its score here is an upper bound on what to expect on readings it has not seen. NHITS has no such advantage, because each of its cutoffs was trained only on that cutoff's own context. NHITS trails Chronos-2 on the same hours, but the two are not on equal footing, and this chapter does not rank them on this comparison.

The median is also a check on the quantile arithmetic. The pinball loss at 0.5 is half the absolute error, so the median's loss should be half its MAE. For Chronos-2 the loss at 0.5 is {{out:recorded-chronos2-score:quantile loss 0.5 Chronos}}, against the MAE of {{out:recorded-chronos2-score:MAE Chronos}} kWh divided by two. For NHITS the loss at 0.5 is {{out:recorded-nhits-score:quantile loss 0.5 NHITS}}, against half its MAE of {{out:recorded-nhits-score:MAE NHITS}} kWh.

Chronos-2's 95% range covers {{out:recorded-chronos2-score:coverage 95 Chronos}} of the readings, close to its level, and its 80% range covers {{out:recorded-chronos2-score:coverage 80 Chronos}}, a little under its level of 0.80. The Chronos-2 95% range is partly interpolated, so its score is for the model and the package together.

![The lead client's actual load stays inside the shaded 95% range on almost every hour](../examples/figures/chronos-ranges.svg "The lead client's load, its Chronos-2 median and ranges")

[Example: figure-chronos-ranges](../examples/figure-chronos-ranges.py)

{{fig:chronos-ranges}} shows the lead client's actual load staying inside the shaded 95% range on almost every hour: {{out:figure-chronos-ranges:readings inside the 95% range}} of its {{out:figure-chronos-ranges:hours scored}} scored hours. The 80% range holds {{out:figure-chronos-ranges:readings inside the 80% range}}, and the dashed median is {{out:figure-chronos-ranges:MAE, lead Chronos median, kWh}} kWh from the load on average.

The lead client is one client, and its ranges cover more than the thirty clients' do: {{out:figure-chronos-ranges:coverage 80, lead Chronos}} at 80% against {{out:recorded-chronos2-score:coverage 80 Chronos}}, and {{out:figure-chronos-ranges:coverage 95, lead Chronos}} at 95% against {{out:recorded-chronos2-score:coverage 95 Chronos}}.

Prophet's 95% range has an interval score a little lower than Chronos-2's, {{out:prophet-thirty-clients-backtest:interval score 95 Prophet}} against {{out:recorded-chronos2-score:interval score 95 Chronos}}, but its coverage of {{out:prophet-thirty-clients-backtest:coverage 95 Prophet}} sits further from its level.

NHITS's ranges are too narrow for their levels on these hours: its 80% range covers {{out:recorded-nhits-score:coverage 80 NHITS}} of the readings, and its 95% range covers {{out:recorded-nhits-score:coverage 95 NHITS}}.

Its 95% interval score is the highest of the three 95% ranges, and its quantiles are trained directly, so no range is interpolated. The recording does not put its quantiles in order, though. The check counts {{out:recorded-nhits-check:rows with quantiles out of order}} rows with an adjacent pair out of order, by at most {{out:recorded-nhits-check:largest quantile crossing, kWh}} kWh, and {{out:recorded-nhits-check:inverted 80 or 95 ranges}} inverted 80% or 95% ranges. The scores use the values as recorded.

Three limits apply. These are three cutoffs in one week of one dataset, so the results are not a general claim about any model. Neither range was calibrated on the calibration windows that [Chapter 8](#calibrate-on-earlier-windows) used, so the coverage here is a check, not a calibration. The comparison makes no choice, because decisions in this book are made on decision windows, and the recordings have no forecasts there, so nothing is picked with these scores.

**Working rule:** Score a recorded forecast on the same windows, the same scale and the same readings as every other model, and name any interpolated quantile wherever its range is reported. Before you read a lead, check what the model was trained on, because a model that saw the scored readings cannot show skill on them. Do not choose a model or a setting on these windows. A recorded forecast with no forecasts on the decision windows cannot be chosen for production until it has them.

## Why the neural model is recorded {#why-this-edition-has-no-neural-model}

This edition runs no neural model. Its two neural forecasts are recorded, and the reason is the cost of the runtime, not a verdict on neural models.

NHITS is a neural network for forecasting time series, designed for long horizons. It looks at the past at several time scales, from slow trends to fast swings, makes a partial forecast at each, and adds them up. [Challu and co-authors (2022)](https://arxiv.org/abs/2201.12886) describe the design. The version here is from the neuralforecast library, which packages neural forecasters for panels of series. The library is Apache-2.0 ([neuralforecast metadata](https://pypi.org/pypi/neuralforecast/3.3.0/json)). We record NHITS the way Chronos-2 is recorded, with its own script, pinned version and manifest, and score it beside Chronos-2 on the same contexts, cutoffs, scale and metrics. Its recording trains once for each cutoff on the same thirty 1,344-hour contexts that Chronos-2 was given. The input window is 168 hours, one week, and the horizon is 24 hours. The five levels are trained directly under the MQLoss loss, with one output for each level. The scaler is neuralforecast's standard scaler, the seed is fixed, and the run is on a CPU. Each cutoff's model sees only that cutoff's context, so no reading after the cutoff reaches it. The weights are not shipped.

NHITS gets the same check, against the hashes in its own manifest.

[Example: recorded-nhits-check](../examples/recorded-nhits-check.py)

The NHITS files match their manifest, and none of its levels is interpolated, because each one is trained directly.

Two costs keep NHITS out of the examples. Its library brings torch, ray and pytorch-lightning, which take the examples' environment from 687 MB to 1.7 GB, and a CPU training run takes longer than an example should on the release service's 2 vCPU and 4 GiB of memory. No version conflict is involved. The NHITS requirements file, `recordings/requirements-nhits.txt`, installs neuralforecast with the same pandas version the examples pin ({{version:pandas}}).

Chronos-2 has its own stack. Its requirements file, `recordings/requirements.txt`, installs `chronos-forecasting` with transformers and torch, and it pins pandas 3 for the recording. The package does not need pandas 3. Its metadata accepts pandas from 2.0 up to, but not including, 4 ([chronos-forecasting source](https://files.pythonhosted.org/packages/79/0e/f205d4a1841e3740045c40e9e8caeff584937eb561831144ca7b93a29d49/chronos_forecasting-2.3.2.tar.gz), `pyproject.toml`). The examples never import either package. They read the saved outputs.

NHITS can run live in a later edition, given a runtime that fits the release service's limits or one of its own. Either way the windows, the scale and the scoring in this chapter stay the same, so a later model is scored beside the others on the same hours.

**Working rule:** Keep a model out of the examples' runtime when its dependencies would break the runtime budget, and record it instead, with its pins in a separate requirements file. Before you add a dependency, install it in a clean environment and measure what it adds in size and in packages. A resolve that moves a pinned package is a reason to record the model, not a reason to change the pin.

## What goes wrong in production {#what-goes-wrong-ch9}

Prophet's holiday table covers 2013 and 2014 only. The book's runs leave it off, because the holiday decision windows gave no reason to turn it on, but the standard cutoffs show that it moves the result. A forecast made in 2015 with the table unchanged gets no holiday effect on later holidays, and the run reports nothing wrong. A team that turns the table on must extend it to the forecast's years. Holidays are known in advance, so the fix is to extend the table. Count the holiday hours in each window as well. A window that contains a holiday should show a count above zero, and a count of zero where a holiday falls is the sign to look for.

Interval width fails differently: a Prophet interval left at its default of 80% gets read as a 95% range by a reader who sees only the word "interval" in a report. The coverage line is the check. Printed beside its level, a coverage near 0.8 is correct for an 80% interval and a failure for a 95% one. Print the level with the coverage every time.

A recorded forecast goes stale in a different way. The recording covers three cutoffs. A day-ahead forecast in production needs one cutoff every day, and the release service does not run the model. Covering another cutoff means running the model, saving its output and hashing it, which is work outside the examples. The sign that the recording is out of date is a window with no rows in the file, which the check's window count shows.

A later model revision changes every number that depends on the recording, even when the code does not change. Treat the revision as an update trigger. Record it, score it on the same windows as the old one, and compare the two before the replacement recording is used. A package that changes its interpolation between versions changes the 95% range without touching the median, so the manifest's list of interpolated levels should be compared as well.

A recorded forecast can also break the order of its own quantiles. The NHITS recording does in {{out:recorded-nhits-check:rows with quantiles out of order}} of its {{out:recorded-nhits-check:rows}} rows, by at most {{out:recorded-nhits-check:largest quantile crossing, kWh}} kWh. A range built from a crossed pair would be read as inverted. The check counts the crossings, and a consumer should sort or reject such rows before it uses them.

Prophet's trend assumption fails when a client's demand moves to a different level, as it does after a change of contract or the loss of a large load. Prophet expects the trend to change as often as it did in the history, and its default interval does not cover the seasonal pattern. The sign is residuals that keep one sign across successive windows, and a coverage line that falls over them. The fix is a refit on a shorter history for that client, not a wider interval.

**Working rule:** Before any Prophet or recorded forecast is reported, check that the holiday table covers the forecast's years when the table is on, that the interval level is printed beside its coverage, that the recording has a window for every cutoff in use, that its quantiles are in order, and that the model revision matches the one scored. A failed check stops the report, and the report says which check failed.

## Decisions this chapter made {#decisions-ch9}

- **Prophet runs on all thirty clients, not only on `SUBSET8`.** Running all thirty puts Prophet beside the global model on the same clients. The `SUBSET8` means are printed from the same run.
- **Prophet's interval is 95%, set in code and printed.** Its coverage and interval score then sit beside the recordings' 95% ranges. The default of 80% is not used.
- **Prophet's seasonality flags are fixed in code.** Daily and weekly seasonality are on and yearly is off. These are the choices Prophet makes for eight weeks of hourly data, set explicitly.
- **The holiday table is off.** On the holiday decision windows the table raised the mean MASE, so the simpler model was kept. On the standard cutoffs the table would have lowered Prophet's mean MASE, and we report that figure without using it to choose.
- **Chronos-2 and NHITS are recorded, not run.** The examples read the saved outputs, check their hashes, and never call a model, because examples must run offline and give the same output every time.
- **NHITS is recorded for its runtime cost.** Its dependencies would take the examples' runtime from 687 MB to 1.7 GB, past the release service's 2 vCPU and 4 GiB, and a CPU training run takes longer than an example should.
- **Chronos-2's 95% range is scored with its two interpolated quantiles, and the chapter says so.** NHITS's quantiles are trained directly, so none of its ranges is interpolated.
- **The Chronos-2 lead is read as an upper bound.** Its pretraining corpus includes this dataset, so its score here is not out-of-sample.
- **Choices come only from the decision windows.** The recordings have no forecasts there, so this chapter makes no choice with them.
