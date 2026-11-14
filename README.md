# FAA Forecast 02

This Python 3.13 entry forecasts five quantiles for each market and each
of the next 240 minutes. It uses the standard library and runs offline.

Each fit uses at most the latest 120 price observations, including the
checkpoint price. Leads with no complete historical move use the
last-price-centered distribution and recent down/up scales.

The last observed price anchors the forecast. Historical price changes are
sampled at 11 lead times, with greater weight given to recent pairs and to
pairs whose starting price had a similar run of unchanged minutes. The grid
doesn't report the time of the underlying quote, so this run length is a
proxy. Recent 15-minute price changes determine different scales for the
upper and lower quantiles. The model discounts overlapping samples when
estimating how much weight to give the empirical quantiles. With little
evidence, it shrinks toward a distribution centered at the last price.
The forecast interpolates between lead times before clipping to [0, 1].

```sh
MAKEFUN_INPUT_DIR=/path/to/kit/input \
MAKEFUN_OUTPUT_DIR=/path/to/output \
python3.13 main.py
```
