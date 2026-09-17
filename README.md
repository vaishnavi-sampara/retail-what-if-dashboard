# Retail Demand & Inventory Scenario Simulator

An interactive what-if dashboard for demand forecasting, promotion planning,
and inventory optimization, built on causal inference, Bayesian forecasting,
and Newsvendor inventory models.

## Live Demo
[View the deployed dashboard here](https://vaishnavi-sampara-retail-what-if-dashboard-app-hpqhil.streamlit.app/)

## Features
- Interactive scenario simulation (promotion intensity, weather severity, holiday weeks)
- Region and demand-segment-specific projections
- (s, S) inventory policy recommendations based on Newsvendor optimization
- Forecast accuracy diagnostics by demand cluster

## Methodology Note: Promotion Lift Estimation

The promotion effect used in this dashboard's scenario engine was derived
through a multi-step validation process, not a single assumed figure:

1. **Population-level validation.** A Difference-in-Differences (DiD)
   model, controlling for city and day-of-week fixed effects
   (`sale_amount ~ treated + post + treated:post + C(city_id) + C(dow)`),
   produced a validated estimate of **21.7% lift** (95% CI: 19.8%-23.5%,
   p < 0.001).

2. **Segment-level validation.** A second DiD model added a three-way
   interaction with demand segment (`treated * post * C(demand_segment)`,
   with the same city/day-of-week controls) to test whether the promo
   effect differs by store demand tier:
   - **High-demand segment: 14.8%** (p < 0.001)
   - **Medium-demand segment: 29.7%** (p < 0.001)
   - **Low-demand segment:** the interaction term was **not statistically
     significant** (p = 0.457, 95% CI crossing zero) — meaning this
     segment's effect could not be reliably distinguished from the High
     segment. Rather than report a noisy, unreliable estimate, the
     population-level 21.7% is used for this segment.

3. **A reference-category correction.** The segmented model's diagnostic
   print statement initially mislabeled which segment was the regression's
   omitted/reference category. Coefficients were manually re-verified
   against the model's summary table to confirm correct segment-to-
   coefficient mapping before use.

Weather and holiday effect sizes in this dashboard remain **illustrative
estimates** for directional intuition — no equivalent causal validation
was performed for these factors, and this is stated explicitly in the
dashboard's own UI.

## Tech Stack
Python, Streamlit, Pandas, NumPy, Altair, statsmodels

## reference_data/
Supporting analysis outputs not directly used by the live dashboard, kept
for transparency: store-level demand cluster assignments
(`store_clusters.csv`) and Bayesian forecast diagnostics
(`city_daily_bayes_forecast_ci.csv`, `city_daily_forecasts_test_window.csv`).

![Screenshot of dasboard 1](image.png)
![screenshot of dasboard 2](image-1.png)
![screenshot of dasboard 3](image-2.png)