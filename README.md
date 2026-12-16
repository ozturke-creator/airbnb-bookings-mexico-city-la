# Predictors of Successful Airbnb Bookings: Mexico City and Los Angeles

BU7154 Foundations of Business Analytics, Trinity Business School, Group 21 (December 2026).

This repository contains the code behind our group report. We use the number of guest reviews a listing receives as a proxy for bookings and model it with Negative Binomial regression, to find which host, listing and guest-feedback characteristics are associated with more bookings in Mexico City and Los Angeles.

## Notebooks

Run them in this order. Each notebook reads the outputs of the one before it, except `extra_checks`, which only needs `01_clean`.

| Notebook | What it does | Report output |
|---|---|---|
| `01_clean.ipynb` | Cleans the raw Inside Airbnb listings and reviews files, aggregates reviews to one row per listing, left-joins them to the listings (keeping zero-review listings) and logs row counts at every step | Table 1 |
| `02_features.ipynb` | Scores guest comments with the multilingual XLM-T sentiment model, builds the text features (share of positive comments, average comment length), and produces the descriptive statistics and exploratory figures | Figures 1–4 |
| `04_model_A.ipynb` | Model A (all listings): Poisson vs Negative Binomial comparison, incidence rate ratios with host-clustered standard errors, robustness check | Figure 5 |
| `04_model_B.ipynb` | Model B (reviewed listings): zero-truncated Negative Binomial, incidence rate ratios with host-clustered standard errors, three robustness checks | Figure 6 |
| `05_compare.ipynb` | Combines both models and both cities into one comparison table and two side-by-side figures. Re-fits nothing | Tables 2–3, Figures 7–8 |
| `extra_checks.ipynb` | Descriptive checks: share of monthly (30+ night) rentals by city and host portfolio size, and the share of reviewed listings run by near-Superhosts | Recommendations 1 and 5 |

**Why there is no `03`:** our original plan had a separate `03_eda` notebook for exploratory analysis. That work ended up inside `02_features`, so the number was left unused rather than renaming the later notebooks.

`04_model_A` and `04_model_B` run once per city. Set `CITY = "mexico_city"` or `CITY = "los_angeles"` in the first code cell. Run both for both cities before `05_compare`.

## Data

The data is not included in this repository because of its size (about 600 MB). It comes from [Inside Airbnb](https://insideairbnb.com/get-the-data/) under a CC BY 4.0 licence:

- **Mexico City:** detailed `listings.csv` and `reviews.csv.gz`, snapshot of 26 September 2026
- **Los Angeles:** detailed `listings.csv` and `reviews.csv.gz`, snapshot of 16 September 2026
- **Downloaded:** 1 December 2026

Inside Airbnb only keeps recent snapshots online, so these exact files may no longer be available. Newer snapshots will run through the same code but give slightly different numbers.

## Folder layout

The notebooks were run in Google Colab with this folder in Google Drive. Set `PROJECT_DIR` in the first code cell of each notebook to wherever the folder lives.

```
airbnb-project/
├── data/
│   ├── raw/          mc_listings.csv, mc_reviews.csv.gz, la_listings.csv, la_reviews.csv.gz
│   ├── clean/        written by 01_clean
│   └── features/     written by 02_features
└── outputs/
    ├── tables/       written by 02_features and 05_compare
    ├── models/       written by 04_model_A and 04_model_B (one folder per city)
    └── figures/      written by 02_features, 04_model_A, 04_model_B and 05_compare
```

The `outputs/` folder in this repository holds the tables and figures as used in the report.

## Requirements

Python 3.10 or later. Install with:

```
pip install -r requirements.txt
```

`statsmodels` 0.14 or later is needed for the zero-truncated models in `04_model_B`. The sentiment step in `02_features` uses `transformers` and `torch` and runs much faster on a GPU (Colab: Runtime → Change runtime type → GPU).

## Method in brief

- **Outcome:** `number_of_reviews`, a heavily overdispersed count (variance 154× the mean in Mexico City, 200× in Los Angeles).
- **Model choice:** Negative Binomial (NB2) over Poisson. It had a 9–11× lower AIC in all four models, and the Poisson Pearson χ²/df was 138–190.
- **Two models per city:** Model A uses all listings with host and listing characteristics. Model B uses reviewed listings only and adds review scores and text features, estimated as a zero-truncated NB2.
- **Inference:** standard errors clustered by host, 95% confidence intervals, 5% significance level.
- **Robustness:** a result is called robust only if it keeps its direction and significance in every check: adding review-history duration, restricting to listings with 3+ reviews, and swapping in the overall rating.

Full details are in the Methodology section of the report.
