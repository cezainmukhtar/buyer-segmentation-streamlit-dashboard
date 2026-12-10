# ML-Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence
*Unified Mentor x Parcl Co. Limited | Analysis of clients.csv (2,000 clients) and properties.csv (10,000 listings)*

## Abstract
We joined Parcl's client records to its property transactions and clustered clients with K-Prototypes (mixed numeric/categorical data). Three segments emerged, separated by **purchase portfolio** (units bought, spend, apartment vs. office mix). They do **not** differ by stated purpose, loan use, referral channel, or satisfaction. Cluster structure is weak (silhouette 0.07), so findings are descriptive. The most decision-relevant result is negative: the stated "Investment" label does not predict what clients actually buy.

## 1. Problem and objectives
Parcl lacks a data-driven view of buyer types, motivations, geography, and financing. Objective: segment buyers, profile each segment, and identify what could be tested to improve targeting and marketing spend.

## 2. Data
| File | Rows | Key fields |
|---|---|---|
| clients.csv | 2,000 | client_type, country, region, DOB, purpose, loan, channel, satisfaction (+ names, removed) |
| properties.csv | 10,000 | listing_id, tower, date (Jan 2024 to Dec 2025), unit_category, area, sale_price, status, client_ref |

- 7,305 listings are Sold (all linked to a client); 2,695 are Available (no client).
- Every client owns 3 to 13 sold units (mean 3.65). **No one is a first-time buyer.**
- No missing values, no duplicate client IDs. Date of birth appears in two formats (MM-DD-YYYY and M/D/YYYY); parsed month-first, so day/month ambiguity is possible for some dashed dates.
- Differs from the brief: client_type is "Company" (not "Corporate"); purpose is "Home" (not "Personal use"); the brief's income, "multiple units" and "large investments" are only partly recoverable (via units and spend, not income).
- Region has 57 values (US states plus foreign regions), so country was used for modeling. 77% of clients are in the USA.
- The data looks synthetic or heavily regularized (uniform satisfaction 1 to 5, near-identical spend across groups). Confirm its provenance before drawing business conclusions.

## 3. Methodology
1. **Cleaning:** normalized labels, parsed dates, age as of 31 Dec 2025, parsed sale_price from "$" strings.
2. **Features per client (from Sold units):** age, log total spend, units bought, mean price per sq ft, office share, plus client_type, loan_applied, referral_channel, country.
3. **Excluded from clustering:** acquisition_purpose (kept as validation, to avoid circularity), satisfaction (an outcome), gender (fairness), names/IDs.
4. **Model:** K-Prototypes (Cao init, k = 2 to 7), numerics standardized. Gower distance used for silhouette.
5. **Selection:** silhouette, bootstrap stability (mean Adjusted Rand Index over 10 resamples), minimum segment size.

## 4. Results
**k selection**
| k | Silhouette | Stability (ARI) | Smallest segment |
|---|---|---|---|
| 2 | 0.063 | 0.81 | 46% |
| **3** | **0.072** | **0.72** | **30%** |
| 4 | 0.076 | 0.44 | 5% |
| 5 | 0.062 | 0.52 | 2.6% |
| 6 | 0.068 | 0.42 | 2.6% |
| 7 | 0.050 | 0.46 | 2.5% |

k = 3 balances stability and size. k = 4 has the highest silhouette but is unstable. All silhouettes are far below 0.25, the usual threshold for meaningful structure.

**Segments (k = 3)**
| Segment | Share | Avg units | Avg spend | Office share | Avg age |
|---|---|---|---|---|---|
| High-volume buyers | 30% | 4.4 | $1.62M | 9% | 58 |
| Apartment-only buyers | 36% | 3.3 | $1.06M | 0% | 54 |
| Office-mix buyers | 34% | 3.5 | $1.16M | 36% | 55 |

Within each segment, purpose (29 to 32% Investment), loan use (36 to 38%), client type (5 to 6% Company) and channel are nearly identical.

## 5. Validation
- **Purpose recovery:** NMI between clusters and acquisition_purpose = 0.0005. A rule-based baseline (client_type x loan) scores 0.0006. Clustering is no better than the baseline; neither recovers purpose.
- **Statistical tests (Kruskal-Wallis):** spend, units, price/sq ft, office share and age do not differ by purpose, loan, channel or gender. The only significant link is age by client_type.
- **Caveat:** segments are built partly from spend and units, so their differences in those fields are by construction, not independent evidence.

## 6. Recommendations (hypotheses to test, not proven)
1. **Do not target on stated purpose alone.** "Investment" and "Home" clients buy the same volume and price in this data.
2. **Target on realised behavior** (units, unit type). Test portfolio offers for High-volume buyers and commercial-inventory outreach to Office-mix buyers via A/B tests.
3. **Capture better data:** purchase intent, income band, holding period, resale and rental activity, campaign cost per lead.
4. **Inventory:** 27% of listings are unsold; check whether any segment matches the unsold mix.
5. **Satisfaction** shows no link to anything; investigate how it is collected.

## 7. Limitations and ethics
Weak cluster structure; no income, holding-period or marketing-outcome data; possible synthetic data; country (77% USA) can proxy for protected traits, and gender was excluded; names should be removed before sharing (the provided clusters.csv has none). Segment names are interpretations.

## 8. Future work
Campaign A/B testing, time-based behavior (purchase cadence), supervised models once labels or outcomes exist, periodic refresh.

## Appendix: files
analysis.py (pipeline), k_selection.csv, clusters.csv (client-level output), app.py (Streamlit: `pip install streamlit plotly pandas`, then `streamlit run app.py` with clusters.csv in the same folder).
