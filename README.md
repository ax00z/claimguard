# ClaimGuard

Rule-based fraud detection system for auto insurance claims. Flags suspicious claims using 12 statistical and behavioral detection rules, each with a human-readable explanation. No black-box models.

## What It Does

ClaimGuard ingests auto insurance claims data and runs it through a multi-layered detection engine that checks for:

**Claim Amount Anomalies**
- Claims exceeding 2 standard deviations above the mean for their incident type
- Component amounts that don't sum to the reported total
- Single claim components accounting for over 90% of the total

**Temporal Patterns**
- Claims filed within 6 months of policy inception
- Incidents occurring between midnight and 5 AM
- New policies with claims above the 75th percentile

**Behavioral Indicators**
- Repeat claimant profiles
- Missing police reports on collision claims
- Zero witnesses on multi-vehicle incidents

**Statistical Outliers**
- Claim-to-premium ratios with z-scores above 2
- Geographic clustering of claims by zip code
- High capital losses combined with high claims (financial distress signal)

Every flag includes a severity score (1-5) and a plain-language explanation of why it was triggered.

## Results

On a 1,000-claim dataset:
- **743 flags** generated across **542 claims**
- **66.8% catch rate** against known fraud labels
- **12 distinct flag types** across 4 categories

## Tech Stack

- **Python** / pandas / NumPy / SciPy for data processing and flag logic
- **Streamlit** for the interactive dashboard
- **Plotly** for charts and distribution visualizations
- **PostgreSQL-ready** schema (runs on SQLite/CSV for demo)

## Setup

```bash
git clone https://github.com/ax00z/claimguard.git
cd claimguard
pip install -r requirements.txt
python generate_data.py      # generates synthetic claims dataset
streamlit run app.py         # launches the dashboard
```

## Project Structure

```
claimguard/
  app.py                    # Streamlit dashboard
  generate_data.py          # Synthetic data generator
  requirements.txt
  data/
    insurance_claims.csv    # Generated dataset (1,000 claims)
  src/
    __init__.py
    flag_engine.py          # Core detection logic (12 rules)
```

## How The Flag Engine Works

Each claim passes through all 12 detection rules. Rules that trigger produce a flag with a code, category, severity, and explanation. Flags are aggregated into a composite risk score per claim.

The engine is intentionally rule-based rather than ML-based. In insurance fraud investigation, adjusters and regulators need to understand exactly why a claim was escalated. A flag that says "claim amount is 2.4 standard deviations above the mean for rear-end collisions" is actionable. A model that outputs "87% fraud probability" is not.

## Dataset

Uses synthetic data modeled on the Kaggle Auto Insurance Claims schema (1,000 rows, 38 columns). The data generator (`generate_data.py`) produces realistic distributions with embedded fraud patterns that correlate with known industry indicators (new policy + high claim, odd-hour incidents, missing documentation).

To use your own data, format it to match the column schema in `generate_data.py` and place the CSV in `data/`.

## License

MIT
