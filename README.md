# ClaimGuard

Checks car insurance claims against 12 fraud rules and explains every flag in plain language, so a person can decide what to look at first.

A flag is a reason to look closer. It is not proof of fraud.

## The rules

| Group | What gets flagged |
|---|---|
| **Claim amount** | Unusually high for that type of incident; parts that don't add up to the total; one part making up over 90% of the total |
| **Timing** | Customer for under 6 months; incident between midnight and 6 AM; customer for under 12 months with a large claim |
| **Behaviour** | More than one claim that looks like the same person; collision with no police report; multi-vehicle crash with no witnesses |
| **Statistics** | Claim very large compared with the premium; many claims from one zip code; high capital losses with a large claim |

Each flag has a severity from 1 to 5 and a written reason.

## Results on the sample data

The sample is 1,000 made-up claims, 277 of them labelled as fraud.

| | Share flagged |
|---|---|
| Claims labelled as fraud | 67% |
| All other claims | 49% |

The rules catch two thirds of the fraud, but they also flag about half of the honest claims. That is too many for a real team to review.

Looking at each rule shows where to start. If claims were picked at random, 28% would be fraud:

| Rule | Claims flagged | Labelled as fraud |
|---|---|---|
| No police report after a collision | 255 | 42% |
| Incident between midnight and 6 AM | 248 | 38% |
| Multi-vehicle crash with no witnesses | 119 | 33% |
| Claim very large compared with the premium | 62 | 29% |

The premium rule is hardly better than picking at random, so it is the first to change or drop. The other rules flag fewer than 20 claims each, which is too few to judge.

Run `python evaluate.py` to get these numbers yourself.

Two limits to keep in mind:

- The fraud labels were generated using some of the same signs the rules look for, so real results would differ.
- Two rules never fire on this sample: totals that don't add up, and repeat claimants.

## Built with

Python, pandas, NumPy, Streamlit and Plotly. The data is a CSV file.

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
  evaluate.py               # Compares flags with the fraud labels
  requirements.txt
  data/
    insurance_claims.csv    # Generated dataset (1,000 claims)
  src/
    __init__.py
    flag_engine.py          # Core detection logic (12 rules)
```

## Why rules and not machine learning

An investigator has to explain why a claim was held. "No police report was filed for this collision" is something they can check and act on. "87% likely to be fraud" is not.

## Use your own data

Match the columns in `generate_data.py` and put the CSV in `data/`.

## License

MIT
