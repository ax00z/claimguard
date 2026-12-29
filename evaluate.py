"""Compare the flags with the fraud labels, overall and rule by rule."""
import pandas as pd

from src.flag_engine import FlagEngine

claims = pd.read_csv("data/insurance_claims.csv")
flags = FlagEngine(claims).run_all()
fraud = claims["fraud_reported"] == "Y"
flagged = claims.index.isin(flags["claim_id"])

print(f"Fraud claims flagged: {flagged[fraud].mean():.0%} of {fraud.sum()}")
print(f"Other claims flagged: {flagged[~fraud].mean():.0%} of {(~fraud).sum()}")
print(f"Flagged claims that are fraud: {fraud[flagged].mean():.0%} (all claims: {fraud.mean():.0%})\n")

rules = flags.drop_duplicates(["flag_code", "claim_id"]).assign(fraud=lambda f: f["claim_id"].map(fraud))
table = rules.groupby("flag_code")["fraud"].agg(claims="count", fraud_share="mean").sort_values("claims", ascending=False)
table["fraud_share"] = table["fraud_share"].map("{:.0%}".format)
print(table.to_string())
