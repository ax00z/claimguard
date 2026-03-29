"""
ClaimGuard Flag Engine

Rule-based fraud detection for auto insurance claims.
Every flag has a human-readable explanation. No black-box ML.
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class FraudFlag:
    claim_id: int
    policy_number: str
    flag_code: str
    category: str
    severity: int  # 1-5
    explanation: str


class FlagEngine:
    """Runs all fraud detection rules against a claims DataFrame."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.flags: List[FraudFlag] = []

    def run_all(self) -> pd.DataFrame:
        """Run every flag rule and return a DataFrame of all flags."""
        self._flag_high_severity_amount()
        self._flag_amount_mismatch()
        self._flag_excessive_single_component()
        self._flag_rapid_claim()
        self._flag_odd_hour_incident()
        self._flag_policy_age_mismatch()
        self._flag_repeat_claimant()
        self._flag_police_report_missing()
        self._flag_witness_absent()
        self._flag_outlier_premium_to_claim()
        self._flag_geographic_cluster()
        self._flag_capital_loss_pattern()

        flags_df = pd.DataFrame([
            {
                "claim_id": f.claim_id,
                "policy_number": f.policy_number,
                "flag_code": f.flag_code,
                "category": f.category,
                "severity": f.severity,
                "explanation": f.explanation,
            }
            for f in self.flags
        ])
        return flags_df

    def compute_risk_scores(self, flags_df: pd.DataFrame) -> pd.DataFrame:
        """Compute composite risk score per claim."""
        if flags_df.empty:
            scores = self.df[["policy_number"]].copy()
            scores["risk_score"] = 0
            scores["flag_count"] = 0
            return scores

        scores = (
            flags_df.groupby("policy_number")
            .agg(risk_score=("severity", "sum"), flag_count=("severity", "count"))
            .reset_index()
        )
        # Normalize to 0-100 scale
        max_score = scores["risk_score"].max()
        if max_score > 0:
            scores["risk_score_normalized"] = (
                scores["risk_score"] / max_score * 100
            ).round(1)
        else:
            scores["risk_score_normalized"] = 0

        return scores

    def _add_flag(self, idx: int, code: str, category: str, severity: int, explanation: str):
        self.flags.append(FraudFlag(
            claim_id=idx,
            policy_number=self.df.loc[idx, "policy_number"],
            flag_code=code,
            category=category,
            severity=severity,
            explanation=explanation,
        ))

    # ---- CLAIM AMOUNT FLAGS ----

    def _flag_high_severity_amount(self):
        """Flag claims where total amount is >2 std dev above mean for that incident type."""
        for inc_type, group in self.df.groupby("incident_type"):
            mean = group["total_claim_amount"].mean()
            std = group["total_claim_amount"].std()
            threshold = mean + 2 * std
            for idx, row in group.iterrows():
                if row["total_claim_amount"] > threshold:
                    self._add_flag(
                        idx, "HIGH_SEVERITY_AMOUNT", "Claim Amount", 4,
                        f"Total claim ${row['total_claim_amount']:,.0f} exceeds "
                        f"${threshold:,.0f} (mean + 2 std dev for {inc_type}). "
                        f"Segment average: ${mean:,.0f}."
                    )

    def _flag_amount_mismatch(self):
        """Flag claims where component amounts don't sum to total."""
        for idx, row in self.df.iterrows():
            components = row["injury_claim"] + row["property_claim"] + row["vehicle_claim"]
            if abs(components - row["total_claim_amount"]) > 1:
                self._add_flag(
                    idx, "AMOUNT_MISMATCH", "Claim Amount", 5,
                    f"Component claims sum to ${components:,.0f} but total is "
                    f"${row['total_claim_amount']:,.0f}. Discrepancy: "
                    f"${abs(components - row['total_claim_amount']):,.0f}."
                )

    def _flag_excessive_single_component(self):
        """Flag when one component is >90% of total claim."""
        for idx, row in self.df.iterrows():
            total = row["total_claim_amount"]
            if total == 0:
                continue
            for component, label in [
                ("injury_claim", "Injury"),
                ("property_claim", "Property"),
                ("vehicle_claim", "Vehicle"),
            ]:
                ratio = row[component] / total
                if ratio > 0.90:
                    self._add_flag(
                        idx, "EXCESSIVE_SINGLE_COMPONENT", "Claim Amount", 2,
                        f"{label} claim (${row[component]:,.0f}) accounts for "
                        f"{ratio:.0%} of total (${total:,.0f}). "
                        f"Unusually concentrated in a single component."
                    )

    # ---- TEMPORAL FLAGS ----

    def _flag_rapid_claim(self):
        """Flag claims from customers with <6 months tenure."""
        for idx, row in self.df.iterrows():
            if row["months_as_customer"] < 6:
                self._add_flag(
                    idx, "RAPID_CLAIM", "Temporal", 3,
                    f"Policyholder has only been a customer for "
                    f"{row['months_as_customer']} months. Claims filed within "
                    f"6 months of policy inception have elevated fraud rates."
                )

    def _flag_odd_hour_incident(self):
        """Flag incidents occurring between midnight and 5 AM."""
        for idx, row in self.df.iterrows():
            hour = row["incident_hour_of_day"]
            if 0 <= hour <= 5:
                self._add_flag(
                    idx, "ODD_HOUR_INCIDENT", "Temporal", 2,
                    f"Incident occurred at {hour}:00. Claims between "
                    f"midnight and 5 AM have statistically higher fraud correlation."
                )

    def _flag_policy_age_mismatch(self):
        """Flag new policies (<12 months) with claims above the 75th percentile."""
        p75 = self.df["total_claim_amount"].quantile(0.75)
        for idx, row in self.df.iterrows():
            if row["months_as_customer"] < 12 and row["total_claim_amount"] > p75:
                self._add_flag(
                    idx, "POLICY_AGE_MISMATCH", "Temporal", 4,
                    f"Policy is {row['months_as_customer']} months old with a "
                    f"${row['total_claim_amount']:,.0f} claim (above the 75th "
                    f"percentile of ${p75:,.0f}). New policies with large claims "
                    f"warrant closer review."
                )

    # ---- BEHAVIORAL FLAGS ----

    def _flag_repeat_claimant(self):
        """Flag policyholders with more than one claim in the dataset."""
        # In a real system this would check across a wider time range.
        # With this dataset we simulate by checking insured_zip + age combos
        # as a proxy for repeat claimants.
        dup_key = self.df["insured_zip"].astype(str) + "_" + self.df["age"].astype(str)
        dups = dup_key[dup_key.duplicated(keep=False)]
        for idx in dups.index:
            count = (dup_key == dup_key[idx]).sum()
            if count > 1:
                self._add_flag(
                    idx, "REPEAT_CLAIMANT", "Behavioral", 3,
                    f"Claimant profile (zip {self.df.loc[idx, 'insured_zip']}, "
                    f"age {self.df.loc[idx, 'age']}) appears {count} times in "
                    f"the dataset. Multiple claims from the same profile "
                    f"warrant investigation."
                )

    def _flag_police_report_missing(self):
        """Flag collision claims with no police report."""
        collision_types = ["Single Vehicle Collision", "Multi-vehicle Collision"]
        for idx, row in self.df.iterrows():
            if (row["incident_type"] in collision_types and
                    row["police_report_available"] == "NO"):
                self._add_flag(
                    idx, "POLICE_REPORT_MISSING", "Behavioral", 3,
                    f"{row['incident_type']} with no police report filed. "
                    f"Collision claims typically involve police documentation."
                )

    def _flag_witness_absent(self):
        """Flag multi-vehicle incidents with zero witnesses."""
        for idx, row in self.df.iterrows():
            if (row["incident_type"] == "Multi-vehicle Collision" and
                    row["witnesses"] == 0):
                self._add_flag(
                    idx, "WITNESS_ABSENT", "Behavioral", 2,
                    f"Multi-vehicle collision involving "
                    f"{row['number_of_vehicles_involved']} vehicles but "
                    f"zero witnesses reported. Unusual for multi-vehicle incidents."
                )

    # ---- STATISTICAL FLAGS ----

    def _flag_outlier_premium_to_claim(self):
        """Flag claims where claim/premium ratio is abnormally high (z-score > 2)."""
        ratio = self.df["total_claim_amount"] / self.df["policy_annual_premium"]
        mean_ratio = ratio.mean()
        std_ratio = ratio.std()
        for idx, r in ratio.items():
            z = (r - mean_ratio) / std_ratio if std_ratio > 0 else 0
            if z > 2:
                self._add_flag(
                    idx, "OUTLIER_PREMIUM_TO_CLAIM", "Statistical", 4,
                    f"Claim-to-premium ratio is {r:.1f}x "
                    f"(${self.df.loc[idx, 'total_claim_amount']:,.0f} claim on a "
                    f"${self.df.loc[idx, 'policy_annual_premium']:,.0f} premium). "
                    f"Average ratio: {mean_ratio:.1f}x. Z-score: {z:.1f}."
                )

    def _flag_geographic_cluster(self):
        """Flag zip codes with disproportionately high claim counts."""
        zip_counts = self.df["insured_zip"].value_counts()
        mean_count = zip_counts.mean()
        std_count = zip_counts.std()
        hot_zips = zip_counts[zip_counts > mean_count + 2 * std_count].index

        for idx, row in self.df.iterrows():
            if row["insured_zip"] in hot_zips:
                count = zip_counts[row["insured_zip"]]
                self._add_flag(
                    idx, "GEOGRAPHIC_CLUSTER", "Statistical", 2,
                    f"Zip code {row['insured_zip']} has {count} claims, "
                    f"significantly above the average of {mean_count:.1f} per zip. "
                    f"Geographic clustering may indicate organized fraud activity."
                )

    def _flag_capital_loss_pattern(self):
        """Flag high capital losses combined with high claims (financial distress indicator)."""
        loss_p75 = self.df.loc[self.df["capital_loss"] > 0, "capital_loss"].quantile(0.75) \
            if (self.df["capital_loss"] > 0).any() else 0
        claim_p75 = self.df["total_claim_amount"].quantile(0.75)

        for idx, row in self.df.iterrows():
            if row["capital_loss"] > loss_p75 > 0 and row["total_claim_amount"] > claim_p75:
                self._add_flag(
                    idx, "CAPITAL_LOSS_PATTERN", "Statistical", 3,
                    f"Capital loss of ${row['capital_loss']:,.0f} (above 75th "
                    f"percentile) combined with claim of "
                    f"${row['total_claim_amount']:,.0f} (also above 75th "
                    f"percentile). Financial distress may correlate with "
                    f"inflated claims."
                )


def load_and_flag(csv_path: str):
    """Load data and run all flags. Returns (claims_df, flags_df, scores_df)."""
    df = pd.read_csv(csv_path)
    engine = FlagEngine(df)
    flags_df = engine.run_all()
    scores_df = engine.compute_risk_scores(flags_df)

    # Merge scores back to claims
    claims = df.merge(
        scores_df[["policy_number", "risk_score", "flag_count", "risk_score_normalized"]],
        on="policy_number", how="left"
    ).fillna({"risk_score": 0, "flag_count": 0, "risk_score_normalized": 0})

    return claims, flags_df, scores_df
