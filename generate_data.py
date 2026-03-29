"""
Generate synthetic auto insurance claims dataset.
Matches the Kaggle "Auto Insurance Claims" schema with realistic distributions.
"""
import pandas as pd
import numpy as np
import os

np.random.seed(42)
N = 1000

# --- Policyholder attributes ---
months_as_customer = np.random.randint(1, 480, N)
age = np.random.randint(19, 65, N)
policy_number = [f"POL-{i:05d}" for i in range(N)]
policy_bind_date = pd.date_range("2014-01-01", periods=N, freq="3D").strftime("%Y-%m-%d").tolist()
np.random.shuffle(policy_bind_date)

policy_state = np.random.choice(["IL", "IN", "OH"], N, p=[0.35, 0.35, 0.30])
policy_csl = np.random.choice(["100/300", "250/500", "500/1000"], N, p=[0.45, 0.35, 0.20])
policy_deductable = np.random.choice([500, 1000, 2000], N, p=[0.40, 0.40, 0.20])
policy_annual_premium = np.round(np.random.uniform(400, 2500, N), 2)
umbrella_limit = np.random.choice([0, 1000000, 2000000, 3000000, 4000000, 5000000, 6000000], N,
                                  p=[0.45, 0.15, 0.10, 0.10, 0.08, 0.07, 0.05])

insured_zip = np.random.randint(430000, 630000, N)
insured_sex = np.random.choice(["MALE", "FEMALE"], N)
insured_education_level = np.random.choice(
    ["JD", "High School", "College", "Masters", "Associate", "MD", "PhD"], N,
    p=[0.10, 0.22, 0.25, 0.18, 0.15, 0.05, 0.05])
insured_occupation = np.random.choice(
    ["craft-repair", "machine-op-inspct", "sales", "armed-forces", "tech-support",
     "prof-specialty", "other-service", "priv-house-serv", "exec-managerial",
     "protective-serv", "transport-moving", "handlers-cleaners", "adm-clerical",
     "farming-fishing"], N)
insured_hobbies = np.random.choice(
    ["sleeping", "reading", "board-games", "bungie-jumping", "base-jumping",
     "golf", "camping", "dancing", "skydiving", "polo", "chess",
     "cross-fit", "kayaking", "exercise", "movies", "hiking",
     "yachting", "paintball", "basketball", "video-games"], N)
insured_relationship = np.random.choice(
    ["husband", "other-relative", "own-child", "unmarried", "wife", "not-in-family"], N)

capital_gains = np.zeros(N, dtype=int)
capital_loss = np.zeros(N, dtype=int)
cg_mask = np.random.random(N) < 0.25
cl_mask = np.random.random(N) < 0.20
capital_gains[cg_mask] = np.random.randint(10000, 100000, cg_mask.sum())
capital_loss[cl_mask] = np.random.randint(-60000, -10000, cl_mask.sum()) * -1

# --- Incident attributes ---
incident_date = pd.date_range("2024-01-01", periods=N, freq="8h").strftime("%Y-%m-%d").tolist()
np.random.shuffle(incident_date)
incident_type = np.random.choice(
    ["Single Vehicle Collision", "Vehicle Theft", "Multi-vehicle Collision", "Parked Car"], N,
    p=[0.35, 0.10, 0.40, 0.15])
collision_type = np.where(
    np.isin(incident_type, ["Vehicle Theft", "Parked Car"]),
    "?",
    np.random.choice(["Side Collision", "Rear Collision", "Front Collision"], N))
incident_severity = np.random.choice(
    ["Minor Damage", "Major Damage", "Total Loss", "Trivial Damage"], N,
    p=[0.40, 0.30, 0.15, 0.15])
authorities_contacted = np.random.choice(
    ["Police", "Fire", "Other", "Ambulance", "None"], N,
    p=[0.40, 0.10, 0.15, 0.15, 0.20])
incident_state = np.random.choice(["OH", "IL", "IN", "WV", "VA", "NY", "PA", "SC", "NC"], N)
incident_city = np.random.choice(
    ["Columbus", "Riverwood", "Arlington", "Springfield", "Hillsdale",
     "Northbend", "Northbrook"], N)
incident_hour_of_day = np.random.randint(0, 24, N)
number_of_vehicles_involved = np.where(
    incident_type == "Single Vehicle Collision", 1,
    np.where(incident_type == "Vehicle Theft", 1,
    np.where(incident_type == "Parked Car", 2,
    np.random.choice([2, 3, 4], N, p=[0.60, 0.30, 0.10]))))
property_damage = np.random.choice(["YES", "NO", "?"], N, p=[0.40, 0.35, 0.25])
bodily_injuries = np.random.choice([0, 1, 2], N, p=[0.50, 0.35, 0.15])
witnesses = np.random.choice([0, 1, 2, 3], N, p=[0.30, 0.35, 0.25, 0.10])
police_report_available = np.random.choice(["YES", "NO", "?"], N, p=[0.40, 0.35, 0.25])

# --- Claim amounts ---
injury_claim = np.random.randint(0, 21500, N)
property_claim = np.random.randint(0, 23700, N)
vehicle_claim = np.random.randint(0, 25000, N)
total_claim_amount = injury_claim + property_claim + vehicle_claim

# --- Vehicle ---
auto_make = np.random.choice(
    ["Saab", "Mercedes", "Dodge", "Chevrolet", "Accura", "Nissan", "Audi",
     "BMW", "Ford", "Subaru", "Toyota", "Volkswagen", "Jeep", "Honda"], N)
auto_model = np.random.choice(
    ["92x", "E400", "RAM", "Tahoe", "RSX", "Pathfinder", "A5", "3 Series",
     "F150", "Impreza", "Camry", "Jetta", "Wrangler", "Civic", "Corolla",
     "Malibu", "Forester", "Legacy", "Maxima", "CRV", "A3", "A4",
     "X5", "X6", "MDX", "TL", "C300", "Escape", "Fusion", "Neon"], N)
auto_year = np.random.randint(1995, 2016, N)

# --- Fraud label ---
# Base fraud rate ~25%, influenced by indicators
fraud_prob = np.full(N, 0.20)
# Higher fraud for high claim amounts
fraud_prob += np.where(total_claim_amount > np.percentile(total_claim_amount, 85), 0.15, 0)
# Higher fraud for new customers with big claims
fraud_prob += np.where((months_as_customer < 24) & (total_claim_amount > np.median(total_claim_amount)), 0.20, 0)
# Higher fraud for odd-hour incidents
fraud_prob += np.where((incident_hour_of_day >= 0) & (incident_hour_of_day <= 5), 0.10, 0)
# Higher fraud for no police report on collision
fraud_prob += np.where(
    (police_report_available == "NO") &
    np.isin(incident_type, ["Single Vehicle Collision", "Multi-vehicle Collision"]), 0.12, 0)
# Higher fraud for no witnesses on multi-vehicle
fraud_prob += np.where(
    (witnesses == 0) & (incident_type == "Multi-vehicle Collision"), 0.08, 0)
# Higher for major damage with certain hobbies (matches Kaggle pattern)
fraud_prob += np.where(
    (incident_severity == "Major Damage") &
    np.isin(insured_hobbies, ["chess", "cross-fit"]), 0.15, 0)
# Cap probability
fraud_prob = np.clip(fraud_prob, 0, 0.95)
fraud_reported = np.where(np.random.random(N) < fraud_prob, "Y", "N")

# --- Build DataFrame ---
df = pd.DataFrame({
    "months_as_customer": months_as_customer,
    "age": age,
    "policy_number": policy_number,
    "policy_bind_date": policy_bind_date,
    "policy_state": policy_state,
    "policy_csl": policy_csl,
    "policy_deductable": policy_deductable,
    "policy_annual_premium": policy_annual_premium,
    "umbrella_limit": umbrella_limit,
    "insured_zip": insured_zip,
    "insured_sex": insured_sex,
    "insured_education_level": insured_education_level,
    "insured_occupation": insured_occupation,
    "insured_hobbies": insured_hobbies,
    "insured_relationship": insured_relationship,
    "capital_gains": capital_gains,
    "capital_loss": capital_loss,
    "incident_date": incident_date,
    "incident_type": incident_type,
    "collision_type": collision_type,
    "incident_severity": incident_severity,
    "authorities_contacted": authorities_contacted,
    "incident_state": incident_state,
    "incident_city": incident_city,
    "incident_hour_of_day": incident_hour_of_day,
    "number_of_vehicles_involved": number_of_vehicles_involved,
    "property_damage": property_damage,
    "bodily_injuries": bodily_injuries,
    "witnesses": witnesses,
    "police_report_available": police_report_available,
    "total_claim_amount": total_claim_amount,
    "injury_claim": injury_claim,
    "property_claim": property_claim,
    "vehicle_claim": vehicle_claim,
    "auto_make": auto_make,
    "auto_model": auto_model,
    "auto_year": auto_year,
    "fraud_reported": fraud_reported,
})

out_path = os.path.join(os.path.dirname(__file__), "data", "insurance_claims.csv")
df.to_csv(out_path, index=False)

fraud_count = (df["fraud_reported"] == "Y").sum()
print(f"Generated {len(df)} claims | {fraud_count} fraud ({fraud_count/len(df)*100:.1f}%)")
print(f"Saved to {out_path}")
print(f"\nColumns ({len(df.columns)}): {list(df.columns)}")
print(f"\nSample claim amounts:")
print(df[["total_claim_amount", "injury_claim", "property_claim", "vehicle_claim"]].describe())
