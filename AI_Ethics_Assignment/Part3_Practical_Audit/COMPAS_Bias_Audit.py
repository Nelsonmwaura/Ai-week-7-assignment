import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# --- 1. Simulation of COMPAS Data ---
np.random.seed(42)
n = 1000

data = pd.DataFrame({
    'race': np.random.choice(['Caucasian', 'African-American'], n),
    'age': np.random.randint(18, 70, n),
    'priors_count': np.random.poisson(2, n),
    'actual_recidivism': np.random.randint(0, 2, n)
})

# Introduce Bias in the "Risk Score"
def generate_risk_score(row):
    score = (row['priors_count'] * 0.1) + (row['actual_recidivism'] * 0.6) + np.random.normal(0, 0.1)
    if row['race'] == 'African-American':
        score += 0.15 # Systemic bias injection
    return int(score > 0.5) 

data['predicted_risk'] = data.apply(generate_risk_score, axis=1)

# --- 2. Audit Metrics ---
def calculate_metrics(df, group_name):
    subset = df[df['race'] == group_name]
    fp = len(subset[(subset['predicted_risk'] == 1) & (subset['actual_recidivism'] == 0)])
    tn = len(subset[(subset['predicted_risk'] == 0) & (subset['actual_recidivism'] == 0)])
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    return fpr

fpr_aa = calculate_metrics(data, 'African-American')
fpr_c = calculate_metrics(data, 'Caucasian')

print(f"FPR (African-American): {fpr_aa:.2%}")
print(f"FPR (Caucasian): {fpr_c:.2%}")

if fpr_aa > fpr_c * 1.2:
    print("CONCLUSION: The algorithm demonstrates significant predictive bias.")
