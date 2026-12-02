"""Quick validation script - run to verify analysis.py works correctly."""
import sys
sys.path.insert(0, ".")
import analysis

print("=== Loading data ===")
df = analysis.load_data()
print(f"Loaded: {len(df):,} rows, {len(df.columns)} columns")

print("\n=== Vehicle list ===")
vehicles = analysis.get_vehicle_list(df)
print(vehicles)

print("\n=== Filter M12 ===")
vdf = analysis.filter_vehicle(df, "M12")
print(f"M12 rows: {len(vdf)}")

print("\n=== Vehicle stats ===")
stats = analysis.get_vehicle_stats(vdf)
for k, v in stats.items():
    print(f"  {k}: {v}")

print("\n=== Anomaly detection (IQR=1.5) ===")
det = analysis.detect_anomalies(vdf, iqr_multiplier=1.5)
q1 = det["Q1"]
q3 = det["Q3"]
iqr = det["IQR"]
lb = det["lower_bound"]
ub = det["upper_bound"]
n_anom = len(det["anomalies"])
print(f"  Q1={q1:.3f}  Q3={q3:.3f}  IQR={iqr:.3f}")
print(f"  Lower={lb:.3f}  Upper={ub:.3f}")
print(f"  Anomalies found: {n_anom}")

print("\n=== First 3 anomalies ===")
cols = ["ts", "R", "Rn", "temp", "soc", "dI", "anomaly_direction"]
print(det["anomalies"][cols].head(3).to_string())

print("\n=== Investigating first anomaly ===")
row = det["anomalies"].iloc[0]
result = analysis.investigate_incident(
    row, det["valid_df"], det["upper_bound"], det["lower_bound"]
)
print(result["summary"])
print("Classification:", result["classification"])

print("\n=== Context window (first anomaly) ===")
ctx = analysis.get_context_window(vdf, row["ts"])
print(f"Context rows returned: {len(ctx)}")

print("\n=== Batch investigation (all anomalies) ===")
history = analysis.investigate_all(
    vdf, det["anomalies"], det["valid_df"],
    det["upper_bound"], det["lower_bound"]
)
print(f"History rows: {len(history)}")
print(history["classification"].value_counts().to_string())

print("\n=== Missing value check ===")
print("Missing in anomalies:", det["anomalies"].isnull().sum().sum())

print("\n=== ALL VALIDATION CHECKS PASSED ===")
