import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

# 100 machines with fixed types — more realistic fleet
machine_configs = {
    f"M{str(i).zfill(3)}": {
        "type": ["CNC Lathe", "Hydraulic Press", "Conveyor Belt", "Compressor", "Pump"][i % 5],
        "location": ["Plant-A", "Plant-B", "Plant-C", "Plant-D"][i % 4],
        "age_years": round(np.random.uniform(0.5, 12), 1)
    }
    for i in range(1, 101)
}

BASE_TIME = datetime(2025, 1, 1, 0, 0, 0)

rows = []
# Each machine gets 20 sensor readings (100 machines × 20 = 2000 rows)
for machine_id, config in machine_configs.items():
    machine_num = int(machine_id[1:])
    # Each machine has a realistic load profile
    base_runtime = np.random.randint(200, 9500)
    age_factor   = config["age_years"] / 12.0  # 0-1, older = more risk

    for reading_idx in range(20):
        # Timestamps spread across the last 90 days
        ts = BASE_TIME + timedelta(
            days=np.random.randint(0, 90),
            hours=np.random.randint(0, 23),
            minutes=np.random.randint(0, 59)
        )
        # Seasonal summer spike (June–Aug months would be warmer)
        month = ts.month
        seasonal_temp_delta = 5 if month in [5, 6, 7, 8] else 0

        runtime_hours = min(10000, base_runtime + reading_idx * np.random.randint(10, 80))
        temperature   = np.random.normal(68 + seasonal_temp_delta + age_factor * 8, 10)
        vibration     = np.random.normal(0.45 + age_factor * 0.25, 0.15)
        pressure      = np.random.normal(29 + age_factor * 3, 5)
        rpm           = np.random.normal(1500, 100)
        current       = np.random.normal(11.5 + age_factor * 2, 2)
        oil_level     = np.random.uniform(45, 100) - age_factor * 20
        failure       = 0
        health_score  = 100

        if runtime_hours > 7000:
            temperature  += np.random.uniform(8, 22)
            vibration    += np.random.uniform(0.25, 0.7)
            oil_level    -= np.random.uniform(15, 35)
            health_score -= 30
        if temperature > 90:
            health_score -= 25
            failure = 1 if temperature > 100 else 0
        if vibration > 1.0:
            health_score -= 20
            failure = 1 if vibration > 1.4 else failure
        if pressure > 42:
            health_score -= 15
            failure = 1 if pressure > 48 else failure
        if oil_level < 30:
            health_score -= 25
            failure = 1 if oil_level < 15 else failure
        if rpm > 1800 or rpm < 1200:
            health_score -= 10
        if current > 18:
            health_score -= 15
            failure = 1 if current > 22 else failure

        health_score    = max(5, min(100, health_score + np.random.uniform(-5, 5)))
        temperature     = round(max(30, temperature + np.random.normal(0, 1)), 1)
        vibration       = round(max(0.1, vibration + np.random.normal(0, 0.02)), 2)
        pressure        = round(max(10, pressure + np.random.normal(0, 0.5)), 1)
        rpm             = round(max(800, rpm + np.random.normal(0, 10)), 0)
        current         = round(max(3, current + np.random.normal(0, 0.3)), 1)
        oil_level       = round(max(5, min(100, oil_level)), 1)
        health_score    = round(health_score, 1)
        maintenance_due = 1 if (runtime_hours > 5000 or health_score < 60) else 0

        rows.append({
            "Timestamp":        ts.strftime("%Y-%m-%d %H:%M:%S"),
            "Machine_ID":       machine_id,
            "Machine_Type":     config["type"],
            "Location":         config["location"],
            "Age_Years":        config["age_years"],
            "Temperature_C":    temperature,
            "Vibration_mms":    vibration,
            "Pressure_bar":     pressure,
            "RPM":              int(rpm),
            "Current_A":        current,
            "Oil_Level_pct":    oil_level,
            "Runtime_Hours":    runtime_hours,
            "Health_Score":     health_score,
            "Maintenance_Due":  maintenance_due,
            "Failure":          failure
        })

df = pd.DataFrame(rows)
# Sort by timestamp for timeline realism
df = df.sort_values("Timestamp").reset_index(drop=True)
df.to_csv("factory_sensor_data.csv", index=False)
print(f"✅ CSV saved! {len(df)} rows | {df['Machine_ID'].nunique()} unique machines")
print(f"Failure rate: {df['Failure'].mean()*100:.1f}%")
print(f"Date range: {df['Timestamp'].min()} → {df['Timestamp'].max()}")
print(f"\nMachine type distribution:\n{df.groupby('Machine_ID')['Machine_Type'].first().value_counts()}")