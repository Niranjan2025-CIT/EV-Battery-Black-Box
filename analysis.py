import pandas as pd
import numpy as np

DATA_PATH = r"C:\Users\niran\Downloads\intern_project\EV_Fleet\events.parquet"

CONTEXT_WINDOW = 10  # rows before/after an incident to include as context


def load_data() -> pd.DataFrame:
    return pd.read_parquet(DATA_PATH)


def get_vehicle_list(df: pd.DataFrame) -> list:
    return sorted(df["vehicle"].unique().tolist())


def filter_vehicle(df: pd.DataFrame, vehicle_id: str) -> pd.DataFrame:
    vdf = df[df["vehicle"] == vehicle_id].copy()
    return vdf.sort_values("ts").reset_index(drop=True)


def get_vehicle_stats(vdf: pd.DataFrame) -> dict:
    return {
        "vehicle_id": vdf["vehicle"].iloc[0],
        "n_records":  len(vdf),
        "start_date": vdf["ts"].min(),
        "end_date":   vdf["ts"].max(),
        "avg_R":      round(vdf["R"].mean(), 3),
        "avg_temp":   round(vdf["temp"].mean(), 3),
        "avg_soc":    round(vdf["soc"].mean(), 3),
        "n_valid":    int(vdf["in_soc"].sum()),
    }


def detect_anomalies(vdf: pd.DataFrame, iqr_multiplier: float = 1.5) -> dict:
    # Use only valid steady-state rows (in_soc == True) for reliable readings
    valid_df = vdf[vdf["in_soc"] == True].copy()

    Q1 = valid_df["R"].quantile(0.25)
    Q3 = valid_df["R"].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - iqr_multiplier * IQR
    upper_bound = Q3 + iqr_multiplier * IQR

    is_anomaly = (valid_df["R"] < lower_bound) | (valid_df["R"] > upper_bound)
    anomalies = valid_df[is_anomaly].copy()
    anomalies["anomaly_direction"] = np.where(anomalies["R"] > upper_bound, "HIGH", "LOW")

    return {
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "anomalies": anomalies.reset_index(drop=True),
        "valid_df":   valid_df.reset_index(drop=True),
    }


def get_context_window(vdf: pd.DataFrame, event_ts: pd.Timestamp) -> pd.DataFrame:
    idx = vdf.index[vdf["ts"] == event_ts]
    pos = idx[0] if len(idx) > 0 else (vdf["ts"] - event_ts).abs().argmin()
    start = max(0, pos - CONTEXT_WINDOW)
    end   = min(len(vdf) - 1, pos + CONTEXT_WINDOW)
    return vdf.iloc[start : end + 1].copy()


def investigate_incident(
    event_row: pd.Series,
    valid_df: pd.DataFrame,
    upper_bound: float,
    lower_bound: float,
) -> dict:
    R         = event_row["R"]
    Rn        = event_row["Rn"]
    temp      = event_row["temp"]
    soc       = event_row["soc"]
    dI        = event_row["dI"]
    ts        = event_row["ts"]
    direction = event_row.get("anomaly_direction", "HIGH")

    # Compute Rn upper bound using IQR on the valid baseline
    rn_upper = valid_df["Rn"].mean() + 1.5 * (
        valid_df["Rn"].quantile(0.75) - valid_df["Rn"].quantile(0.25)
    )

    observations = []

    # How far is R from the threshold?
    if direction == "HIGH":
        excess = R - upper_bound
        observations.append(
            f"Resistance R = {R:.2f} mΩ is {excess:.2f} mΩ above the normal upper bound "
            f"({upper_bound:.2f} mΩ)."
        )
    else:
        deficit = lower_bound - R
        observations.append(
            f"Resistance R = {R:.2f} mΩ is {deficit:.2f} mΩ below the normal lower bound "
            f"({lower_bound:.2f} mΩ)."
        )

    # Temperature check — cold temps naturally raise resistance
    is_cold = temp < 15.0
    if is_cold:
        observations.append(
            f"Battery temperature is LOW ({temp:.1f} °C). "
            "Cold temperatures are known to raise internal resistance."
        )
    elif temp > 35.0:
        observations.append(
            f"Battery temperature is HIGH ({temp:.1f} °C), which may indicate thermal stress."
        )
    else:
        observations.append(f"Battery temperature is in a normal range ({temp:.1f} °C).")

    # Rn check — if Rn is also elevated, the anomaly is not purely temperature-driven
    rn_elevated = Rn > rn_upper
    if rn_elevated:
        observations.append(
            f"Normalised resistance Rn = {Rn:.2f} is also elevated (normal upper ≈ {rn_upper:.2f}). "
            "The anomaly persists even after accounting for temperature."
        )
    else:
        observations.append(
            f"Normalised resistance Rn = {Rn:.2f} is within the normal range "
            f"(upper ≈ {rn_upper:.2f}). The temperature-corrected reading is not abnormal."
        )

    # SOC check
    if soc < 20.0:
        observations.append(
            f"State of Charge (SOC) is very low ({soc:.1f}%). "
            "Very low SOC can cause measurement instability."
        )
    else:
        observations.append(f"State of Charge (SOC) = {soc:.1f}% (normal range).")

    # Current change check — large ΔI can transiently distort resistance readings
    large_current_change = abs(dI) > 5.0
    if large_current_change:
        observations.append(
            f"A large current change was detected (ΔI = {dI:.2f} A). "
            "Rapid current transitions can temporarily distort resistance readings."
        )
    else:
        observations.append(f"Current change ΔI = {dI:.2f} A is within normal limits.")

    classification, explanation = _classify(direction, is_cold, rn_elevated, large_current_change, soc)

    obs_text = "\n".join(f"  • {o}" for o in observations)
    summary = (
        f"INCIDENT DETECTED\n"
        f"{'='*55}\n"
        f"Timestamp : {ts}\n"
        f"Category  : {classification}\n"
        f"{'='*55}\n\n"
        f"Observations:\n{obs_text}\n\n"
        f"Possible Explanation:\n  {explanation}"
    )

    return {
        "classification": classification,
        "summary":        summary,
        "observations":   observations,
        "explanation":    explanation,
    }


def _classify(
    direction: str,
    is_cold: bool,
    rn_elevated: bool,
    large_current: bool,
    soc: float,
) -> tuple:
    """Rule-based classification — returns (label, explanation)."""
    if direction == "HIGH":
        if is_cold and not rn_elevated:
            return (
                "Temperature-Associated Resistance Increase",
                "The resistance spike most likely reflects the effect of cold temperature "
                "on the battery. The normalised resistance (Rn) does not show a "
                "corresponding increase, supporting a temperature-driven explanation "
                "rather than permanent battery degradation.",
            )
        if rn_elevated:
            return (
                "Possible Persistent Resistance Increase",
                "Both raw resistance and temperature-normalised resistance are elevated. "
                "This suggests the anomaly cannot be fully explained by temperature alone "
                "and may indicate early-stage battery degradation or a cell-level issue. "
                "Further monitoring is recommended.",
            )
        if large_current:
            return (
                "Transient Current-Induced Resistance Anomaly",
                "A large current change (ΔI) coincides with the resistance spike. "
                "Rapid changes in load current can transiently distort resistance "
                "measurements. This may not indicate a permanent issue.",
            )
        if soc < 20.0:
            return (
                "Low-SOC Measurement Instability",
                "The battery is at a very low state of charge, which can make resistance "
                "measurements unreliable. This reading should be treated with caution.",
            )
        return (
            "Unexplained Resistance Anomaly",
            "The resistance reading is unusually high, but no single clear cause "
            "(temperature, normalised resistance, current spike, or SOC) explains it "
            "fully. Additional data or expert review is recommended.",
        )

    # LOW direction
    if large_current:
        return (
            "Transient Current-Induced Resistance Drop",
            "A large current change is present alongside an unusually low resistance "
            "reading. High current pulses can temporarily reduce the apparent resistance.",
        )
    return (
        "Insufficient Information",
        "Resistance is unusually low, but no strong sensor evidence points to a "
        "specific cause. The reading may be a measurement artefact.",
    )


def investigate_all(
    vdf: pd.DataFrame,
    anomalies: pd.DataFrame,
    valid_df: pd.DataFrame,
    upper_bound: float,
    lower_bound: float,
) -> pd.DataFrame:
    records = []
    for _, row in anomalies.iterrows():
        result = investigate_incident(row, valid_df, upper_bound, lower_bound)
        records.append({
            "timestamp":      row["ts"],
            "R":              round(row["R"], 3),
            "Rn":             round(row["Rn"], 3),
            "temp":           round(row["temp"], 3),
            "soc":            round(row["soc"], 3),
            "dI":             round(row["dI"], 3),
            "I_t":            round(row["I_t"], 3),
            "direction":      row["anomaly_direction"],
            "classification": result["classification"],
            "explanation":    result["explanation"],
        })
    return pd.DataFrame(records)
