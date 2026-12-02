import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import analysis

st.set_page_config(
    page_title="EV Battery Black Box",
    page_icon="🔋",
    layout="wide",
)


@st.cache_data
def load_fleet():
    return analysis.load_data()


@st.cache_data
def run_analysis(vehicle_id: str, iqr_mult: float):
    df      = load_fleet()
    vdf     = analysis.filter_vehicle(df, vehicle_id)
    stats   = analysis.get_vehicle_stats(vdf)
    det     = analysis.detect_anomalies(vdf, iqr_multiplier=iqr_mult)
    history = analysis.investigate_all(
        vdf,
        det["anomalies"],
        det["valid_df"],
        det["upper_bound"],
        det["lower_bound"],
    )
    return vdf, stats, det, history


# --- Sidebar ---
st.sidebar.title("🔋 EV Battery Black Box")
st.sidebar.markdown("---")

fleet_df     = load_fleet()
vehicle_list = analysis.get_vehicle_list(fleet_df)

selected_vehicle = st.sidebar.selectbox(
    "Select Vehicle",
    options=vehicle_list,
    index=vehicle_list.index("M12"),
)

iqr_multiplier = st.sidebar.slider(
    "IQR Sensitivity",
    min_value=1.0,
    max_value=3.0,
    value=1.5,
    step=0.1,
    help=(
        "Controls how strict the anomaly detection is. "
        "1.5 is the standard threshold. "
        "Higher values = fewer, more extreme anomalies detected."
    ),
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**How IQR works:**  \n"
    "Readings beyond Q1 − 1.5×IQR or Q3 + 1.5×IQR are flagged as anomalies."
)

# --- Run analysis ---
vdf, stats, det, history = run_analysis(selected_vehicle, iqr_multiplier)

anomalies   = det["anomalies"]
valid_df    = det["valid_df"]
upper_bound = det["upper_bound"]
lower_bound = det["lower_bound"]
n_incidents = len(anomalies)


# ── Section 1: Vehicle Overview ──────────────────────────────────────────────
st.title("🔋 EV Battery Black Box")
st.subheader("Section 1 · Vehicle Overview")

col1, col2, col3 = st.columns(3)
col1.metric("Vehicle ID",         stats["vehicle_id"])
col1.metric("Total Records",      f"{stats['n_records']:,}")
col1.metric("Valid Records",      f"{stats['n_valid']:,}")

col2.metric("Monitoring Start",   str(stats["start_date"])[:10])
col2.metric("Monitoring End",     str(stats["end_date"])[:10])
col2.metric("Avg Temperature",    f"{stats['avg_temp']:.1f} °C")

col3.metric("Avg Resistance",     f"{stats['avg_R']:.1f} mΩ")
col3.metric("Avg SOC",            f"{stats['avg_soc']:.1f} %")
col3.metric("Incidents Detected", n_incidents)

st.markdown("---")


# ── Section 2: Incident Detection ────────────────────────────────────────────
st.subheader("Section 2 · Incident Detection")

st.markdown(
    f"**IQR Detection Bounds** — "
    f"Q1 = {det['Q1']:.2f} · Q3 = {det['Q3']:.2f} · IQR = {det['IQR']:.2f} · "
    f"Lower = **{lower_bound:.2f}** · Upper = **{upper_bound:.2f}** (all in mΩ)"
)

if n_incidents == 0:
    st.info("No anomalies detected for the selected vehicle and sensitivity setting.")
else:
    st.success(f"{n_incidents} anomalous resistance readings detected.")

    st.markdown("#### Resistance Over Time (anomalies in red)")
    fig1, ax1 = plt.subplots(figsize=(12, 4))
    ax1.plot(valid_df["ts"], valid_df["R"], color="steelblue", linewidth=0.8,
             label="Resistance (R)", alpha=0.8)
    ax1.scatter(anomalies["ts"], anomalies["R"], color="red", s=25, zorder=5, label="Anomaly")
    ax1.axhline(upper_bound, color="orange", linestyle="--", linewidth=1,
                label=f"Upper bound ({upper_bound:.1f})")
    ax1.axhline(lower_bound, color="green", linestyle="--", linewidth=1,
                label=f"Lower bound ({lower_bound:.1f})")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Resistance (mΩ)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

    st.markdown("#### Battery Temperature Over Time")
    fig2, ax2 = plt.subplots(figsize=(12, 3))
    ax2.plot(vdf["ts"], vdf["temp"], color="tomato", linewidth=0.8, alpha=0.8)
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Temperature (°C)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    st.markdown("#### Resistance vs Temperature")
    fig3, ax3 = plt.subplots(figsize=(7, 4))
    normal = valid_df[~valid_df.index.isin(anomalies.index)]
    ax3.scatter(normal["temp"],    normal["R"],    s=8,  alpha=0.4, color="steelblue", label="Normal")
    ax3.scatter(anomalies["temp"], anomalies["R"], s=20, alpha=0.8, color="red",       label="Anomaly")
    ax3.set_xlabel("Temperature (°C)")
    ax3.set_ylabel("Resistance (mΩ)")
    ax3.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

st.markdown("---")


# ── Section 3: Incident Investigation ────────────────────────────────────────
st.subheader("Section 3 · Incident Investigation")

if n_incidents == 0:
    st.info("No incidents to investigate.")
else:
    incident_options = {
        f"{row.timestamp}  |  R={row.R:.1f} mΩ  |  {row.classification}": idx
        for idx, row in history.iterrows()
    }

    selected_label = st.selectbox(
        "Select an Incident to Investigate",
        options=list(incident_options.keys()),
    )
    selected_idx = incident_options[selected_label]
    sel_hist_row = history.iloc[selected_idx]

    anom_row = anomalies[anomalies["ts"] == sel_hist_row["timestamp"]].iloc[0]
    result   = analysis.investigate_incident(anom_row, valid_df, upper_bound, lower_bound)

    st.markdown("#### Sensor Readings Around the Incident")
    ctx = analysis.get_context_window(vdf, sel_hist_row["timestamp"])
    display_cols = ["ts", "R", "Rn", "temp", "soc", "dI", "I_t", "speed", "in_soc"]

    def highlight_event(row):
        if row["ts"] == sel_hist_row["timestamp"]:
            return ["background-color: #ffe0e0"] * len(row)
        return [""] * len(row)

    st.dataframe(ctx[display_cols].style.apply(highlight_event, axis=1), use_container_width=True)

    st.markdown("#### Raw Resistance vs Normalised Resistance (Context Window)")
    fig4, ax4 = plt.subplots(figsize=(12, 4))
    ax4.plot(ctx["ts"], ctx["R"],  color="steelblue", marker="o", markersize=4,
             label="R (raw)", linewidth=1)
    ax4.plot(ctx["ts"], ctx["Rn"], color="darkorange", marker="s", markersize=4,
             label="Rn (normalised)", linewidth=1, linestyle="--")
    ax4.axvline(sel_hist_row["timestamp"], color="red", linestyle=":", linewidth=1.5, label="Incident")
    ax4.set_xlabel("Timestamp")
    ax4.set_ylabel("Resistance (mΩ)")
    ax4.legend(fontsize=8)
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    plt.xticks(rotation=30)
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close(fig4)

    st.markdown("#### Investigation Summary")
    st.text(result["summary"])

st.markdown("---")


# ── Section 4: Incident History ──────────────────────────────────────────────
st.subheader("Section 4 · Incident History")

if n_incidents == 0:
    st.info("No incidents recorded.")
else:
    st.markdown(f"**{n_incidents} incidents** detected for vehicle **{selected_vehicle}**.")
    st.dataframe(history, use_container_width=True)

    st.markdown("#### Incident Classification Breakdown")
    class_counts = history["classification"].value_counts().reset_index()
    class_counts.columns = ["Classification", "Count"]
    st.dataframe(class_counts, use_container_width=True)

    csv_bytes = history.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Incident Report as CSV",
        data=csv_bytes,
        file_name=f"incidents_{selected_vehicle}.csv",
        mime="text/csv",
    )
