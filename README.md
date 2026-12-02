# EV Battery Black Box 🔋

**An EV Battery Incident Investigation System**

A minimal, explainable Python application that identifies unusual battery behaviour in electric vehicles and investigates the possible reasons using surrounding sensor data.

---

## Project Structure

```
EV-Battery-Black-Box/
│
├── data/               ← Put a copy/symlink of events.parquet here (optional)
├── app.py              ← Streamlit front-end (run this)
├── analysis.py         ← All detection & investigation logic
├── requirements.txt    ← Python dependencies
└── README.md           ← This file
```

> The dataset is read directly from its original location in `EV_Fleet/events.parquet`.  
> Do **not** upload the dataset to any external service.

---

## Installation

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate    # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Running the Application

```bash
streamlit run app.py
```

The application opens in your browser at `http://localhost:8501`.

---

## How It Works

### Step 1 · Vehicle Selection
Choose any of the 21 vehicles from the sidebar.  
The app displays basic statistics: record count, monitoring period, average resistance, temperature, and SOC.

### Step 2 · Anomaly Detection (IQR Method)
The app filters rows where `in_soc == True` (valid steady-state measurements) and applies the **Interquartile Range** method:

```
Q1  = 25th percentile of R
Q3  = 75th percentile of R
IQR = Q3 − Q1

Lower bound = Q1 − 1.5 × IQR
Upper bound = Q3 + 1.5 × IQR
```

Any reading outside these bounds is flagged as an anomaly.  
You can adjust the multiplier (1.5–3.0) in the sidebar to control sensitivity.

### Step 3 · Incident Investigation
For each anomaly, the app examines:

| Check | Why it matters |
|---|---|
| How far is R from the bound? | Indicates severity |
| Is temperature < 15 °C? | Cold temps naturally raise resistance |
| Is Rn (normalised resistance) also elevated? | Rn accounts for temperature; if Rn is not elevated, the spike is temperature-driven |
| Is SOC very low (< 20%)? | Low SOC can make measurements unreliable |
| Is ΔI large (> 5 A)? | Rapid current changes can distort resistance readings |

### Step 4 · Incident Classification
Each incident is assigned one of these categories:

| Category | Meaning |
|---|---|
| Temperature-Associated Resistance Increase | Cold temp is likely the cause; Rn is normal |
| Possible Persistent Resistance Increase | Rn is also elevated; may indicate real degradation |
| Transient Current-Induced Resistance Anomaly | Large ΔI detected; likely a transient distortion |
| Low-SOC Measurement Instability | Very low SOC makes the reading unreliable |
| Unexplained Resistance Anomaly | High R with no clear cause identified |
| Insufficient Information | Low R with no clear cause |

---

## Key Concepts to Explain

**Internal Resistance (R):** The opposition inside the battery to the flow of current. Higher resistance = more energy lost as heat = reduced performance. It increases with age, cold temperatures, and damage.

**Normalised Resistance (Rn):** Resistance mathematically corrected for temperature (using the Arrhenius relationship). If R is high but Rn is normal, temperature is the explanation. If Rn is also high, something else may be wrong.

**IQR (Interquartile Range):** A robust statistical measure of spread that ignores extreme values. The middle 50 % of data lives between Q1 and Q3; IQR = Q3 − Q1.

**in_soc flag:** Marks rows collected during steady-state conditions (the vehicle was not charging or discharging aggressively). These are the most reliable readings for resistance analysis.

**SOC (State of Charge):** The battery's current charge level as a percentage, like a fuel gauge.

---

## Technology Stack

| Library | Purpose |
|---|---|
| `pandas` | Data loading, filtering, aggregation |
| `numpy` | Numerical calculations |
| `matplotlib` | Charts and visualisations |
| `streamlit` | Web interface |
| `pyarrow` | Reading Parquet files |

---

## Vehicles in Dataset

21 vehicles: M01–M08, M09–M12, M15–M16, M18, M20–M21, M23–M25  
Default vehicle for development: **M12** (15,023 records, Oct 2024 – Jan 2026)
