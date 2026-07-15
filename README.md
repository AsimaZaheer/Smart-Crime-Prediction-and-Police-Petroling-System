# Smart Police Patrol System

This project builds a complete AI-powered crime analytics workflow using Python:

- crime data preprocessing
- **Random Forest** machine learning based risk prediction
- evaluation metrics (accuracy, precision, recall, F1-score, confusion matrix)
- custom crime prediction (Area + Hour + Crime Type → Risk + Probability)
- hotspot detection with color-coded maps (Red / Yellow / Green)
- real-time dashboard charts (Matplotlib + Seaborn + Plotly)
- emergency alert module with nearest unit routing and ETA
- crime forecasting (ARIMA + Prophet + LSTM ensemble)
- `networkx` graph creation and A\* shortest route calculation
- CSP style police unit assignment
- custom styled Tkinter GUI

## Run

```bash
pip install -r requirements.txt
python main.py
```

**Note:** `tensorflow` (LSTM forecasting) is optional. It is not available on **Python 3.14** yet — use Python 3.11 or 3.12 if you need LSTM. Without it, ARIMA + Prophet still run and LSTM falls back to a moving-average estimate.

## Default Dataset

Default dataset path:

`data/Crimes_-_2001_to_Present.csv`

Input columns used from the Chicago dataset:

- `Date`
- `Primary Type`
- `Community Area`
- `District`
- `Beat`
- `Block`
- `Latitude`
- `Longitude`
- `Location`

## Project Flow

1. Load and clean data
2. Create time and risk features
3. Train a **Random Forest** classifier
4. Show evaluation metrics (accuracy, precision, recall, F1, confusion matrix)
5. Detect highest risk hotspots
6. Generate Folium + Plotly + Seaborn heatmaps
7. Build patrol graph with police stations and areas
8. Find shortest patrol routes using A\*
9. Assign police units to hotspots using backtracking CSP
10. Forecast next 24 hours and next week using ARIMA, Prophet, and LSTM
11. Display everything in the GUI

## Output Files

After running the system, interactive maps are saved to:

- `outputs/crime_hotspots_heatmap.html` (Folium)
- `outputs/crime_hotspots_plotly.html` (Plotly)
