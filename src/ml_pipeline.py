import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import RANDOM_STATE


FEATURE_COLUMNS = [
    "Hour",
    "Day",
    "Month",
    "Is_Weekend",
    "Latitude",
    "Longitude",
    "Crime_Severity",
    "Area",
    "Crime_Type",
    "DayOfWeek",
]

RISK_TIER_THRESHOLDS = {
    "high": 0.70,
    "medium": 0.40,
}


def risk_tier_from_probability(probability):
    if probability >= RISK_TIER_THRESHOLDS["high"]:
        return "High"
    if probability >= RISK_TIER_THRESHOLDS["medium"]:
        return "Medium"
    return "Low"


def risk_color_from_tier(tier):
    return {
        "High": "#dc2626",
        "Medium": "#eab308",
        "Low": "#22c55e",
    }.get(tier, "#94a3b8")


def train_prediction_model(df):
    x = df[FEATURE_COLUMNS].copy()
    y = df["Risk_Level"].copy()

    numeric_features = [
        "Hour",
        "Day",
        "Month",
        "Is_Weekend",
        "Latitude",
        "Longitude",
        "Crime_Severity",
    ]
    categorical_features = ["Area", "Crime_Type", "DayOfWeek"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=120,
                    max_depth=12,
                    min_samples_leaf=4,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x)[:, 1]

    scored_df = df.copy()
    scored_df["Predicted_Risk"] = model.predict(x)
    scored_df["Predicted_Risk_Probability"] = probabilities
    scored_df["Predicted_Risk_Tier"] = scored_df["Predicted_Risk_Probability"].apply(
        risk_tier_from_probability
    )
    scored_df["Predicted_Risk_Label"] = scored_df["Predicted_Risk"].map(
        {1: "High Risk", 0: "Low Risk"}
    )

    return {
        "model": model,
        "model_name": "Random Forest",
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["Low Risk", "High Risk"],
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "scored_data": scored_df,
    }


def detect_hotspots(scored_df, top_n=4):
    hotspots = (
        scored_df.groupby("Area")
        .agg(
            crime_count=("Area", "size"),
            predicted_risk=("Predicted_Risk_Probability", "mean"),
            latitude=("Latitude", "mean"),
            longitude=("Longitude", "mean"),
            peak_hour=("Hour", lambda s: int(s.mode().iloc[0])),
        )
        .reset_index()
    )

    hotspots["hotspot_score"] = (
        hotspots["crime_count"] * 0.65 + hotspots["predicted_risk"] * 100 * 0.35
    )
    hotspots["risk_tier"] = hotspots["predicted_risk"].apply(risk_tier_from_probability)
    hotspots["risk_band"] = hotspots["risk_tier"]
    hotspots["risk_color"] = hotspots["risk_tier"].apply(risk_color_from_tier)

    hotspots = hotspots.sort_values(
        ["hotspot_score", "crime_count"], ascending=False
    ).reset_index(drop=True)
    return hotspots.head(top_n)


def predict_crime_risk(model, prepared_df, area, hour, crime_type):
    area_rows = prepared_df.loc[prepared_df["Area"] == area]
    if area_rows.empty:
        raise ValueError(f"Selected area '{area}' not found in dataset.")

    area_reference = area_rows.iloc[0]
    default_day_name = prepared_df["DayOfWeek"].mode().iloc[0]
    default_day = int(prepared_df["Day"].median())
    default_month = int(prepared_df["Month"].mode().iloc[0])
    is_weekend = int(default_day_name in ["Saturday", "Sunday"])

    payload = {
        "Hour": int(hour),
        "Day": default_day,
        "Month": default_month,
        "Is_Weekend": is_weekend,
        "Latitude": float(area_reference["Latitude"]),
        "Longitude": float(area_reference["Longitude"]),
        "Crime_Severity": int(area_rows["Crime_Severity"].median()),
        "Area": area,
        "Crime_Type": crime_type,
        "DayOfWeek": default_day_name,
    }

    sample = pd.DataFrame([payload])
    probability = float(model.predict_proba(sample)[0][1])
    risk_tier = risk_tier_from_probability(probability)

    return {
        "area": area,
        "hour": int(hour),
        "crime_type": crime_type,
        "predicted_probability": probability,
        "risk": risk_tier,
        "predicted_label": f"{risk_tier} Risk",
        "reference_latitude": payload["Latitude"],
        "reference_longitude": payload["Longitude"],
    }
