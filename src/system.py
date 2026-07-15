from pathlib import Path

from .assignment import assign_police_units
from .analytics import build_dashboard_data, generate_hotspot_map
from .config import DATASET_PATH, OUTPUT_DIR, TOP_HOTSPOTS
from .data_pipeline import load_and_prepare_dataset, summarize_areas
from .emergency import find_emergency_response
from .forecasting import build_forecasts
from .ml_pipeline import detect_hotspots, predict_crime_risk, train_prediction_model
from .routing import build_patrol_graph


def run_system(csv_path=None, top_hotspots=TOP_HOTSPOTS):
    dataset_path = Path(csv_path) if csv_path else DATASET_PATH

    prepared_df = load_and_prepare_dataset(dataset_path)
    area_summary = summarize_areas(prepared_df)

    ml_result = train_prediction_model(prepared_df)
    scored_df = ml_result["scored_data"]
    hotspot_df = detect_hotspots(scored_df, top_n=top_hotspots)

    graph = build_patrol_graph(area_summary)
    hotspot_records = hotspot_df.to_dict(orient="records")
    assignments = assign_police_units(graph, hotspot_records)
    dashboard_data = build_dashboard_data(scored_df, hotspot_df)
    heatmap_file = generate_hotspot_map(hotspot_df)
    plotly_map_file = str(OUTPUT_DIR / "crime_hotspots_plotly.html")
    emergency_response = (
        find_emergency_response(graph, hotspot_records[0]["Area"]) if hotspot_records else None
    )
    forecasts = build_forecasts(prepared_df)

    summary_text = _build_summary_text(
        dataset_path=dataset_path,
        prepared_df=prepared_df,
        model_name=ml_result["model_name"],
        accuracy=ml_result["accuracy"],
        precision=ml_result["precision"],
        recall=ml_result["recall"],
        f1_score=ml_result["f1_score"],
        classification_report=ml_result["classification_report"],
        confusion_matrix=ml_result["confusion_matrix"],
        hotspot_records=hotspot_records,
        assignments=assignments,
        forecasts=forecasts,
    )

    return {
        "dataset_path": str(dataset_path),
        "prepared_data": prepared_df,
        "scored_data": scored_df,
        "area_summary": area_summary,
        "hotspots": hotspot_df,
        "graph": graph,
        "model": ml_result["model"],
        "model_name": ml_result["model_name"],
        "assignments": assignments,
        "accuracy": ml_result["accuracy"],
        "precision": ml_result["precision"],
        "recall": ml_result["recall"],
        "f1_score": ml_result["f1_score"],
        "classification_report": ml_result["classification_report"],
        "confusion_matrix": ml_result["confusion_matrix"],
        "dashboard_data": dashboard_data,
        "heatmap_file": heatmap_file,
        "plotly_map_file": plotly_map_file,
        "emergency_response": emergency_response,
        "forecasts": forecasts,
        "prediction_options": {
            "areas": sorted(prepared_df["Area"].dropna().unique().tolist()),
            "crime_types": sorted(prepared_df["Crime_Type"].dropna().unique().tolist()),
            "hours": list(range(24)),
        },
        "summary_text": summary_text,
    }


def predict_incident(csv_path=None, area=None, hour=None, crime_type=None):
    result = run_system(csv_path=csv_path)
    return predict_crime_risk(
        model=result["model"],
        prepared_df=result["prepared_data"],
        area=area,
        hour=hour,
        crime_type=crime_type,
    )


def _build_summary_text(
    dataset_path,
    prepared_df,
    model_name,
    accuracy,
    precision,
    recall,
    f1_score,
    classification_report,
    confusion_matrix,
    hotspot_records,
    assignments,
    forecasts,
):
    lines = [
        "SMART POLICE PATROL SYSTEM",
        f"Dataset: {dataset_path}",
        f"Total Records: {len(prepared_df)}",
        "",
        "MODEL EVALUATION METRICS",
        f"Model: {model_name}",
        f"Accuracy: {accuracy:.2%}",
        f"Precision: {precision:.2%}",
        f"Recall: {recall:.2%}",
        f"F1-score: {f1_score:.2%}",
        f"Confusion Matrix: {confusion_matrix}",
        "",
        "Classification Report:",
        classification_report,
        "",
        "Detected Hotspots:",
    ]

    for index, hotspot in enumerate(hotspot_records, start=1):
        risk_tier = hotspot.get("risk_tier", hotspot.get("risk_band", "Unknown"))
        lines.append(
            (
                f"{index}. {hotspot['Area']} | Crimes: {int(hotspot['crime_count'])} | "
                f"Risk: {risk_tier} | Probability: {hotspot['predicted_risk']:.0%} | "
                f"Peak Hour: {hotspot['peak_hour']}:00"
            )
        )

    lines.extend(["", "Police Assignment:"])
    for item in assignments:
        route_text = " -> ".join(item["route"])
        lines.append(
            (
                f"{item['unit_id']} from {item['station']} assigned to {item['hotspot']} | "
                f"Distance: {item['distance_km']:.2f} km | Route: {route_text}"
            )
        )

    lines.extend(["", f"Forecast Summary ({forecasts['method']}):"])
    ensemble_24h = forecasts["next_24_hours"]["ensemble"]
    for _, row in ensemble_24h.head(5).iterrows():
        lines.append(
            f"{row['timestamp']:%Y-%m-%d %H:%M} -> Predicted Crimes: {row['predicted_crimes']:.2f}"
        )

    return "\n".join(lines)
