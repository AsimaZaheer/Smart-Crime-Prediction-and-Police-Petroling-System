from pathlib import Path

import folium
import pandas as pd
import seaborn as sns
from folium.plugins import HeatMap

try:
    import plotly.express as px
except Exception:  # pragma: no cover
    px = None

from .config import OUTPUT_DIR
from .ml_pipeline import risk_color_from_tier, risk_tier_from_probability


def build_dashboard_data(scored_df, hotspot_df):
    crime_type_distribution = (
        scored_df["Crime_Type"].value_counts().head(10).sort_values(ascending=False)
    )
    crimes_by_month = scored_df.groupby("Month").size().reindex(range(1, 13), fill_value=0)
    crimes_by_hour = scored_df.groupby("Hour").size().reindex(range(24), fill_value=0)
    top_dangerous_areas = (
        hotspot_df[["Area", "crime_count", "risk_tier"]]
        .sort_values("crime_count", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )

    area_hour_heatmap = (
        scored_df.pivot_table(
            index="Area",
            columns="Hour",
            values="Predicted_Risk_Probability",
            aggfunc="mean",
            fill_value=0,
        )
        .sort_index()
    )

    return {
        "crime_type_distribution": crime_type_distribution,
        "crimes_by_month": crimes_by_month,
        "crimes_by_hour": crimes_by_hour,
        "top_dangerous_areas": top_dangerous_areas,
        "area_hour_heatmap": area_hour_heatmap,
        "heatmap_palette": sns.color_palette("RdYlGn_r", as_cmap=True),
    }


def generate_hotspot_map(hotspot_df):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    map_path = OUTPUT_DIR / "crime_hotspots_heatmap.html"
    plotly_path = OUTPUT_DIR / "crime_hotspots_plotly.html"

    if hotspot_df.empty:
        return str(map_path)

    center_lat = hotspot_df["latitude"].mean()
    center_lon = hotspot_df["longitude"].mean()
    folium_map = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles="cartodbpositron")

    legend_html = """
    <div style="position: fixed; bottom: 24px; left: 24px; z-index: 9999;
                background: white; padding: 12px 16px; border-radius: 8px;
                border: 1px solid #cbd5e1; font-family: Segoe UI, sans-serif; font-size: 13px;">
        <b>Crime Risk Legend</b><br>
        <span style="color:#dc2626;">&#9679;</span> Red &rarr; High crime area<br>
        <span style="color:#eab308;">&#9679;</span> Yellow &rarr; Medium crime area<br>
        <span style="color:#22c55e;">&#9679;</span> Green &rarr; Low crime area
    </div>
    """
    folium_map.get_root().html.add_child(folium.Element(legend_html))

    heat_points = hotspot_df[["latitude", "longitude", "hotspot_score"]].values.tolist()
    HeatMap(heat_points, radius=30, blur=20, min_opacity=0.35).add_to(folium_map)

    for row in hotspot_df.itertuples(index=False):
        tier = getattr(row, "risk_tier", risk_tier_from_probability(row.predicted_risk))
        color = getattr(row, "risk_color", risk_color_from_tier(tier))
        folium.CircleMarker(
            location=[row.latitude, row.longitude],
            radius=10,
            popup=(
                f"<b>{row.Area}</b><br>"
                f"Crimes: {int(row.crime_count)}<br>"
                f"Risk: {tier}<br>"
                f"Probability: {row.predicted_risk:.0%}<br>"
                f"Peak Hour: {row.peak_hour}:00"
            ),
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
        ).add_to(folium_map)

    folium_map.save(str(map_path))
    _generate_plotly_hotspot_map(hotspot_df, plotly_path)
    return str(map_path)


def _generate_plotly_hotspot_map(hotspot_df, output_path):
    if px is None:
        return

    map_df = hotspot_df.copy()
    if "risk_tier" not in map_df.columns:
        map_df["risk_tier"] = map_df["predicted_risk"].apply(risk_tier_from_probability)

    figure = px.scatter_mapbox(
        map_df,
        lat="latitude",
        lon="longitude",
        size="crime_count",
        color="risk_tier",
        hover_name="Area",
        hover_data={
            "crime_count": True,
            "predicted_risk": ":.0%",
            "peak_hour": True,
            "latitude": False,
            "longitude": False,
        },
        color_discrete_map={
            "High": "#dc2626",
            "Medium": "#eab308",
            "Low": "#22c55e",
        },
        zoom=10,
        height=620,
        title="Crime Hotspots Map (Plotly)",
    )
    figure.update_layout(mapbox_style="carto-positron", margin={"r": 0, "t": 40, "l": 0, "b": 0})
    figure.write_html(str(output_path))
