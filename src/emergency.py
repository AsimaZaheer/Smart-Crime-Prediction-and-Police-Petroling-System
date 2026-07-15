from .config import EMERGENCY_SPEED_KMH, POLICE_UNITS
from .routing import find_best_route


def find_emergency_response(graph, target_area):
    best_response = None

    for unit in POLICE_UNITS:
        route, distance_km = find_best_route(graph, unit["station"], target_area)
        eta_minutes = (distance_km / EMERGENCY_SPEED_KMH) * 60 if EMERGENCY_SPEED_KMH else 0

        candidate = {
            "unit_id": unit["unit_id"],
            "station": unit["station"],
            "target_area": target_area,
            "route": route,
            "distance_km": round(distance_km, 2),
            "eta_minutes": round(eta_minutes, 1),
        }

        if best_response is None or candidate["distance_km"] < best_response["distance_km"]:
            best_response = candidate

    return best_response
