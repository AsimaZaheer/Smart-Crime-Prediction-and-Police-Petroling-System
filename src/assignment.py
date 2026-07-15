from .config import POLICE_UNITS
from .routing import find_best_route


def create_police_units():
    return [unit.copy() for unit in POLICE_UNITS]


def assign_police_units(graph, hotspot_records):
    units = create_police_units()
    hotspots = [record for record in hotspot_records]

    distance_lookup = {}
    route_lookup = {}
    for unit in units:
        for hotspot in hotspots:
            route, distance = find_best_route(graph, unit["station"], hotspot["Area"])
            distance_lookup[(unit["unit_id"], hotspot["Area"])] = distance
            route_lookup[(unit["unit_id"], hotspot["Area"])] = route

    best_assignment = {"total_distance": float("inf"), "items": []}

    def backtrack(index, available_units, current_items, current_distance):
        if index == len(hotspots):
            if current_distance < best_assignment["total_distance"]:
                best_assignment["total_distance"] = current_distance
                best_assignment["items"] = [item.copy() for item in current_items]
            return

        hotspot = hotspots[index]
        ranked_units = sorted(
            available_units,
            key=lambda unit: distance_lookup[(unit["unit_id"], hotspot["Area"])],
        )

        for unit in ranked_units:
            distance = distance_lookup[(unit["unit_id"], hotspot["Area"])]
            if current_distance + distance >= best_assignment["total_distance"]:
                continue

            current_items.append(
                {
                    "unit_id": unit["unit_id"],
                    "station": unit["station"],
                    "hotspot": hotspot["Area"],
                    "risk_band": hotspot["risk_band"],
                    "route": route_lookup[(unit["unit_id"], hotspot["Area"])],
                    "distance_km": distance,
                }
            )
            next_units = [item for item in available_units if item["unit_id"] != unit["unit_id"]]
            backtrack(index + 1, next_units, current_items, current_distance + distance)
            current_items.pop()

    backtrack(0, units, [], 0.0)
    return best_assignment["items"]
