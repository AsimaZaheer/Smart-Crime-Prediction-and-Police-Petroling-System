import networkx as nx
from geopy.distance import geodesic

from .config import POLICE_STATIONS


def build_patrol_graph(area_summary):
    graph = nx.Graph()

    for row in area_summary.itertuples(index=False):
        graph.add_node(
            row.Area,
            kind="area",
            pos=(row.latitude, row.longitude),
            crime_count=row.crime_count,
            high_risk_share=row.high_risk_share,
        )

    _connect_nearest_neighbors(graph, node_kind="area", neighbors=3)

    for station_name, coords in POLICE_STATIONS.items():
        graph.add_node(
            station_name,
            kind="station",
            pos=(coords["lat"], coords["lon"]),
            crime_count=0,
            high_risk_share=0,
        )

    _connect_stations_to_areas(graph)
    return graph


def find_best_route(graph, start_node, end_node):
    path = nx.astar_path(
        graph,
        start_node,
        end_node,
        heuristic=lambda source, target: _heuristic(graph, source, target),
        weight="weight",
    )

    distance = 0.0
    for source, target in zip(path[:-1], path[1:]):
        distance += graph[source][target]["weight"]

    return path, round(distance, 2)


def _connect_nearest_neighbors(graph, node_kind, neighbors):
    area_nodes = [node for node, data in graph.nodes(data=True) if data["kind"] == node_kind]

    for node in area_nodes:
        origin = graph.nodes[node]["pos"]
        distances = []
        for other in area_nodes:
            if other == node:
                continue
            target = graph.nodes[other]["pos"]
            distances.append((other, _geo_distance(origin, target)))

        for other, distance in sorted(distances, key=lambda item: item[1])[:neighbors]:
            graph.add_edge(node, other, weight=round(distance, 2))


def _connect_stations_to_areas(graph):
    stations = [node for node, data in graph.nodes(data=True) if data["kind"] == "station"]
    areas = [node for node, data in graph.nodes(data=True) if data["kind"] == "area"]

    for station in stations:
        station_pos = graph.nodes[station]["pos"]
        ranked_areas = sorted(
            ((area, _geo_distance(station_pos, graph.nodes[area]["pos"])) for area in areas),
            key=lambda item: item[1],
        )
        for area, distance in ranked_areas[:2]:
            graph.add_edge(station, area, weight=round(distance, 2))


def _heuristic(graph, source, target):
    return _geo_distance(graph.nodes[source]["pos"], graph.nodes[target]["pos"])


def _geo_distance(source_pos, target_pos):
    return geodesic(source_pos, target_pos).kilometers
