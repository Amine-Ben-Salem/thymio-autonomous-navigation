"""Shortest-path algorithms for the visibility graph."""

from heapq import heappush, heappop
import numpy as np

def global_path_find(segments, S, G, algo="Dijkstra"):

    S = tuple(S)
    G = tuple(G)

    # Build graph from segments
    graph = {}

    for A, B in segments:
        A = tuple(A)
        B = tuple(B)

        graph.setdefault(A, []).append(B)
        graph.setdefault(B, []).append(A)

    open_set = []

    g_costs = {S: 0}
    came_from = {}
    explored = set()

    operation_count = 0

    if algo == "Dijkstra":
        heappush(open_set, (0, S))

    if algo == "A*":
        h = np.linalg.norm(np.array(S) - np.array(G))
        heappush(open_set, (h, 0, S))

    while open_set:
        operation_count += 1

        if algo == "Dijkstra":
            current_g_cost, current_pos = heappop(open_set)

        if algo == "A*":
            current_f_cost, current_g_cost, current_pos = heappop(open_set)

        if current_pos in explored:
            continue

        explored.add(current_pos)

        if current_pos == G:
            break

        neighbors = graph.get(current_pos, [])

        for neighbor in neighbors:

            # Euclidean distance
            edge_cost = np.linalg.norm(np.array(current_pos) - np.array(neighbor))

            tentative_g_cost = current_g_cost + edge_cost

            if tentative_g_cost < g_costs.get(neighbor, float("inf")):

                g_costs[neighbor] = tentative_g_cost
                came_from[neighbor] = current_pos

                if algo == "Dijkstra":
                    heappush(open_set, (tentative_g_cost, neighbor))

                if algo == "A*":
                    h_cost = np.linalg.norm(np.array(neighbor) - np.array(G))

                    f_cost = tentative_g_cost + h_cost

                    heappush(open_set, (f_cost, tentative_g_cost, neighbor))

    # Reconstruct path
    if G in explored:
        path = []
        current_pos = G

        while current_pos != S:
            path.append(current_pos)
            current_pos = came_from[current_pos]

        path.append(S)
        path.reverse()

        return path, explored, operation_count

    return None, explored, operation_count