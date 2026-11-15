import math
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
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


def display_global_path(segments, S, G, path, explored, operation_count, image_path, algo="Dijkstra", current_pos=None, target_pos=None):
    if path is None:
        print("No path found")
        return

    distance = sum(math.dist(a, b) for a, b in zip(path[:-1], path[1:]))

    print("Shortest path:", path)
    print("Distance:", distance)
    print("Explored nodes:", len(explored))
    print("Operations:", operation_count)

    # Display image
    image = mpimg.imread(image_path)

    plt.figure(figsize=(12, 8))
    plt.imshow(image)

    # Draw shortest path
    x = [point[0] for point in path]
    y = [point[1] for point in path]

    plt.plot(x, y, color="lime", linewidth=3, label=f"{algo} path")

    # Start and goal
    plt.scatter(*S, color="green", s=100, zorder=5, label="Start")
    plt.scatter(*G, color="yellow", s=100, zorder=5, label="Goal")

    # Display current robot position
    if current_pos is not None:
        plt.scatter(*current_pos, color="blue", s=130, zorder=6, label="Current position")

    # Display next waypoint
    if target_pos is not None:
        plt.scatter(*target_pos, color="red", s=150, zorder=7, label="Next waypoint")

        if current_pos is not None:
            plt.plot(
                [current_pos[0], target_pos[0]],
                [current_pos[1], target_pos[1]],
                color="orange", linestyle="--", linewidth=2, label="Target direction"
            )

    plt.title(f"{algo} Global Navigation")
    plt.legend()
    plt.axis("off")
    plt.show()