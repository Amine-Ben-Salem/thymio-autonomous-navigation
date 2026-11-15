from src.global_navigation.pathfinding import global_path_find, display_global_path
from src.global_navigation.extract_segments import extract_segments
from src.global_navigation.global_navigation import GlobalNavigation
import numpy as np


def main(image_path):
    # Extract segments from the image
    segments, S, G = extract_segments(image_path)

    # Run Path finder's algorithm
    path, explored, operation_count = global_path_find(segments, S, G, "A*")

    # Display the results
    display_global_path(segments, S, G, path, explored, operation_count, image_path, algo="A*")

    # Initialization of the GlobalNavigation class
    navigation = GlobalNavigation(path) 

    # Initialization of the GlobalNavigation class
    navigation = GlobalNavigation(path)

    # Simulate robot movement
    # Interpolate positions between waypoints
    for start, end in zip(path[:-1], path[1:]):

        for alpha in np.linspace(0, 1, 10):
            current_pos = ((1 - alpha) * np.array(start)+ alpha * np.array(end))
            target_pos = navigation.get_target(current_pos)

            print(f"Current: {current_pos}, Target: {target_pos}")

            display_global_path(segments, S, G, path, explored, operation_count, image_path, algo="A*",
                current_pos=current_pos,
                target_pos=target_pos
            )

    


if __name__ == "__main__":
    main(image_path="src/global_navigation/visibility_graph0.png")
    main(image_path="src/global_navigation/visibility_graph1.png")
    main(image_path="src/global_navigation/visibility_graph2.png")
    main(image_path="src/global_navigation/visibility_graph3.png")
    main(image_path="src/global_navigation/visibility_graph4.png")