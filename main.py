from src.global_navigation.dijkstra import global_path_find, display_global_path
from src.global_navigation.extract_segments import extract_segments

def main(image_path):
    # Extract segments from the image
    segments, S, G = extract_segments(image_path)

    # Run Path finder's algorithm
    path, explored, operation_count = global_path_find(segments, S, G, "A*")

    # Display the results
    display_global_path(segments, S, G, path, explored, operation_count, image_path, algo="A*")


if __name__ == "__main__":
    main(image_path="src/global_navigation/visibility_graph0.png")
    main(image_path="src/global_navigation/visibility_graph1.png")
    main(image_path="src/global_navigation/visibility_graph2.png")
    main(image_path="src/global_navigation/visibility_graph3.png")
    main(image_path="src/global_navigation/visibility_graph4.png")