import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from ipywidgets import interact

from src.global_navigation.pathfinding import global_path_find
from src.global_navigation.extract_segments import extract_segments
from src.global_navigation.global_navigation import GlobalNavigation

def simulate_global_navigation(image_path, algo="A*"):
    import io
    from IPython.display import display

    segments, S, G = extract_segments(image_path)
    path, explored, operations = global_path_find(segments, S, G, algo)

    if path is None or len(path) < 2:
        return

    positions = [
        (1-a)*np.array(s) + a*np.array(e)
        for s, e in zip(path[:-1], path[1:])
        for a in np.linspace(0, 1, 10)
    ] + [np.array(path[-1])]

    nav = GlobalNavigation(path)
    targets = [nav.get_target(p) for p in positions]
    targets = [t if t is not None else G for t in targets]

    # Generate frames without displaying them
    frames = []
    image = mpimg.imread(image_path)
    p = np.array(path)

    for pos, target in zip(positions, targets):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(image)
        ax.plot(p[:, 0], p[:, 1], "b-", lw=2)
        ax.plot(*pos, "go", ms=10, label="Robot")
        ax.plot(*target, "ro", ms=10, label="Target")
        ax.set_title(f"Global Navigation - {algo}")
        ax.legend()
        ax.axis("off")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        frames.append(buf.getvalue())
        plt.close(fig)

    # One image, updated by the slider
    viewer = widgets.Image(value=frames[0], format="png")
    slider = widgets.IntSlider(
        min=0, max=len(frames)-1,
        value=0, description="Step:",
        continuous_update=True
    )

    slider.observe(
        lambda change: setattr(viewer, "value", frames[change["new"]]),
        names="value"
    )

    display(widgets.VBox([slider, viewer]))