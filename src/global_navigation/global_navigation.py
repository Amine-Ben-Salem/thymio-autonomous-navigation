import numpy as np

class GlobalNavigation:
    def __init__(self, path, tolerance=10):
        self.path = path
        self.index = 1
        self.tolerance = tolerance

    def get_target(self, current_pos):
        while self.index < len(self.path):
            target = self.path[self.index]

            distance = np.linalg.norm(np.array(current_pos) - np.array(target))

            if distance > self.tolerance:
                break

            self.index += 1

        if self.index >= len(self.path):
            return None

        return self.path[self.index]