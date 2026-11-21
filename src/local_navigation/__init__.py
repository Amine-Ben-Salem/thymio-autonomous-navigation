"""Local navigation: obstacle avoidance with the Thymio proximity sensors. See README.md."""
from .config import LocalNavConfig
from .local_navigator import AVOIDING, IDLE, LEFT, RIGHT, LocalCommand, LocalNavigator, bearing_to

__all__ = ["LocalNavConfig", "LocalNavigator", "LocalCommand", "bearing_to",
           "IDLE", "AVOIDING", "LEFT", "RIGHT"]
