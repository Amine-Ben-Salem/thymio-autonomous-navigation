"""Local navigation: go around the cylinder obstacles with the Thymio proximity sensors. See README.md."""
from . import config
from .local_navigator import (ALIGN, AROUND, BACK, IDLE, KIDNAPPED, LEFT, RIGHT, TURN, LocalCommand, LocalNavigator,
                              bearing_to)

__all__ = ["config", "LocalNavigator", "LocalCommand", "bearing_to",
           "IDLE", "TURN", "AROUND", "BACK", "ALIGN", "KIDNAPPED", "LEFT", "RIGHT"]
