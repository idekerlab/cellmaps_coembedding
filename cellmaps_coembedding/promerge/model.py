# Compatibility imports for the original promerge.model API.

from .base_model import BaseCoEmbed
from .estimators import (
    CLUB,
    LOG2PI,
    MINE,
)
from .layers import (
    Recalibrate,
    make_mlp,
)
from .query_model import QueryCoEmbed
