from environments.base import EnvEvent, Environment
from environments.construction import ConstructionEnv
from environments.cued_mode import CuedModeEnv
from environments.multi_timescale import MultiTimescaleEnv
from environments.reach import ReachEnv
from environments.routing import RoutingEnv
from environments.sequence import SequenceEnv
from environments.signal_prediction import SignalPredictionEnv

ENVIRONMENTS = {
    "signal_prediction": SignalPredictionEnv,
    "cued_mode": CuedModeEnv,
    "multi_timescale": MultiTimescaleEnv,
    "sequence": SequenceEnv,
    "routing": RoutingEnv,
    "construction": ConstructionEnv,
    "reach": ReachEnv,
}


def make_environment(name: str, **kwargs) -> Environment:
    try:
        cls = ENVIRONMENTS[name]
    except KeyError as exc:
        raise KeyError(f"unknown environment {name!r}") from exc
    return cls(**kwargs)


__all__ = [
    "ENVIRONMENTS",
    "CuedModeEnv",
    "ConstructionEnv",
    "EnvEvent",
    "MultiTimescaleEnv",
    "ReachEnv",
    "Environment",
    "RoutingEnv",
    "SequenceEnv",
    "SignalPredictionEnv",
    "make_environment",
]
