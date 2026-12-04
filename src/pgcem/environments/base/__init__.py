"""The contract every environment package follows.

An environment lives in `environments/<name>/` with one module per concept, each implementing the
class in the same-named module here:

- `env.py`: the `Environment`, wrapping the stable-worldmodel gymnasium environment.
- `obs.py`: the `Observation` the agent sees (pixels plus anything else the env reports).
- `state.py`: the simulator `State`, used to reset episodes and to judge success.
- `decision_state.py`: the `DecisionState` the planner and policy act on, in latent space.
- `metrics.py`: the `EpisodeMetrics` that score finished episodes, for validation and test.

Register the new environment in `environments/__init__.py` so configs can name it.
"""
