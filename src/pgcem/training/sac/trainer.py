"""The SAC training loop: imagine from fresh start states, then update (docs/algorithms.md §2).

One iteration is one round of the §2 pseudocode: # SAMPLE START, # RELABEL GOAL and # IMAGINE
into the replay buffer (`_collect_data`), then `sac.updates_per_iteration` agent updates
(`_update`). The outer loop, logging and checkpoints come from `training.base.trainer`.
"""

from __future__ import annotations

import collections
import os

import numpy as np
import omegaconf
import stable_worldmodel as swm
import torch
from sklearn import preprocessing
from stable_worldmodel.wm import lewm

from pgcem import data
from pgcem import world_model as world_model_lib
from pgcem.agents.sac import agent as sac_agent
from pgcem.environments.base import env as base_env
from pgcem.evaluation import evaluate
from pgcem.planning import agent_solver
from pgcem.training import imagination, replay_buffer, rewards
from pgcem.training.base import trainer


class SACTrainer(trainer.BaseTrainer):
    """Trains the goal-conditioned SAC agent inside the frozen LeWM.

    Training is skipped until the buffer holds one batch. The replay buffer is not
    checkpointed: after a resume it refills from new imagined rollouts.

    Validation plays the same `training.validation.num_episodes` episodes every time, drawn
    once from the validation split, so its scores compare across iterations.

    Args:
        config: The experiment config (`configs/train_sac/`).
        run_directory: This run's output directory.
        agent: The SAC agent to train.
        world_model: The frozen LeWM.
        environment: The task, for its decision states and for validation episodes.
        dataset: The offline dataset start states and hindsight goals come from.
        normalizers: The z-scoring normalizers from `data.fit_normalizers`.
        episode_splits: From `data.split_episodes`: imagination starts only from `train`,
            validation only from `validation`; `test` is never touched during training.
        rng: NumPy source of start states and goal offsets.
        generator: Torch source of the policy's noise.

    Attributes:
        agent: The SAC agent being trained.
    """

    def __init__(
        self,
        config: omegaconf.DictConfig,
        run_directory: str,
        agent: sac_agent.SACAgent,
        world_model: lewm.LeWM,
        environment: base_env.Environment,
        dataset: swm.data.HDF5Dataset,
        normalizers: dict[str, preprocessing.StandardScaler],
        episode_splits: dict[str, np.ndarray],
        rng: np.random.Generator,
        generator: torch.Generator,
    ) -> None:
        super().__init__(config=config, run_directory=run_directory)
        self.agent = agent
        self._world_model = world_model
        self._environment = environment
        self._dataset = dataset
        self._normalizers = normalizers
        self._episode_splits = episode_splits
        self._rng = rng
        self._generator = generator
        self._image_transform = world_model_lib.make_image_transform(config.world_model.image_size)
        self._history_size = config.world_model.history_size  # h
        self._action_block = config.world_model.action_block
        self._replay_buffer = replay_buffer.ReplayBuffer(
            capacity=config.sac.replay_capacity,
            latent_dim=config.world_model.latent_dim,
            history_size=self._history_size,
            action_dim=self._action_block * environment.primitive_action_dim,  # A
            device=config.device,
        )

        validation_config = config.training.validation
        if validation_config.every > 0:
            self._validation_episodes, self._validation_start_steps = (
                evaluate.sample_evaluation_episodes(
                    dataset,
                    episode_indices=episode_splits["validation"],
                    num_episodes=validation_config.num_episodes,
                    goal_offset_steps=validation_config.goal_offset_steps,
                    rng=rng,
                )
            )
            self._validation_world = environment.make_world(
                num_envs=validation_config.num_episodes,
                max_episode_steps=2 * validation_config.eval_budget,  # as lewm/eval.py
                image_size=config.world_model.image_size,
            )

    def _collect_data(self, iteration: int) -> dict[str, float]:
        """One imagination round into the replay buffer.

        # SAMPLE START and # RELABEL GOAL with `data.sample_start_and_goal_rows`, encoded into
        decision states; # IMAGINE with `imagination.imagine_transitions`.

        Args:
            iteration: The current iteration, from 1.

        Returns:
            `mean_reward`, `mean_initial_goal_distance` and `mean_final_goal_distance` (d(z, z_g)
            at the rollout's start and d(ẑ, z_g) at its end), `buffer_size`.
        """
        imagination_config = self.config.imagination
        dataset_config = self.config.dataset

        # SAMPLE START, RELABEL GOAL
        start_rows, goal_rows = data.sample_start_and_goal_rows(
            dataset=self._dataset,
            episode_indices=self._episode_splits["train"],
            num_samples=imagination_config.num_start_states,
            min_goal_offset_steps=dataset_config.min_goal_offset_steps,
            max_goal_offset_steps=dataset_config.max_goal_offset_steps,
            rng=self._rng,
        )
        pixels = data.load_pixels(
            dataset=self._dataset,
            rows=start_rows,
            history_size=self._history_size,
            action_block=self._action_block,
            transform=self._image_transform,
        )  # o_{t−h+1:t}, (B, h, 3, 224, 224)
        action_history = data.load_action_history(
            dataset=self._dataset,
            rows=start_rows,
            history_size=self._history_size,
            action_block=self._action_block,
            action_normalizer=self._normalizers["action"],
        )  # a_{t−h+1:t−1}, (B, h − 1, A)
        goal_pixels = data.load_pixels(
            dataset=self._dataset,
            rows=goal_rows,
            history_size=1,  # the goal is one frame
            action_block=self._action_block,
            transform=self._image_transform,
        )  # o_g, (B, 1, 3, 224, 224)
        with torch.no_grad():
            decision_states = self._environment.decision_state_from_dataset(
                world_model=self._world_model,
                pixels=pixels.to(self.device),
                action_history=action_history.to(self.device),
                goal_pixels=goal_pixels.to(self.device),
            )

        # IMAGINE
        transitions = imagination.imagine_transitions(
            world_model=self._world_model,
            agent=self.agent,
            decision_states=decision_states,
            num_steps=imagination_config.rollout_length,
            generator=self._generator,
        )
        self._replay_buffer.add(transitions)

        num_start_states = len(start_rows)
        initial_goal_distances = rewards.latent_distance(
            decision_states.latents, decision_states.goal_latents
        )  # d(z_t, z_g), (B,)
        final_goal_distances = rewards.latent_distance(
            transitions.next_latents[-num_start_states:], decision_states.goal_latents
        )  # d(ẑ_{t+T_I}, z_g), (B,)
        collection_stats = {
            "mean_reward": transitions.rewards.mean().item(),
            "mean_initial_goal_distance": initial_goal_distances.mean().item(),
            "mean_final_goal_distance": final_goal_distances.mean().item(),
            "buffer_size": float(len(self._replay_buffer)),
        }
        return collection_stats

    def _update(self, iteration: int) -> dict[str, float]:
        """`sac.updates_per_iteration` calls of `SACAgent.update` on replay minibatches.

        Args:
            iteration: The current iteration, from 1.

        Returns:
            The agent's update metrics, averaged over the iteration's updates.
        """
        num_updates = self.config.sac.updates_per_iteration
        metric_sums: collections.defaultdict[str, float] = collections.defaultdict(float)
        for _ in range(num_updates):
            batch = self._replay_buffer.sample(
                batch_size=self.config.sac.batch_size, generator=self._generator
            )
            update_metrics = self.agent.update(batch=batch, generator=self._generator)
            self._global_step += 1
            for name, value in update_metrics.items():
                metric_sums[name] += value
        mean_metrics = {name: total / num_updates for name, total in metric_sums.items()}
        return mean_metrics

    def _should_skip_training(self) -> bool:
        """True until the replay buffer holds `sac.batch_size` transitions."""
        is_buffer_short = len(self._replay_buffer) < self.config.sac.batch_size
        return is_buffer_short

    def _state_dict(self) -> dict[str, object]:
        """The agent's state (`SACAgent.state_dict`) and both random generators' states."""
        state = {
            "agent": self.agent.state_dict(),
            "rng": self._rng.bit_generator.state,
            "generator": self._generator.get_state(),
        }
        return state

    def _load_state_dict(self, state: dict[str, object]) -> None:
        """Restore what `_state_dict` saved.

        Args:
            state: The trainer state from a checkpoint.
        """
        self.agent.load_state_dict(state["agent"])
        self._rng.bit_generator.state = state["rng"]
        self._generator.set_state(state["generator"].cpu())  # loaded onto the device; needs CPU

    def _validate(self, iteration: int) -> dict[str, float]:
        """Validate with `evaluation.evaluate.evaluate_policy`, the same path as test time.

        Plays `training.validation.num_episodes` real episodes acting with `agent.act` (the
        agent alone, no planning, through `planning.agent_solver.AgentSolver`), scored by
        `environment.metrics`.

        Args:
            iteration: The current iteration.

        Returns:
            The environment's metrics, e.g. `success_rate` and Push-T's position error.
        """
        validation_config = self.config.training.validation
        solver = agent_solver.AgentSolver(
            world_model=self._world_model,
            environment=self._environment,
            agent=self.agent,
            history_size=self._history_size,
            device=self.config.device,
        )
        policy = swm.policy.WorldModelPolicy(
            solver=solver,
            config=swm.PlanConfig(
                horizon=1,  # one block per decision: the agent acts, nothing is planned
                receding_horizon=1,
                action_block=self._action_block,
                warm_start=False,
            ),
            process=self._normalizers,
            transform={"pixels": self._image_transform, "goal": self._image_transform},
        )
        self._validation_world.set_policy(policy)  # a fresh policy: no actions left over
        validation_metrics = evaluate.evaluate_policy(
            world=self._validation_world,
            environment=self._environment,
            dataset=self._dataset,
            episode_indices=self._validation_episodes,
            start_steps=self._validation_start_steps,
            goal_offset_steps=validation_config.goal_offset_steps,
            eval_budget=validation_config.eval_budget,
            output_directory=None,
            save_videos=False,
        )
        return validation_metrics

    @property
    def selection_metric(self) -> str:
        """`environment.metrics.selection_metric`."""
        selection_metric = self._environment.metrics.selection_metric
        return selection_metric

    @property
    def is_higher_better(self) -> bool:
        """`environment.metrics.is_higher_better`."""
        is_higher_better = self._environment.metrics.is_higher_better
        return is_higher_better


def load_trained_agent(
    run_directory: str, checkpoint_name: str, action_dim: int, device: str
) -> tuple[sac_agent.SACAgent, omegaconf.DictConfig]:
    """Rebuild a trained agent from one of a training run's checkpoints, for evaluation.

    The networks are built from the config the checkpoint saved, so their sizes, h and c are
    the run's own, not retyped.

    Args:
        run_directory: The training run's directory (`outputs/train_sac/<experiment>/<time>/`).
        checkpoint_name: The checkpoint file in it, e.g. `checkpoint_best.pt`.
        action_dim: A.
        device: Where the agent runs.

    Returns:
        The agent with the checkpoint's weights, and the training run's resolved config.
    """
    checkpoint = torch.load(os.path.join(run_directory, checkpoint_name), map_location=device)
    run_config = omegaconf.OmegaConf.create(checkpoint["config"])
    agent = sac_agent.make_agent(config=run_config, action_dim=action_dim, device=device)
    agent.load_state_dict(checkpoint["trainer_state"]["agent"])
    return agent, run_config
