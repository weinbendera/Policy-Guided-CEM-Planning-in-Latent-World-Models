"""The SAC training loop: imagine from fresh start states, then update (docs/algorithms.md §2).

One iteration is one round of the §2 pseudocode: # SAMPLE START, # RELABEL GOAL and # IMAGINE
into the replay buffer (`_collect_data`), then `sac.updates_per_iteration` agent updates
(`_update`). The outer loop, logging and checkpoints come from `training.base.trainer`.
"""

from __future__ import annotations

import collections

import numpy as np
import omegaconf
import stable_worldmodel as swm
import torch
from sklearn import preprocessing
from stable_worldmodel.wm import lewm

from pgcem import data
from pgcem.agents.sac import agent as sac_agent
from pgcem.environments.base import decision_state as base_decision_state
from pgcem.environments.base import env as base_env
from pgcem.evaluation import evaluate
from pgcem.planning import policy as policy_lib
from pgcem.planning import solver as solver_lib
from pgcem.training import imagination, replay_buffer
from pgcem.training import rewards as rewards_lib
from pgcem.training.base import trainer


class SACTrainer(trainer.BaseTrainer):
    """Trains the goal-conditioned SAC agent inside the frozen LeWM.

    Training is skipped until the buffer holds one batch. The replay buffer is not
    checkpointed: after a resume it refills from new imagined rollouts.

    Start states are encoded by indexing `frame_latents`, the frozen encoder's z for every
    dataset frame (`data.load_or_encode_frame_latents`): the same latents as encoding the
    frames here, without reading them (each random frame read costs about 0.1 s).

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
        frame_latents: z of every dataset row, on the CPU. Shape (num_rows, D).
        rng: NumPy source of start states and goal offsets.
        generator: Torch source of the policy's noise.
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
        frame_latents: torch.Tensor,
        rng: np.random.Generator,
        generator: torch.Generator,
    ) -> None:
        super().__init__(config=config, run_directory=run_directory)
        self.agent = agent
        self.world_model = world_model
        self.environment = environment
        self.dataset = dataset
        self.normalizers = normalizers
        self.episode_splits = episode_splits
        self.frame_latents = frame_latents  # z per dataset row, (num_rows, D)
        self.rng = rng
        self.generator = generator
        self.history_size = config.world_model.history_size  # h
        self.action_block = config.world_model.action_block
        action_dim = environment.primitive_action_dim * self.action_block  # A
        self.replay_buffer = replay_buffer.ReplayBuffer(
            capacity=config.sac.replay_capacity,
            latent_dim=config.world_model.latent_dim,
            history_size=self.history_size,
            action_dim=action_dim,
            device=config.device,
        )
        validation_config = config.training.validation
        if validation_config.every > 0:
            # Drawn once, so every validation plays the same episodes.
            self.validation_episodes, self.validation_start_steps = (
                evaluate.sample_evaluation_episodes(
                    dataset=dataset,
                    episode_indices=episode_splits["validation"],
                    num_episodes=validation_config.num_episodes,
                    goal_offset_steps=validation_config.goal_offset_steps,
                    rng=rng,
                )
            )
            self.validation_world = environment.make_world(
                num_envs=validation_config.num_episodes,
                max_episode_steps=2 * validation_config.eval_budget,
                image_size=config.world_model.image_size,
                seed=config.seed,
            )

    def _sample_decision_states(self) -> base_decision_state.DecisionState:
        """# SAMPLE START and # RELABEL GOAL: training-split windows with hindsight goals.

        Returns:
            Decision states with their goal latents z_g (batch: `num_start_states`).
        """
        dataset_config = self.config.dataset
        start_rows, goal_rows = data.sample_start_and_goal_rows(
            dataset=self.dataset,
            episode_indices=self.episode_splits["train"],
            num_samples=self.config.imagination.num_start_states,
            min_goal_offset_steps=dataset_config.min_goal_offset_steps,
            max_goal_offset_steps=dataset_config.max_goal_offset_steps,
            rng=self.rng,
        )
        frame_rows, _ = data.history_rows(
            dataset=self.dataset,
            rows=start_rows,
            history_size=self.history_size,
            action_block=self.action_block,
        )
        action_history = data.load_action_history(
            dataset=self.dataset,
            rows=start_rows,
            history_size=self.history_size,
            action_block=self.action_block,
            action_normalizer=self.normalizers["action"],
        )
        decision_states = base_decision_state.DecisionState(
            latent_history=self.frame_latents[torch.from_numpy(frame_rows)].to(self.device),
            action_history=action_history.to(self.device),
            goal_latents=self.frame_latents[torch.from_numpy(goal_rows)].to(self.device),
        )
        return decision_states

    def _collect_data(self, iteration: int) -> dict[str, float]:
        """One imagination round into the replay buffer.

        # SAMPLE START and # RELABEL GOAL with `data.sample_start_and_goal_rows`, encoded into
        decision states; # IMAGINE with `imagination.imagine_transitions`.

        Args:
            iteration: The current iteration, from 1.

        Returns:
            `mean_reward`, `mean_initial_goal_distance` and `mean_final_goal_distance` (d(z, z_g)
            at the rollout's start and end), `buffer_size`.
        """
        decision_states = self._sample_decision_states()
        num_start_states = decision_states.goal_latents.shape[0]
        transitions = imagination.imagine_transitions(
            world_model=self.world_model,
            agent=self.agent,
            decision_states=decision_states,
            num_steps=self.config.imagination.rollout_length,
            reward_kind=self.config.reward.kind,
            distance_scale=self.config.reward.distance_scale,
            generator=self.generator,
        )
        self.replay_buffer.add(transitions)
        initial_goal_distances = rewards_lib.latent_distance(
            latents=decision_states.latents, goal_latents=decision_states.goal_latents
        )
        final_goal_distances = rewards_lib.latent_distance(  # d(ẑ_{t+T_I}, z_g), (B,)
            latents=transitions.next_latents[-num_start_states:],
            goal_latents=transitions.goal_latents[-num_start_states:],
        )
        collection_stats = {
            "mean_reward": transitions.rewards.mean().item(),
            "mean_initial_goal_distance": initial_goal_distances.mean().item(),
            "mean_final_goal_distance": final_goal_distances.mean().item(),
            "buffer_size": float(len(self.replay_buffer)),
        }
        return collection_stats

    def _update(self, iteration: int) -> dict[str, float]:
        """`sac.updates_per_iteration` calls of `SACAgent.update` on replay minibatches.

        Args:
            iteration: The current iteration, from 1.

        Returns:
            The agent's update metrics, averaged over the iteration's updates.
        """
        metric_sums: dict[str, float] = collections.defaultdict(float)
        num_updates = self.config.sac.updates_per_iteration
        for _ in range(num_updates):
            batch = self.replay_buffer.sample(
                batch_size=self.config.sac.batch_size, generator=self.generator
            )
            for name, value in self.agent.update(batch=batch, generator=self.generator).items():
                metric_sums[name] += value
            self._global_step += 1
        update_metrics = {name: total / num_updates for name, total in metric_sums.items()}
        return update_metrics

    def _should_skip_training(self) -> bool:
        """True until the replay buffer holds `sac.batch_size` transitions."""
        should_skip = len(self.replay_buffer) < self.config.sac.batch_size
        return should_skip

    def _state_dict(self) -> dict[str, object]:
        """The agent's state (`SACAgent.state_dict`) and both random generators' states."""
        state = {
            "agent": self.agent.state_dict(),
            "rng_state": self.rng.bit_generator.state,
            "generator_state": self.generator.get_state(),
        }
        return state

    def _load_state_dict(self, state: dict[str, object]) -> None:
        """Restore what `_state_dict` saved.

        Args:
            state: The trainer state from a checkpoint.
        """
        self.agent.load_state_dict(state["agent"])
        self.rng.bit_generator.state = state["rng_state"]
        self.generator.set_state(state["generator_state"].cpu())

    def _validate(self, iteration: int) -> dict[str, float]:
        """Validate with `evaluation.evaluate.evaluate_policy`, the same path as test time.

        Plays `training.validation.num_episodes` real episodes acting with `agent.act` (the
        agent alone, no planning), scored by `environment.metrics`.

        Args:
            iteration: The current iteration.

        Returns:
            The environment's metrics, e.g. `success_rate` and Push-T's position error.
        """
        validation_config = self.config.training.validation
        image_transform = data.image_transform(self.config.world_model.image_size)
        policy = policy_lib.HistoryWorldModelPolicy(
            solver=solver_lib.AgentSolver(
                world_model=self.world_model,
                environment=self.environment,
                agent=self.agent,
                device=self.config.device,
            ),
            config=swm.PlanConfig(**validation_config.planning),
            process=self.normalizers,
            transform={"pixels": image_transform, "goal": image_transform},
            history_keys=self.environment.history_keys,
            history_size=self.history_size,
            action_block=self.action_block,
        )
        self.validation_world.set_policy(policy)
        metrics = evaluate.evaluate_policy(
            world=self.validation_world,
            environment=self.environment,
            dataset=self.dataset,
            episode_indices=self.validation_episodes,
            start_steps=self.validation_start_steps,
            goal_offset_steps=validation_config.goal_offset_steps,
            eval_budget=validation_config.eval_budget,
            output_directory=None,
            save_videos=False,
        )
        return metrics

    @property
    def selection_metric(self) -> str:
        """`environment.metrics.selection_metric`."""
        return self.environment.metrics.selection_metric

    @property
    def is_higher_better(self) -> bool:
        """`environment.metrics.is_higher_better`."""
        return self.environment.metrics.is_higher_better
