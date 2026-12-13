# Notation

Every symbol used in `docs/algorithms.md` and in code comments, with the name code uses for it.
Add a row when you introduce a symbol. One meaning per symbol: if a paper uses a symbol we already
use for something else, give the new quantity a different symbol here and note it.

`t` counts **action blocks** (one planning step = 5 environment steps), not environment steps.

## Dimensions

| Symbol | Meaning | Code name | Value (Push-T) |
|---|---|---|---|
| B | Batch size: environments during evaluation, states in a SAC minibatch | `batch_size` | |
| N | CEM candidates per iteration | `num_samples` | 300 |
| N_π | Candidates per iteration proposed by the policy (the rest are Gaussian) | `num_policy_samples` | |
| K | CEM elites kept per iteration | `num_elites` | 30 |
| I | CEM iterations per replan | `num_iterations` | 30 |
| H | Planning horizon, in action blocks | `horizon` | 5 |
| D | Latent dimension | `latent_dim` | 192 |
| A | Action-block dimension (frameskip × primitive action dim) | `action_dim` | 10 = 5 × 2 |
| h | Latents in a decision state, the agent's input; the predictor's own context, which imagination and plan scoring grow to, is 3 (`world_model.history_size`) | `history_size` | 3 |

## World model (frozen LeWM)

| Symbol | Meaning | Code name | Shape |
|---|---|---|---|
| o_t | Observation (pixels) | `pixels` | (B, h, 3, 224, 224) |
| o_g | Goal image | `goal_pixels` | (B, 1, 3, 224, 224) |
| Δ | Hindsight goal offset in env steps, U[5, 75] in training | `goal_offset_steps` | 5–75 |
| T_I | Imagined episode length, in action blocks | `rollout_length` | 10 |
| z_t | Encoded latent state | `latents` | (B, D) |
| z_g | Goal latent | `goal_latents` | (B, D) |
| ẑ_{t+k} | Latent predicted by the world model k blocks ahead | `predicted_latents` | (B, N, H, D) |
| a_t | Action block, in z-scored action space | `actions` | (B, A) |
| d(z, z′) | Latent distance used by the reward | `latent_distance` | |

## Planning (CEM)

| Symbol | Meaning | Code name | Shape |
|---|---|---|---|
| μ | CEM mean over action sequences | `action_mean` | (B, H, A) |
| σ | CEM standard deviation. stable-worldmodel names this `var`, but it is a std: it scales the noise and is refit with `.std()` | `action_std` | (B, H, A) |
| σ₀ | Initial CEM std (`var_scale` upstream) | `initial_action_std` | 1.0 |
| a_clip | Bound CEM's candidates are clipped to, ±a_clip z-scored (a variant; none upstream) | `action_clip` | 3.011 or none |
| C | Baseline cost of a candidate plan, Eq. 1 (minimized) | `costs` | (B, N) |
| J | Critic-scored objective of a candidate plan, Eq. 10 (maximized) | `objective` | (B, N) |

## SAC

| Symbol | Meaning | Code name | Shape |
|---|---|---|---|
| r_t | Reward of one action block: latent progress (Eq. 3) or latent distance (Eq. 11), by `reward.kind` | `rewards` | (B,) |
| s | Scale of the latent-distance reward, Eq. 11 | `distance_scale` | 270 |
| γ | Discount per action block | `discount` | |
| π_φ | Goal-conditioned policy with parameters φ | `policy` | |
| μ_φ, σ_φ | Mean and std of the policy's pre-tanh Gaussian | `policy_mean`, `policy_std` | (B, A) |
| c | Action scale: a = c · tanh(u), Eq. 4; the largest \|z-scored action\| in the dataset | `action_scale` | 9.836 |
| ε | Standard normal noise for reparameterized sampling | `noise` | (B, A) |
| u_t | Pre-tanh Gaussian sample, u_t = μ_φ + σ_φ ⊙ ε, Eq. 4 | `pre_tanh_actions` | (B, A) |
| log π_φ(a \| z, z_g) | Log-probability of a squashed action, Eq. 4 | `log_probabilities` | (B,) |
| a′, ã | Policy samples at z_{t+1} (critic target, Eq. 5) and at z_t (actor loss, Eq. 7) | `next_actions`, `sampled_actions` | (B, A) |
| Q₁, Q₂ | Twin critics with parameters θ₁, θ₂ | `critics` | |
| Q̄₁, Q̄₂ | Target critics with parameters θ̄₁, θ̄₂ | `target_critics` | |
| y | Critic target, Eq. 5 | `critic_targets` | (B,) |
| α | SAC entropy temperature (only meaning of α in this project) | `temperature` | |
| ℋ̄ | Target entropy for temperature tuning | `target_entropy` | |
| τ | Polyak rate for target critics (only meaning of τ in this project) | `target_update_rate` | |
| L_Q, L_π, L_α | Critic, actor and temperature losses, Eqs. 6–8 | `critic_loss`, `actor_loss`, `temperature_loss` | scalar |

## Upstream names that clash

- `H` in `lewm/jepa.py` is the number of context frames and also the image height, not our
  planning horizon.
- `var` and `var_scale` in stable-worldmodel's `CEMSolver` are standard deviations (σ, σ₀).
- `topk` and `n_steps` in `CEMSolver` are our K and I.

## Abbreviations

On top of the shared list in `.agents/rules/research-coding-style.md`: `cem`, `sac`, `lewm`, `vit`,
`mpc`.
