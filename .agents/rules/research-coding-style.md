---
paths:
  - "**/*.py"
  - "**/*.yaml"
---

# Research coding style

This is research code. A reader should be able to hold a file in one hand and the spec in the other
and match them line by line. The spec is `docs/algorithms.md` (equations and pseudocode) and
`docs/notation.md` (every symbol and its code name), plus the papers they cite. Base style is the
[Google Python Style Guide](https://google.github.io/styleguide/pyguide.html); this file wins where
it is more specific. Ruff checks formatting, import order, docstring presence and annotations; the
rest is on you.

Apply it to new code and to any function you modify (bring the whole function into line). Don't
reformat code you aren't otherwise changing.

## The spec docs

- Read `docs/notation.md` and the relevant section of `docs/algorithms.md` before implementing a
  formula. Use the code names listed there.
- When you introduce a symbol, add its row to `docs/notation.md` in the same change. When the
  method changes, update `docs/algorithms.md` in the same change.
- If a symbol you need isn't defined, ask or add it; don't invent notation silently.

## Naming

- Name a thing for what it is, not its math symbol: `discount`, not `gamma`; `num_samples`, not
  `n`; `elite_actions`, not `top_k`. The symbol goes beside the name (see Math cross-reference).
  Papers reuse symbols, so the symbol alone is ambiguous.
- Keep a symbol name only when it is the literature's standard hyperparameter name (`gae_lambda`).
- Every word in a name must rule out a sibling that exists. Add `predicted_` / `realized_`,
  `mean_` / `q90_`, `normalized_` only when there is something to confuse it with.

| Math | Too short | Right | Too long |
|---|---|---|---|
| κ | `kappa` | `huber_threshold` | `huber_quadratic_to_linear_switch_threshold` |
| ẑ_{t+H} | `z` | `predicted_final_latents` | `predicted_latent_states_at_planning_horizon` |

- `num_` for counts, `is_` / `has_` for booleans, plurals for collections and batched tensors,
  `x_to_y` for mappings. Sizes are spelled out (`batch_size`); their letters (`B`, `N`) appear only
  in docstrings and shape comments.
- Single-letter indices are fine when they are the formula's subscripts (`k` in `Σ_k γ^k r_{t+k}`).
- Abbreviations: only `num`, `max`, `min`, `env`, `obs`, `rng`, `mlp`, `q10`/`q50`/`q90`, and those
  listed in `docs/notation.md`. Otherwise spell it out: `index` not `idx`, `config` not `cfg`,
  `learning_rate` not `lr`, `temperature` not `temp`.

## Math cross-reference

- Write symbols in Unicode exactly as the spec does: `π_φ(a | z, z_g)`, `γ^k`, `min(Q₁, Q₂)`. No
  ASCII variants (`pi_phi`, `Q_min`).
- Symbols go in four places:
  1. The docstring of a function that implements a formula states the formula, with its equation
     number from `docs/algorithms.md`: `(Eq. 3)`.
  2. Each `Args:` / `Returns:` / `Attributes:` entry for a spec quantity opens with its symbol:
     `discount: γ, the per-block discount.`
  3. Dataclass fields and `self.` attributes get a trailing symbol comment:
     `num_elites: int = 30  # K`.
  4. A local holding a spec quantity gets a trailing comment at its first assignment, with its
     shape if it is a tensor: `costs = ...  # C, (B, N)`.
- Algorithm phases get upper-case comments matching the pseudocode labels in `docs/algorithms.md`:
  `# SAMPLE`, `# EVALUATE`, `# REFIT`.
- Cite the paper when implementing its equation: `(SAC; Haarnoja et al., 2018)`.
- Where the code knowingly departs from the spec, mark the line:
  `# DEVIATION: clamp log σ to [−5, 2]; the spec leaves it unbounded.` If the method itself
  changes, update `docs/algorithms.md` instead.

## Docstrings and types

- Google style, ruff-checked. Private helpers get one too unless they are a trivial one-liner.
- Tensors state their shape in the spec's dimension letters (`Shape (B, N, H, A).`) and their dtype
  when it isn't float32.
- A class docstring holds `Args:` for `__init__` and `Attributes:` for every public field; keep the
  trailing symbol comments on the fields too.
- `Callable` states its signature: `Callable[[torch.Tensor], torch.Tensor]`, never bare.
- `Any` only when deliberate, with `# noqa: ANN401` and the reason.
- Annotate a local only when the right side doesn't show the type: `returns: list[float] = []`.

## Imports

- Import modules, never classes or functions: `import dataclasses` then `@dataclasses.dataclass`;
  `import torch` then `torch.Tensor`. Exempt: `typing`, `collections.abc`, `__future__`.
- Alias only for standard abbreviations (`np`, `F`, `plt`, `pd`) or to avoid a clash. When a
  module's name is also a variable name in the file, add `_lib`:
  `from planning import critic as critic_lib`, then `critic = critic_lib.TwinCritic(...)`.

## Returns

A `return` takes only a name, a tuple of names, an attribute, a literal or `None`. Compute into a
named variable first, so the symbol comment has a place to go.

```python
# No
return (log_probabilities * temperature - min_q_values).mean()

# Yes
actor_loss = (log_probabilities * temperature - min_q_values).mean()  # L_π
return actor_loss
```

## Configs and runs

- Each experiment is one OmegaConf YAML file that lists every field with its value. No `defaults:`
  list, no base config to inherit from. One file shows the whole experiment, and diffing two
  configs shows exactly what changed.
- Every hyperparameter lives in the config, never as a literal in code. Its comment gives the
  symbol and where the value comes from: `discount: 0.99  # γ, SAC paper Table 1` or `# tuned`.
- Seed once, at the entry point, from the config's `seed`. Functions that sample take an
  `rng: np.random.Generator` or `generator: torch.Generator` argument; no global `np.random.*`,
  `random.*` or `torch.manual_seed` calls below the entry point.
- Each run writes to its own new directory, never into an existing one, and saves there: the
  resolved config, the git commit (and whether the tree was dirty), and its results.

## Training code

- Losses are plain functions with every input and hyperparameter as an argument. Use an
  `nn.Module` only for learnable parameters, device-following buffers, or state across steps.
- Keep the weighted sum of losses as its own line in the training step, not inside a helper.
- Inside a loss: torch ops only, no NumPy, no Python loops over the batch, no `.item()`.
- Prefer a `torch.nn.functional` built-in when it computes the spec's formula exactly. Call it
  with `reduction="none"` and reduce explicitly, so the averaging matches the spec.
- Put a frozen pretrained model in `eval()` and `requires_grad_(False)` right after loading, and
  keep its parameters out of every optimizer.

## Call sites and comments

- Calls to this repo's functions with more than one argument use keywords:
  `plan(latent=latent, goal_latent=goal_latent)`. Library calls whose argument order isn't
  obvious do too. Single-argument calls and familiar tensor ops stay positional.
- A comment carries a symbol, a shape or a reason, never a restatement of the name:
  `self.num_samples = num_samples  # N`, not `# Number of samples`.
- When you change code, fix every comment and docstring it made wrong. A stale comment is a bug.
- Loggers are `_logger = logging.getLogger(__name__)`. Module constants are `UPPER_CASE`
  (`_UPPER_CASE` if module-private); no mutable globals.

## Worked example

```python
def planning_objective(
    predicted_rewards: torch.Tensor,
    terminal_q_values: torch.Tensor,
    discount: float,
) -> torch.Tensor:
    """Critic-scored planning objective for guided CEM (Eq. 10).

    J = Σ_{k=0}^{H-1} γ^k r_{t+k} + γ^H min(Q₁, Q₂)(ẑ_{t+H}, a_{t+H}, z_g)

    Args:
        predicted_rewards: r_{t+k}, the latent-progress reward of each block. Shape (B, N, H).
        terminal_q_values: min(Q₁, Q₂) at the end of each candidate plan. Shape (B, N).
        discount: γ, the per-block discount.

    Returns:
        J for each candidate plan. Shape (B, N).
    """
    horizon = predicted_rewards.shape[-1]  # H
    discounts = discount ** torch.arange(horizon, device=predicted_rewards.device)  # γ^k, (H,)
    discounted_returns = (discounts * predicted_rewards).sum(dim=-1)  # Σ γ^k r_{t+k}, (B, N)
    objective = discounted_returns + discount**horizon * terminal_q_values  # J, (B, N)
    return objective
```
