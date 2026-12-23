"""More deep-RL algorithms from sb3-contrib as VietQuant agents (``[drl]`` extra).

Building an agent from this module (or calling :func:`register`) adds five algorithms to
:mod:`vietquant.rl.sb3` (its ``ALGOS``, defaults and ``AGENT_CLASSES`` tables), so
:func:`vietquant.rl.sb3.train_sb3` accepts them and the :class:`vietquant.rl.sb3.SB3Agent`
machinery (training loop, ``to_dict`` / ``Agent.from_dict`` / ``save`` / ``load_sb3``, the
single-thread torch guard during training and loading, observation normalisation, masked
``act``) applies unchanged.  Nothing heavy is imported until an agent is built, trained or
run.

========================  ==========================================  =======================
agent                     algorithm                                   actions
========================  ==========================================  =======================
``sb3:qrdqn``             Quantile-regression DQN (Dabney et al.      discrete
                          2018): the Q-function is a set of return
                          quantiles, which models the *distribution*
                          of returns, not only its mean
``sb3:recurrent_ppo``     PPO with an LSTM policy (sb3-contrib), for   discrete / continuous
                          partially observed markets
``sb3:trpo``              Trust-region policy optimisation (Schulman   discrete / continuous
                          et al. 2015)
``sb3:ars``               Augmented random search (Mania, Guy & Recht  discrete / continuous
                          2018): derivative-free hill climbing on the
                          weights of a *linear* policy (an MLP with
                          ``policy_kwargs={"net_arch": [...]}``)
``sb3:tqc``               Truncated quantile critics (Kuznetsov et     continuous
                          al. 2020): SAC with distributional critics
                          and truncated target quantiles to curb
                          overestimation
========================  ==========================================  =======================

Notes specific to these algorithms:

* **Recurrent PPO is stateful.**  ``act`` carries the LSTM hidden state from call to call, so
  the agent must be told when an episode starts: ``agent.reset_state()``, or wrap the
  environment with :func:`notify_reset` (``compare_policies`` / ``evaluate_policy`` then
  work correctly, and :class:`vietquant.rl.tune.RLObjective` does this itself).  Without a
  reset the hidden state leaks across episodes (stale memory, never look-ahead).  The state is
  not part of ``to_dict``.  Training uses SB3's own episode-boundary handling.
* **ARS** trains by evaluating ``2 * n_delta`` perturbed policies for whole episodes per
  update, so ``learn(episodes=n)`` stops at the first update boundary after ``n`` episodes and
  may report up to ``2 * n_delta * n_eval_episodes - 1`` more.  ``normalize_reward`` is not
  meaningful for it.
* **QR-DQN** ``act(explore=True)`` samples from a softmax of the quantile means; greedy
  actions use the mean over quantiles.  ``agent.quantiles(observation)`` returns the learned
  return quantiles ``{action: [q_1 .. q_N]}`` (at fractions ``(2i - 1) / 2N``).
* Defaults are small and fast (see ``EXTRA_DEFAULTS``); override with ``algo_kwargs``.

The environments are simulations: results say nothing about tradable performance.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vietquant.distribution import extra_install_command
from vietquant.rl import sb3
from vietquant.rl.agents import Agent
from vietquant.rl.core import Env, Wrapper
from vietquant.rl.sb3 import SB3Agent
from vietquant.rl.spaces import Box, Discrete

__all__ = [
    "AGENT_CLASSES",
    "EXTRA_ALGOS",
    "EXTRA_DEFAULTS",
    "SB3ARS",
    "SB3TQC",
    "SB3TRPO",
    "SB3QRDQN",
    "SB3RecurrentPPO",
    "available",
    "notify_reset",
    "register",
]

_THIS = "vietquant.rl.sb3_extra"

#: algorithm -> (module, class, action kinds), same shape as ``sb3.ALGOS``.
EXTRA_ALGOS: dict[str, tuple[str, str, tuple[type, ...]]] = {
    "qrdqn": ("sb3_contrib", "QRDQN", (Discrete,)),
    "recurrent_ppo": (_THIS, "SmallRecurrentPPO", (Discrete, Box)),
    "trpo": ("sb3_contrib", "TRPO", (Discrete, Box)),
    "ars": (_THIS, "LinearARS", (Discrete, Box)),
    "tqc": ("sb3_contrib", "TQC", (Box,)),
}
#: Small, fast defaults merged under the user's ``algo_kwargs``.
EXTRA_DEFAULTS: dict[str, dict[str, Any]] = {
    "qrdqn": {
        "learning_starts": 200,
        "buffer_size": 50_000,
        "batch_size": 64,
        "train_freq": 4,
        "target_update_interval": 250,
        "exploration_fraction": 0.4,
    },
    "recurrent_ppo": {"n_steps": 128, "batch_size": 64, "n_epochs": 4},
    "trpo": {"n_steps": 128, "batch_size": 64},
    "ars": {"n_delta": 8},
    "tqc": {"learning_starts": 200, "buffer_size": 50_000, "batch_size": 64},
}


def available(algo: str | None = None) -> bool:
    """Whether the packages for ``algo`` (all five when ``None``) are installed."""
    names = [algo] if algo is not None else list(EXTRA_ALGOS)
    if any(n not in EXTRA_ALGOS for n in names):
        return False
    needed = ("torch", "gymnasium", "numpy", "stable_baselines3", "sb3_contrib")
    return all(importlib.util.find_spec(m) is not None for m in needed)


# ---------------------------------------------------------------------------- lazy classes
def __getattr__(name: str) -> Any:
    """Build the sb3-contrib subclasses on first use so importing stays light."""
    if name == "SmallRecurrentPPO":
        from sb3_contrib import RecurrentPPO

        class SmallRecurrentPPO(RecurrentPPO):  # type: ignore[misc]
            """RecurrentPPO with ``MlpLstmPolicy`` and a 32-unit LSTM unless told otherwise."""

            def __init__(self, policy: Any, env: Any, **kwargs: Any) -> None:
                if policy == "MlpPolicy":
                    policy = "MlpLstmPolicy"
                    kwargs["policy_kwargs"] = {
                        "lstm_hidden_size": 32,
                        **(kwargs.get("policy_kwargs") or {}),
                    }
                super().__init__(policy, env, **kwargs)

        globals()[name] = SmallRecurrentPPO
        return SmallRecurrentPPO
    if name == "LinearARS":
        from sb3_contrib import ARS

        class LinearARS(ARS):  # type: ignore[misc]
            """ARS with the paper's linear policy by default and per-step callback locals.

            ``evaluate_policy`` hands each step's ``rewards`` / ``dones`` to the callback;
            forwarding them lets the generic episode collector of ``SB3Agent`` work.
            """

            def __init__(self, policy: Any, env: Any, **kwargs: Any) -> None:
                if policy == "MlpPolicy":
                    has_arch = "net_arch" in (kwargs.get("policy_kwargs") or {})
                    policy = "MlpPolicy" if has_arch else "LinearPolicy"
                super().__init__(policy, env, **kwargs)

            def _trigger_callback(
                self, _locals: Any, _globals: Any, callback: Any, n_envs: Any
            ) -> None:
                callback.update_locals({"rewards": _locals["rewards"], "dones": _locals["dones"]})
                super()._trigger_callback(_locals, _globals, callback, n_envs)

        globals()[name] = LinearARS
        return LinearARS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------- agents
class _ExtraAgent(SB3Agent):
    """``SB3Agent`` for an sb3-contrib algorithm: checks the packages before anything else."""

    def __init__(self, observation_space: Box, action_space: Discrete | Box, **params: Any) -> None:
        if not available(self.algo):
            raise ValueError(
                f"deep-RL algorithm {self.algo!r} needs sb3-contrib, stable-baselines3 and "
                f"torch; {extra_install_command('drl')}"
            )
        register()  # train_sb3 / SB3Agent resolve the algorithm through sb3's tables
        super().__init__(observation_space, action_space, **params)


class SB3QRDQN(_ExtraAgent):
    """Quantile-regression DQN (``sb3:qrdqn``); discrete actions."""

    name = "sb3:qrdqn"
    algo = "qrdqn"

    def _scores(self, obs: Any) -> Any:
        import torch

        policy = self._model.policy
        tensor, _ = policy.obs_to_tensor(obs)
        with torch.no_grad():
            values = policy.quantile_net(tensor).mean(dim=1)
        return values[0].double().cpu().numpy()

    def quantiles(self, observation: Sequence[float]) -> dict[int, list[float]]:
        """The learned return quantiles per action at ``observation``."""
        import torch

        self._need_model()
        obs = self._prepare(observation)
        policy = self._model.policy
        tensor, _ = policy.obs_to_tensor(obs)
        with torch.no_grad():
            out = policy.quantile_net(tensor)[0].double().cpu().numpy()  # (N, actions)
        return {a: [float(v) for v in out[:, a]] for a in range(out.shape[1])}


class SB3TRPO(_ExtraAgent):
    """Trust-region policy optimisation (``sb3:trpo``)."""

    name = "sb3:trpo"
    algo = "trpo"


class SB3TQC(_ExtraAgent):
    """Truncated quantile critics (``sb3:tqc``); continuous actions with finite bounds."""

    name = "sb3:tqc"
    algo = "tqc"


class SB3ARS(_ExtraAgent):
    """Augmented random search (``sb3:ars``); linear policy unless ``net_arch`` is given."""

    name = "sb3:ars"
    algo = "ars"

    def __init__(self, observation_space: Box, action_space: Discrete | Box, **params: Any) -> None:
        if params.get("normalize_reward"):
            raise ValueError("normalize_reward is not meaningful for ars")
        super().__init__(observation_space, action_space, **params)

    def _scores(self, obs: Any) -> Any:
        import torch

        policy = self._model.policy
        tensor, _ = policy.obs_to_tensor(obs)
        with torch.no_grad():
            features = policy.extract_features(tensor, policy.features_extractor)
            values = policy.action_net(features)
        return values[0].double().cpu().numpy()


class SB3RecurrentPPO(_ExtraAgent):
    """PPO with an LSTM policy (``sb3:recurrent_ppo``); see the module notes on resets."""

    name = "sb3:recurrent_ppo"
    algo = "recurrent_ppo"

    def __init__(self, observation_space: Box, action_space: Discrete | Box, **params: Any) -> None:
        super().__init__(observation_space, action_space, **params)
        self._lstm: Any = None
        self._episode_start = True

    def reset_state(self) -> None:
        """Forget the LSTM memory: call at the start of every episode."""
        self._lstm = None
        self._episode_start = True

    def _train(self, *args: Any, **kwargs: Any) -> Any:
        self.reset_state()
        return super()._train(*args, **kwargs)

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> Any:
        """Greedy (or sampled) action; advances the hidden state by one step."""
        import numpy as np
        import torch

        model = self._need_model()
        obs = self._prepare(observation)
        policy = model.policy
        tensor, _ = policy.obs_to_tensor(obs)
        if self._lstm is None:
            zero = torch.zeros(policy.lstm_hidden_state_shape, dtype=torch.float32)
            self._lstm = (zero, zero.clone())
        starts = torch.tensor([1.0 if self._episode_start else 0.0], dtype=torch.float32)
        policy.set_training_mode(False)
        with torch.no_grad():
            dist, new_state = policy.get_distribution(tensor, self._lstm, starts)
            self._lstm = (new_state[0].detach(), new_state[1].detach())
            self._episode_start = False
            space = self.action_space
            if isinstance(space, Box):
                if mask is not None:
                    raise ValueError("action masks apply to discrete actions only")
                raw = dist.get_actions(deterministic=not explore).cpu().numpy().reshape(-1)
                if policy.squash_output:
                    raw = policy.unscale_action(raw)
                return space.clip([float(v) for v in raw])
            logits = dist.distribution.logits[0].double().cpu().numpy()
        allowed = None
        if mask is not None:
            if len(mask) != space.n:
                raise ValueError(f"mask must have {space.n} entries")
            allowed = np.asarray([bool(m) for m in mask], dtype=bool)
            if not allowed.any():
                raise ValueError("mask allows no action")
        if explore:
            return self._sample(logits, allowed)
        if allowed is not None:
            logits = np.where(allowed, logits, -np.inf)
        return int(np.argmax(logits))


AGENT_CLASSES: dict[str, type[SB3Agent]] = {
    cls.name: cls for cls in (SB3QRDQN, SB3RecurrentPPO, SB3TRPO, SB3ARS, SB3TQC)
}


def register() -> None:
    """Add the algorithms to :mod:`vietquant.rl.sb3`'s tables (idempotent; runs on import)."""
    sb3.ALGOS.update(EXTRA_ALGOS)
    for algo, defaults in EXTRA_DEFAULTS.items():
        sb3._DEFAULTS.setdefault(algo, defaults)
    sb3.AGENT_CLASSES.update(AGENT_CLASSES)


# ---------------------------------------------------------------------------- reset hook
class _NotifyReset(Wrapper):
    def __init__(self, env: Env, callback: Callable[[], None]) -> None:
        super().__init__(env)
        self._callback = callback

    def reset(self, seed: int | None = None, options: Mapping[str, Any] | None = None) -> Any:
        self._callback()
        return self.env.reset(seed=seed, options=options)


def notify_reset(env: Env, callback: Callable[[], None] | Agent) -> Env:
    """``env`` wrapped so that every ``reset`` first calls ``callback`` (or ``agent.reset_state``).

    Use with stateful agents: ``evaluate_policy(notify_reset(env, agent), agent.policy(), ...)``.
    """
    hook = callback if callable(callback) and not isinstance(callback, Agent) else None
    if hook is None:
        hook = getattr(callback, "reset_state", None)
    if not callable(hook):
        raise ValueError("callback must be callable or an agent with reset_state()")
    return _NotifyReset(env, hook)
