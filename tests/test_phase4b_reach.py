"""Phase 4B: micro-goal reach and local actuator learning."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from environments.base import Environment
from environments.reach import ReachEnv
from kernel.sockets import ENV_OUTPUT, KERNEL_WORKBENCH
from main import config_from_protocol, load_protocol, simulate
from organism import Organism
from organism.config import FeatureFlags, tiny_config
from storage.hashing import complete_state_hash
from substrate.plasticity import PlasticityConfig
from substrate.sphere import NeuralSphere


def test_reach_moves_and_reports_progress_not_reward():
    env = ReachEnv(seed=0, input_size=4, length=8, max_step=0.2, reach_radius=0.05)
    env.reset()
    toward = env.target - env.pos
    toward = toward / torch.linalg.vector_norm(toward).clamp(min=1e-8)
    before = env._dist()
    events = env.receive(toward)
    assert events[0].payload is not None
    assert "progress" in events[0].data
    assert "reward" not in events[0].data
    assert events[0].data["progress"] > 0
    assert env._dist() < before
    away = -toward
    mid = env._dist()
    env.receive(away)
    assert env._dist() >= mid - 1e-6


def test_reach_has_no_reward_api():
    env = ReachEnv(seed=1, input_size=4, length=4)
    env.reset()
    assert not hasattr(env, "reward")
    assert not hasattr(env, "utility")
    org = Organism(tiny_config(1))
    assert not hasattr(org.kernel, "reward")
    assert not hasattr(org.kernel, "goal")


def test_simulate_uses_last_output_only_for_reach():
    class CountEnv(Environment):
        name = "count"
        one_action_per_step = True

        def __init__(self) -> None:
            super().__init__(seed=0, input_size=4)
            self.n_receive = 0
            self.last_payload = None

        def reset(self):
            self.t = 0
            self._done = False
            self.n_receive = 0
            return torch.tensor([1.0, 0.0, 0.0, 0.0])

        def observe(self):
            if self.t >= 2:
                self._done = True
                return None
            return torch.tensor([1.0, 0.0, 0.0, 0.0])

        def receive(self, output):
            self.n_receive += 1
            self.last_payload = output.detach().clone()
            self.t += 1
            return []

    org = Organism(tiny_config(2))
    env = CountEnv()
    simulate(org, env, ticks=2, inner=6)
    assert env.n_receive == 2


def test_defaults_leave_actuator_identity():
    org = Organism(tiny_config(3))
    out = org.output_module
    n = out.n_points
    before = out.W_act[ENV_OUTPUT].detach().clone()
    assert torch.allclose(before, torch.eye(n))
    org.inject(torch.tensor([0.4, -0.2, 0.1, 0.0]))
    org.run_ticks(8)
    assert torch.equal(out.W_act[ENV_OUTPUT], before)
    assert out._plasticity.config.lr_goal_actuator == 0.0
    assert out._plasticity.config.actuator_exploration == 0.0


def test_exploration_is_only_on_env_output():
    cfg = PlasticityConfig(enabled=True, lr_pred=0.0, actuator_exploration=0.2, actuator_action_dims=2)
    gen = torch.Generator().manual_seed(0)
    from kernel.permissions import Field, Origin

    sphere = NeuralSphere(
        1,
        "Output",
        4,
        field=Field.OUTER,
        origin=Origin.BOOTSTRAP,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=gen,
        plasticity=cfg,
        emission_threshold=0.0,
    )
    sphere.ensure_actuator(ENV_OUTPUT)
    sphere.ensure_actuator(KERNEL_WORKBENCH)
    sphere.H = torch.tensor([0.3, -0.1, 0.2, 0.0])
    y_env = sphere.payload_for(ENV_OUTPUT)
    y_wb = sphere.payload_for(KERNEL_WORKBENCH)
    assert not torch.equal(y_env, y_wb)
    assert torch.allclose(y_wb, sphere.H)
    assert sphere._act_eps is not None
    assert float(sphere._act_eps[2:].abs().sum()) == pytest.approx(0.0)


def test_progress_update_changes_only_env_output_head():
    cfg = PlasticityConfig(
        enabled=True,
        lr_pred=0.0,
        lr_goal_actuator=0.5,
        actuator_exploration=0.0,
        max_delta=1.0,
    )
    gen = torch.Generator().manual_seed(1)
    from kernel.permissions import Field, Origin

    sphere = NeuralSphere(
        1,
        "Output",
        4,
        field=Field.OUTER,
        origin=Origin.BOOTSTRAP,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=gen,
        plasticity=cfg,
        emission_threshold=0.0,
    )
    sphere.ensure_actuator(ENV_OUTPUT)
    sphere.ensure_actuator(KERNEL_WORKBENCH)
    h = torch.tensor([1.0, 0.0, 0.0, 0.0])
    eps = torch.tensor([0.2, 0.0, 0.0, 0.0])
    sphere._act_H = h
    sphere._act_eps = eps
    w_wb = sphere.W_act[KERNEL_WORKBENCH].detach().clone()
    w_env = sphere.W_act[ENV_OUTPUT].detach().clone()
    sphere.apply_actuator_progress(1.0)
    assert torch.equal(sphere.W_act[KERNEL_WORKBENCH], w_wb)
    assert not torch.equal(sphere.W_act[ENV_OUTPUT], w_env)
    # s>0 and ε[0]>0 should increase W[0,0] given H[0]=1.
    assert float(sphere.W_act[ENV_OUTPUT][0, 0]) > float(w_env[0, 0])


def test_frozen_and_random_arms_do_not_update_w_act():
    flags = FeatureFlags(plasticity=True)
    frozen = Organism(
        tiny_config(
            4,
            flags=flags,
            plasticity=PlasticityConfig(
                enabled=True,
                lr_pred=0.001,
                lr_goal_actuator=0.0,
                actuator_exploration=0.0,
                actuator_action_dims=2,
            ),
        )
    )
    random = Organism(
        tiny_config(
            4,
            flags=flags,
            plasticity=PlasticityConfig(
                enabled=True,
                lr_pred=0.001,
                lr_goal_actuator=0.0,
                actuator_exploration=0.05,
                actuator_action_dims=2,
            ),
        )
    )
    env_f = ReachEnv(seed=4, input_size=4, length=6, max_step=0.1)
    env_r = ReachEnv(seed=4, input_size=4, length=6, max_step=0.1)
    w_f = frozen.output_module.W_act[ENV_OUTPUT].detach().clone()
    w_r = random.output_module.W_act[ENV_OUTPUT].detach().clone()
    simulate(frozen, env_f, ticks=6, inner=3)
    simulate(random, env_r, ticks=6, inner=3)
    assert torch.equal(frozen.output_module.W_act[ENV_OUTPUT], w_f)
    assert torch.equal(random.output_module.W_act[ENV_OUTPUT], w_r)


def test_adaptive_arm_updates_w_act():
    flags = FeatureFlags(plasticity=True)
    org = Organism(
        tiny_config(
            5,
            flags=flags,
            plasticity=PlasticityConfig(
                enabled=True,
                lr_pred=0.001,
                lr_goal_actuator=0.001,
                actuator_exploration=0.05,
                actuator_action_dims=2,
            ),
        )
    )
    before = org.output_module.W_act[ENV_OUTPUT].detach().clone()
    env = ReachEnv(seed=5, input_size=4, length=12, max_step=0.1)
    simulate(org, env, ticks=12, inner=4)
    after = org.output_module.W_act[ENV_OUTPUT]
    assert not torch.equal(after, before)


def test_exploration_twins_match(tmp_path: Path):
    flags = FeatureFlags(plasticity=True)
    cfg_kw = dict(
        flags=flags,
        plasticity=PlasticityConfig(
            enabled=True,
            lr_pred=0.001,
            lr_goal_actuator=0.001,
            actuator_exploration=0.05,
            actuator_action_dims=2,
        ),
    )
    a = Organism(tiny_config(7, **cfg_kw))
    b = Organism(tiny_config(7, **cfg_kw))
    env_a = ReachEnv(seed=7, input_size=4, length=5)
    env_b = ReachEnv(seed=7, input_size=4, length=5)
    simulate(a, env_a, ticks=5, inner=3)
    simulate(b, env_b, ticks=5, inner=3)
    assert complete_state_hash(a.kernel) == complete_state_hash(b.kernel)
    ckpt = tmp_path / "act.pt"
    a.checkpoint(ckpt)
    restored = Organism(tiny_config(7, **cfg_kw))
    restored.restore(ckpt)
    assert complete_state_hash(a.kernel) == complete_state_hash(restored.kernel)


def test_v2_006_protocols_keep_lr_pred_and_defaults_differ():
    f = config_from_protocol(load_protocol(Path("experiments") / "v2-006-F.yaml"))
    r = config_from_protocol(load_protocol(Path("experiments") / "v2-006-R.yaml"))
    a = config_from_protocol(load_protocol(Path("experiments") / "v2-006-A.yaml"))
    assert f.plasticity.lr_pred == 0.001
    assert r.plasticity.lr_pred == 0.001
    assert a.plasticity.lr_pred == 0.001
    assert f.plasticity.lr_r == 0.0
    assert f.plasticity.lr_goal_actuator == 0.0
    assert f.plasticity.actuator_exploration == 0.0
    assert r.plasticity.lr_goal_actuator == 0.0
    assert r.plasticity.actuator_exploration == 0.05
    assert a.plasticity.lr_goal_actuator == 0.001
    assert a.plasticity.actuator_exploration == 0.05
    assert f.flags.workbench_active is False
    assert a.routing.mode == "fixed"


def test_no_goal_manager_package():
    root = Path(__file__).resolve().parents[1]
    for name in ("goal", "planner", "strategy", "goal_manager"):
        assert not (root / name).exists()


def test_old_phase_simulate_still_forwards_every_output():
    class AllEnv(Environment):
        name = "all"

        def __init__(self) -> None:
            super().__init__(seed=0, input_size=4)
            self.n_receive = 0

        def reset(self):
            self.t = 0
            self._done = False
            return torch.tensor([1.0, 0.0, 0.0, 0.0])

        def observe(self):
            if self.t >= 1:
                self._done = True
                return None
            return torch.tensor([1.0, 0.0, 0.0, 0.0])

        def receive(self, output):
            self.n_receive += 1
            self.t += 1
            return []

    org = Organism(tiny_config(8))
    env = AllEnv()
    simulate(org, env, ticks=1, inner=8)
    assert env.n_receive >= 1
    # Without one_action_per_step, inner emissions are not collapsed to 1.
    assert not getattr(env, "one_action_per_step", False)
