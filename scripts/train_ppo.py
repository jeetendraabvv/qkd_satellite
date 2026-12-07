"""Train the PPO scheduler and evaluate it on the held-out episodes.

Training uses the training geometry (60 days) with ERA5 weather from
2005-2018, or the synthetic cloud model when --train-weather synthetic is
given.  Evaluation always uses the held-out geometry with ERA5 weather from
2019-2024, on exactly the episodes that scripts/e3_baselines.py scores the
baselines on, so the two result files are paired episode for episode.

Ablations (--ablate):
    none          full model
    no_block      remove the open-block features from the observation
    no_forecast   remove the cloud forecast from the observation
    no_shaping    remove the shaping term from the reward
    myopic        discount factor 0

Run:
    python scripts/train_ppo.py --seed 0
    python scripts/train_ppo.py --seed 0 --ablate no_block
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.common import (EVAL_SEED0, RESULTS, TABLES, build_env,   # noqa: E402
                            setup, summarize, _jsonable)
from scripts.e8_sensitivity import CONDITIONS                        # noqa: E402
from src.baselines import run_policy                                 # noqa: E402

ABLATIONS = ("none", "no_block", "no_forecast", "no_shaping", "myopic")

# Conditions the trained policy is also scored on WITHOUT retraining.
TRANSFER = ("lag_3h", "lag_6h", "noise_0.30", "synthetic", "all_passes",
            "month_jul", "horizon_72h")


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--network", default="india")
    ap.add_argument("--month", type=int, default=1)
    ap.add_argument("--slew", type=float, default=1.0)
    ap.add_argument("--hours", type=float, default=24.0,
                    help="accounting horizon of a block = episode length")
    ap.add_argument("--train-weather", default="era5",
                    choices=("era5", "synthetic"))
    ap.add_argument("--ablate", default="none", choices=ABLATIONS)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--stay-bias", type=float, default=3.0,
                    help="logit added to the STAY action at initialisation")
    ap.add_argument("--no-transfer", action="store_true")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
    torch.set_num_threads(args.threads)

    tag = args.tag or (f"ppo_{args.network}_m{args.month}_{args.train_weather}"
                       f"_{args.ablate}" + (f"_h{args.hours:.0f}" if args.hours != 24 else "")
                       + f"_seed{args.seed}")
    over = dict(network=args.network, month=args.month, slew=args.slew,
                episode_hours=args.hours,
                observe_block_state=(args.ablate != "no_block"),
                observe_forecast=(args.ablate != "no_forecast"),
                shaping_beta=0.0 if args.ablate == "no_shaping" else 0.30)
    s_train = setup(split="train", weather=args.train_weather, **over)
    s_eval = setup(split="test", weather="era5", **over)

    def env_fn(rank):
        def _f():
            e = build_env(s_train)
            e._rng = np.random.default_rng(args.seed * 1000 + rank)
            return e
        return _f

    vec = VecMonitor(DummyVecEnv([env_fn(i) for i in range(args.n_envs)]))
    model = PPO(
        "MlpPolicy", vec,
        learning_rate=3e-4, n_steps=1024, batch_size=512, n_epochs=10,
        gamma=0.0 if args.ablate == "myopic" else 0.999,
        gae_lambda=0.95, ent_coef=0.003, clip_range=0.2,
        policy_kwargs=dict(net_arch=[256, 256]),
        seed=args.seed, verbose=0, device="cpu",
    )
    # A uniform initial policy retargets on N/(N+1) of all steps, never locks,
    # and sees an identically zero reward.  Biasing STAY makes the starting
    # policy behave like a static tracker.
    with torch.no_grad():
        model.policy.action_net.bias[0] += args.stay_bias

    class CurveLogger(BaseCallback):
        def __init__(self):
            super().__init__()
            self.rows = []

        def _on_step(self):
            buf = self.model.ep_info_buffer
            if buf and self.num_timesteps % 8192 < self.training_env.num_envs:
                self.rows.append((int(self.num_timesteps),
                                  float(np.mean([e["r"] for e in buf]))))
            return True

    curve = CurveLogger()
    t0 = time.time()
    model.learn(total_timesteps=args.steps, progress_bar=False, callback=curve)
    train_s = time.time() - t0
    model_path = os.path.join(RESULTS, "models", tag)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    print(f"[{tag}] trained in {train_s/60:.1f} min", flush=True)

    def ppo_policy(e, t):
        return int(model.predict(e._obs(), deterministic=True)[0])

    seeds = [EVAL_SEED0 + i for i in range(args.episodes)]

    def evaluate(s):
        env = build_env(s)
        return [_jsonable(run_policy(env, ppo_policy, seed=sd, absolute=False))
                for sd in seeds]

    runs = evaluate(s_eval)
    out = {"args": vars(args), "tag": tag, "setup_train": s_train,
           "setup_eval": s_eval, "train_seconds": train_s,
           "learning_curve": curve.rows, "result": summarize(runs)}

    # --- cost of one decision, split into its parts --------------------------
    env = build_env(s_eval)
    env.reset(seed=seeds[0])
    obs_t, fwd_t, step_t, n = 0.0, 0.0, 0.0, 0
    done = False
    while not done:
        a = time.perf_counter()
        o = env._obs()
        b = time.perf_counter()
        act = int(model.predict(o, deterministic=True)[0])
        c = time.perf_counter()
        _, _, done, _, _ = env.step(act)
        d = time.perf_counter()
        obs_t, fwd_t, step_t, n = obs_t + b - a, fwd_t + c - b, step_t + d - c, n + 1
    out["timing"] = {
        "cpu": cpu_name(), "threads": args.threads, "decisions": n,
        "observation_ms": obs_t / n * 1e3, "policy_forward_ms": fwd_t / n * 1e3,
        "simulator_step_ms": step_t / n * 1e3,
        "policy_parameters": int(sum(p.numel() for p in
                                     model.policy.mlp_extractor.policy_net.parameters())
                                 + sum(p.numel() for p in
                                       model.policy.action_net.parameters())),
    }

    if args.ablate == "none" and not args.no_transfer:
        out["transfer"] = {}
        for name in TRANSFER:
            s = setup(**{**over, **CONDITIONS[name], "split": "test"})
            out["transfer"][name] = summarize(evaluate(s))

    r = out["result"]
    print(f"[{tag}] key/day {r['distilled_bits']['mean']:.4e}  "
          f"handovers {r['handovers']['mean']:.1f}  "
          f"forward {out['timing']['policy_forward_ms']:.3f} ms", flush=True)
    path = os.path.join(TABLES, f"{tag}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"written: {path}")


if __name__ == "__main__":
    main()
