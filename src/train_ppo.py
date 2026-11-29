import argparse
from time import perf_counter

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
import torch

from experiment import BASE_DIR, ProjectData, VARIANTS


def checkpoint_path(variant, seed, steps, model_dir=BASE_DIR / "models"):
    return model_dir / f"{variant}-{seed}-{steps}.zip"


def train(data, variant, seed, steps, *, check=False, model_dir=BASE_DIR / "models", log_dir=BASE_DIR / "logs"):
    if steps < 512 or steps % 512:
        raise ValueError("Use a positive multiple of 512 rollout steps")
    torch.set_num_threads(1)
    path = checkpoint_path(variant, seed, steps, model_dir)
    env = data.make_env(VARIANTS[variant])
    try:
        if check:
            check_env(env, skip_render_check=True)
        model = PPO(
            "MlpPolicy", Monitor(env), learning_rate=3e-4, n_steps=512, batch_size=64,
            n_epochs=10, gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.01,
            seed=seed, device="cpu", tensorboard_log=str(log_dir),
        )
        started = perf_counter()
        model.learn(total_timesteps=steps, tb_log_name=path.stem)
        duration = perf_counter() - started
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save(path)
        print(f"Saved {path.name} ({steps:,} steps, {steps / duration:,.0f} steps/s)", flush=True)
        return model
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Train one PPO ablation variant.")
    parser.add_argument("--variant", choices=VARIANTS, default="candidate")
    parser.add_argument("--seed", type=int, default=1508)
    parser.add_argument("--steps", type=int, default=2048)
    args = parser.parse_args()
    train(ProjectData(), args.variant, args.seed, args.steps, check=True)


if __name__ == "__main__":
    main()
