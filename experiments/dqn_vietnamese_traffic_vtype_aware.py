"""
DQN experiment with Vietnamese traffic configuration and vehicle-type-aware observation.

This experiment uses the VehicleTypeObservationFunction (Option B) with
heterogeneous vehicle types (75% motorcycles, 20% cars, 5% trucks).

The observation space includes per-lane vehicle counts broken down by type,
allowing the RL agent to learn type-specific traffic signal strategies.
"""

import os
import sys
from pathlib import Path

import gymnasium as gym
from stable_baselines3.dqn.dqn import DQN
from stable_baselines3.common.callbacks import CheckpointCallback


if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

os.environ["LIBSUMO_AS_TRACI"] = "1"
import traci

from sumo_rl import SumoEnvironment
from sumo_rl.environment.observations import VehicleTypeObservationFunction


if __name__ == "__main__":
    env = SumoEnvironment(
        net_file="sumo_rl/nets/2way-single-intersection/single-intersection.net.xml",
        route_file="sumo_rl/nets/2way-single-intersection/single-intersection-vietnamese.rou.xml",
        out_csv_name="outputs/2way-single-intersection/dqn_vietnamese_vtype_aware",
        single_agent=True,
        use_gui=False,
        num_seconds=100000,
        observation_class=VehicleTypeObservationFunction,
    )

    model = DQN(
        env=env,
        policy="MlpPolicy",
        learning_rate=0.001,
        learning_starts=0,
        train_freq=1,
        target_update_interval=500,
        exploration_initial_eps=0.05,
        exploration_final_eps=0.01,
        verbose=1,
    )

    # Create directories for model saving
    checkpoint_dir = Path("models/checkpoints/vietnamese_optionB")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    final_model_dir = Path("models/final")
    final_model_dir.mkdir(parents=True, exist_ok=True)

    # Setup checkpoint callback to save model every 10000 steps
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=str(checkpoint_dir),
        name_prefix="dqn_vietnamese_optionB_vtype",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    print("=" * 80)
    print("Training DQN on Vietnamese Traffic (Option B: Vehicle-Type-Aware Observation)")
    print("=" * 80)
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print("Vehicle types tracked: small_vehicle, medium_vehicle, large_vehicle")
    print(f"Checkpoints will be saved to: {checkpoint_dir}")
    print("=" * 80)

    model.learn(total_timesteps=100000, callback=checkpoint_callback)

    # Save final trained model
    final_model_path = final_model_dir / "dqn_vietnamese_optionB_vtype_100k"
    model.save(final_model_path)

    print("\nTraining completed!")
    print(f"CSV results saved to: outputs/2way-single-intersection/dqn_vietnamese_vtype_aware_conn0_ep*.csv")
    print(f"✓ Final model saved to: {final_model_path}.zip")
    print(f"✓ Checkpoints saved to: {checkpoint_dir}")

    env.close()
