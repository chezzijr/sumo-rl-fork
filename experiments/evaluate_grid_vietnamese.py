#!/usr/bin/env python3
"""
Multi-Agent Evaluation Script for Grid Networks with Vietnamese Traffic

This script evaluates trained DQN models on grid networks (2x2, 3x3, 4x4) with
Vietnamese traffic configuration. Each intersection in the grid uses an independent
copy of the same trained model (decentralized control with model sharing).

Features:
- Supports both Option A (standard) and Option B (vehicle-type-aware) observations
- Model sharing: same trained model deployed to all intersections
- Comparison against baselines: fixed timing and random policies
- Comprehensive metrics: average reward, waiting time, throughput per intersection
- Saves evaluation results to CSV files

Usage:
    # Evaluate Option A model on 3x3 grid
    python experiments/evaluate_grid_vietnamese.py \
        --model-path models/final/dqn_vietnamese_optionA_100k.zip \
        --grid-size 3 \
        --observation-mode standard \
        --num-episodes 10

    # Evaluate Option B model on 4x4 grid with GUI
    python experiments/evaluate_grid_vietnamese.py \
        --model-path models/final/dqn_vietnamese_optionB_vtype_100k.zip \
        --grid-size 4 \
        --observation-mode vtype_aware \
        --num-episodes 5 \
        --use-gui

    # Compare all policies on 2x2 grid
    python experiments/evaluate_grid_vietnamese.py \
        --model-path models/final/dqn_vietnamese_optionA_100k.zip \
        --grid-size 2 \
        --observation-mode standard \
        --compare-baselines
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from stable_baselines3 import DQN

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

os.environ["LIBSUMO_AS_TRACI"] = "1"
import traci

from sumo_rl import SumoEnvironment


class GridEvaluator:
    """Evaluator for multi-agent grid networks."""

    def __init__(
        self,
        grid_size: int,
        observation_mode: str = 'standard',
        sim_duration: int = 3600,
        use_gui: bool = False,
        output_dir: str = 'outputs/grid_evaluation'
    ):
        """
        Initialize grid evaluator.

        Args:
            grid_size: Size of grid (2, 3, or 4)
            observation_mode: 'standard' (Option A) or 'vtype_aware' (Option B)
            sim_duration: Simulation duration in seconds
            use_gui: Whether to use SUMO GUI
            output_dir: Directory for output files
        """
        self.grid_size = grid_size
        self.observation_mode = observation_mode
        self.sim_duration = sim_duration
        self.use_gui = use_gui
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Network paths
        if grid_size == 3:
            # Use the existing 3x3grid network
            self.net_file = "sumo_rl/nets/3x3grid/3x3Grid2lanes.net.xml"
            self.route_file = "sumo_rl/nets/3x3grid/3x3grid_vietnamese.rou.xml"
        else:
            # Use RESCO_2lane networks for other sizes
            self.net_file = f"sumo_rl/nets/RESCO_2lane/grid{grid_size}x{grid_size}/grid{grid_size}x{grid_size}.net.xml"
            self.route_file = f"sumo_rl/nets/RESCO_2lane/grid{grid_size}x{grid_size}/grid{grid_size}x{grid_size}_vietnamese_flow.rou.xml"

        # Check if network exists
        if not Path(self.net_file).exists():
            raise FileNotFoundError(
                f"Network file not found: {self.net_file}\n"
                f"For grid size 3, the network should exist at sumo_rl/nets/3x3grid/\n"
                f"For other sizes, please run: python scripts/generate_grid_network.py --grid-size {grid_size}"
            )

    def create_environment(self, output_suffix: str = '', fixed_ts: bool = False) -> SumoEnvironment:
        """
        Create SUMO-RL environment for the grid network.

        Args:
            output_suffix: Suffix for output CSV filename
            fixed_ts: If True, use SUMO's default traffic light program (ignore RL actions)

        Returns:
            SumoEnvironment instance
        """
        # Determine observation function
        if self.observation_mode == 'vtype_aware':
            from sumo_rl.environment.observations import VehicleTypeObservationFunction
            observation_class = VehicleTypeObservationFunction
        else:
            from sumo_rl.environment.observations import DefaultObservationFunction
            observation_class = DefaultObservationFunction

        # CSV output path
        csv_name = self.output_dir / f"grid{self.grid_size}x{self.grid_size}_{output_suffix}"

        # Get list of 4-way (8-lane) intersections only
        # Edge intersections have 6 lanes and create observation dimension mismatch
        ts_ids = self._get_interior_intersections()

        env = SumoEnvironment(
            net_file=self.net_file,
            route_file=self.route_file,
            out_csv_name=str(csv_name),
            single_agent=False,  # Multi-agent mode
            use_gui=self.use_gui,
            num_seconds=self.sim_duration,
            observation_class=observation_class,
            delta_time=5,  # Action every 5 seconds
            ts_ids=ts_ids if ts_ids else None,  # Control only interior intersections
            fixed_ts=fixed_ts,  # Use SUMO's default traffic light program if True
        )

        return env

    def _get_interior_intersections(self) -> List[str]:
        """
        Get list of interior (4-way, 8-lane) intersection IDs.

        Edge intersections have only 6 lanes (3 directions) which creates
        observation dimension mismatch with models trained on 8-lane intersections.

        Returns:
            List of interior intersection IDs
        """
        import xml.etree.ElementTree as ET

        tree = ET.parse(self.net_file)
        root = tree.getroot()

        interior_ids = []
        for junction in root.findall(".//junction[@type='traffic_light']"):
            jid = junction.get('id')
            lanes = junction.get('incLanes').split()

            # Only include 4-way intersections (8 incoming lanes)
            if len(lanes) == 8:
                interior_ids.append(jid)

        if interior_ids:
            print(f"  Controlling {len(interior_ids)} interior intersections: {', '.join(interior_ids)}")
        else:
            print("  Warning: No 4-way intersections found - controlling all intersections")

        return interior_ids

    def _print_action_distribution(self, action_counts: Dict[str, Dict[int, int]], episode_num: int):
        """
        Print action distribution for a single episode.

        Args:
            action_counts: Dictionary mapping agent_id to {action: count}
            episode_num: Episode number for display
        """
        print(f"\n  Episode {episode_num} Action Distribution:")

        for agent_id in sorted(action_counts.keys()):
            counts = action_counts[agent_id]
            total = sum(counts.values())

            if total == 0:
                print(f"    Agent {agent_id}: No actions taken")
                continue

            # Calculate percentages
            distribution = {action: (count / total) * 100 for action, count in counts.items()}

            # Sort by action number
            sorted_dist = sorted(distribution.items())

            # Format distribution string
            dist_str = ", ".join([f"{action}: {pct:.1f}%" for action, pct in sorted_dist])

            # Check for bias (any action > 80%)
            max_pct = max(distribution.values())
            bias_indicator = " ⚠️ BIAS DETECTED" if max_pct > 80 else ""

            print(f"    Agent {agent_id}: {{{dist_str}}}{bias_indicator}")

    def _compute_action_statistics(self, all_distributions: List[Dict[str, Dict[int, int]]]) -> Dict:
        """
        Compute aggregate action statistics across all episodes.

        Args:
            all_distributions: List of action distributions (one per episode)

        Returns:
            Dictionary with aggregate statistics per agent
        """
        if not all_distributions:
            return {}

        # Get all agent IDs
        agent_ids = list(all_distributions[0].keys())

        statistics = {}

        for agent_id in agent_ids:
            # Aggregate counts across all episodes
            total_counts = {}
            for episode_dist in all_distributions:
                for action, count in episode_dist[agent_id].items():
                    total_counts[action] = total_counts.get(action, 0) + count

            total_actions = sum(total_counts.values())

            if total_actions == 0:
                statistics[agent_id] = {
                    'total_actions': 0,
                    'distribution': {},
                    'most_used_action': None,
                    'most_used_percentage': 0,
                    'is_biased': False
                }
                continue

            # Calculate percentages
            distribution = {action: (count / total_actions) * 100 for action, count in total_counts.items()}

            # Find most used action
            most_used_action = max(distribution, key=distribution.get)
            most_used_pct = distribution[most_used_action]

            statistics[agent_id] = {
                'total_actions': total_actions,
                'distribution': distribution,
                'most_used_action': most_used_action,
                'most_used_percentage': most_used_pct,
                'is_biased': most_used_pct > 80
            }

        return statistics

    def _print_aggregate_action_statistics(self, statistics: Dict):
        """
        Print aggregate action statistics in a readable format.

        Args:
            statistics: Dictionary from _compute_action_statistics
        """
        if not statistics:
            print("  No action statistics available")
            return

        biased_agents = []
        balanced_agents = []

        for agent_id in sorted(statistics.keys()):
            stats = statistics[agent_id]

            if stats['total_actions'] == 0:
                print(f"  Agent {agent_id}: No actions taken")
                continue

            # Format distribution
            dist = stats['distribution']
            sorted_dist = sorted(dist.items())
            dist_str = ", ".join([f"{action}: {pct:.1f}%" for action, pct in sorted_dist])

            if stats['is_biased']:
                biased_agents.append((agent_id, stats['most_used_action'], stats['most_used_percentage']))
                print(f"  Agent {agent_id}: {{{dist_str}}}  ⚠️ BIASED (action {stats['most_used_action']} = {stats['most_used_percentage']:.1f}%)")
            else:
                balanced_agents.append(agent_id)
                print(f"  Agent {agent_id}: {{{dist_str}}}  ✓ Balanced")

        # Summary
        print(f"\n  Summary:")
        if biased_agents:
            print(f"    {len(biased_agents)} agent(s) with action bias:")
            for agent_id, action, pct in biased_agents:
                print(f"      - Agent {agent_id}: action {action} ({pct:.1f}%)")
        else:
            print(f"    ✓ All agents have balanced action distributions")

        if balanced_agents:
            print(f"    {len(balanced_agents)} agent(s) with balanced distributions")

    def _track_vehicle_metrics(
        self,
        vehicle_departures: Dict[str, float],
        travel_times: List[float],
        current_time: float,
        env
    ):
        """
        Track vehicle departures and arrivals, compute travel times.

        Args:
            vehicle_departures: Dictionary mapping vehicle_id to departure_time
            travel_times: List to append computed travel times
            current_time: Current simulation time in seconds
            env: SUMO environment instance
        """
        # Get departed and arrived vehicle IDs from SUMO
        departed_ids = env.sumo.simulation.getDepartedIDList()
        arrived_ids = env.sumo.simulation.getArrivedIDList()

        # Record departures
        for vid in departed_ids:
            vehicle_departures[vid] = current_time

        # Compute travel times for arrivals
        for vid in arrived_ids:
            if vid in vehicle_departures:
                travel_time = current_time - vehicle_departures[vid]
                travel_times.append(travel_time)
                del vehicle_departures[vid]  # Clean up

    def _save_detailed_diagnostics(
        self,
        diagnostic_data: List[Dict],
        episode_num: int,
        policy_name: str = "model"
    ):
        """
        Save detailed per-step diagnostics to CSV file.

        Args:
            diagnostic_data: List of per-step diagnostic dictionaries
            episode_num: Episode number
            policy_name: Name of policy being evaluated
        """
        if not diagnostic_data:
            return

        # Convert to DataFrame
        df = pd.DataFrame(diagnostic_data)

        # Save to CSV
        csv_path = self.output_dir / f"diagnostics_{policy_name}_ep{episode_num}.csv"
        df.to_csv(csv_path, index=False)
        print(f"    Diagnostics saved to: {csv_path}")

    def _check_starvation(self, env, threshold: float = 200.0) -> tuple[bool, Optional[str]]:
        """
        Check if any intersection has excessive accumulated waiting time (starvation).

        Args:
            env: SUMO environment instance
            threshold: Waiting time threshold in seconds (default: 200s)

        Returns:
            Tuple of (is_starving, agent_id) where agent_id is the first starved agent or None
        """
        for agent_id in env.ts_ids:
            ts = env.traffic_signals[agent_id]
            # Get total accumulated waiting time for this intersection
            total_wait = sum(ts.get_accumulated_waiting_time_per_lane())
            if total_wait > threshold:
                return True, agent_id
        return False, None

    def _get_fallback_action(self, agent_id: str, step: int, num_actions: int = 4) -> int:
        """
        Get fallback action using per-agent offset round-robin to ensure all phases get served.

        Args:
            agent_id: Agent ID
            step: Current step number
            num_actions: Number of available actions

        Returns:
            Action to take (round-robin through all phases)
        """
        # Use agent ID hash to offset the round-robin so agents don't all switch simultaneously
        # This creates a more realistic distributed phase pattern
        agent_offset = hash(agent_id) % num_actions
        return (step + agent_offset) % num_actions

    def evaluate_model(
        self,
        model_path: str,
        num_episodes: int = 10,
        verbose: bool = True,
        use_safeguard: bool = False,
        starvation_threshold: float = 200.0
    ) -> Dict[str, List[float]]:
        """
        Evaluate a trained model on the grid network.

        Args:
            model_path: Path to trained DQN model (.zip file)
            num_episodes: Number of evaluation episodes
            verbose: Whether to print progress
            use_safeguard: Enable hybrid safeguard (fallback when starvation detected)
            starvation_threshold: Accumulated wait time threshold for starvation detection (seconds)

        Returns:
            Dictionary with evaluation metrics
        """
        if verbose:
            print("=" * 80)
            print(f"Evaluating Trained Model on {self.grid_size}x{self.grid_size} Grid")
            print("=" * 80)
            print(f"Model: {model_path}")
            print(f"Observation mode: {self.observation_mode}")
            print(f"Episodes: {num_episodes}")
            print(f"Simulation duration: {self.sim_duration}s")
            print("=" * 80)

        # Load trained model
        model = DQN.load(model_path)

        # Collect metrics across episodes
        episode_rewards = []
        intersection_rewards = {agent_id: [] for agent_id in []}  # Will be populated on first reset
        all_action_distributions = []  # Track action distributions across episodes

        # Track vehicle metrics across episodes
        episode_completed_vehicles = []
        episode_avg_waiting_times = []
        episode_avg_travel_times = []

        for episode in range(num_episodes):
            if verbose:
                print(f"\nEpisode {episode + 1}/{num_episodes}")

            # Create fresh environment for each episode
            env = self.create_environment(output_suffix=f"model_ep{episode}")

            obs = env.reset()

            # Initialize intersection rewards dict on first episode
            if episode == 0:
                intersection_rewards = {agent_id: [] for agent_id in obs.keys()}

            done = False
            truncated = False
            episode_reward = 0
            step_count = 0
            agent_rewards = {agent_id: 0 for agent_id in obs.keys()}

            # Track action distribution for each agent
            action_counts = {agent_id: {} for agent_id in obs.keys()}

            # Track vehicle metrics
            vehicle_departures = {}
            travel_times = []
            all_waiting_times = []

            # Track detailed diagnostics for analysis
            diagnostic_data = []

            # Safeguard tracking (per-agent)
            fallback_agents = set()  # Set of agents in fallback mode
            fallback_activation_step = {}  # Map of agent_id -> activation step

            while not (done or truncated):
                # Check for starvation if safeguard is enabled
                if use_safeguard:
                    for agent_id in env.ts_ids:
                        if agent_id not in fallback_agents:
                            ts = env.traffic_signals[agent_id]
                            total_wait = sum(ts.get_accumulated_waiting_time_per_lane())
                            if total_wait > starvation_threshold:
                                fallback_agents.add(agent_id)
                                fallback_activation_step[agent_id] = step_count
                                if verbose:
                                    print(f"  ⚠️  SAFEGUARD: Agent {agent_id} switched to fallback at step {step_count} (wait: {total_wait:.0f}s)")

                # Get actions for all agents using the same model or fallback
                actions = {}
                for agent_id, agent_obs in obs.items():
                    if agent_id in fallback_agents:
                        # Use simple round-robin fallback to prevent starvation
                        action = self._get_fallback_action(agent_id, step_count)
                    else:
                        # Use trained DQN model
                        action, _ = model.predict(agent_obs, deterministic=True)

                    actions[agent_id] = action

                    # Track action counts
                    action_int = int(action)
                    action_counts[agent_id][action_int] = action_counts[agent_id].get(action_int, 0) + 1

                # Step environment
                obs, rewards, dones, info = env.step(actions)

                # Accumulate rewards
                step_reward = 0
                for agent_id, reward in rewards.items():
                    agent_rewards[agent_id] += reward
                    episode_reward += reward
                    step_reward += reward

                # Get current simulation time
                current_sim_time = env.sumo.simulation.getTime()

                # Track vehicle metrics
                self._track_vehicle_metrics(vehicle_departures, travel_times, current_sim_time, env)
                if 'system_mean_waiting_time' in info:
                    all_waiting_times.append(info['system_mean_waiting_time'])

                # Collect detailed diagnostics for this step
                step_diagnostics = {
                    'episode': episode + 1,
                    'step': step_count,
                    'sim_time': current_sim_time,
                    'cumulative_reward': episode_reward,
                    'step_reward': step_reward,
                    'system_waiting_time': info.get('system_mean_waiting_time', 0),
                    'arrived_vehicles': len(env.sumo.simulation.getArrivedIDList()),
                    'departed_vehicles': len(env.sumo.simulation.getDepartedIDList()),
                }

                # Add per-agent diagnostics (queue lengths, waiting times, actions)
                for agent_id in env.ts_ids:
                    ts = env.traffic_signals[agent_id]
                    # Get total queue length for this traffic signal (sum of all lanes)
                    queue_length = sum(ts.get_lanes_queue())
                    # Get waiting time for this traffic signal (sum of all lanes)
                    waiting_time = sum(ts.get_accumulated_waiting_time_per_lane())

                    step_diagnostics[f'{agent_id}_queue'] = queue_length
                    step_diagnostics[f'{agent_id}_wait'] = waiting_time
                    step_diagnostics[f'{agent_id}_action'] = actions.get(agent_id, -1)
                    step_diagnostics[f'{agent_id}_reward'] = rewards.get(agent_id, 0)

                diagnostic_data.append(step_diagnostics)

                # Check if episode is done (dones dict contains "__all__" key for truncation)
                done = dones.get("__all__", False)
                truncated = done  # In this environment, truncation is the only way episodes end

                step_count += 1

                if verbose and step_count % 100 == 0:
                    print(f"  Step {step_count}, Cumulative reward: {episode_reward:.2f}")

            # Store episode metrics
            episode_rewards.append(episode_reward)
            for agent_id, reward in agent_rewards.items():
                intersection_rewards[agent_id].append(reward)

            # Store action distribution for this episode
            all_action_distributions.append(action_counts)

            # Store vehicle metrics for this episode
            completed_vehicles = env.num_arrived_vehicles
            avg_waiting_time = np.mean(all_waiting_times) if all_waiting_times else 0.0
            avg_travel_time = np.mean(travel_times) if travel_times else 0.0

            episode_completed_vehicles.append(completed_vehicles)
            episode_avg_waiting_times.append(avg_waiting_time)
            episode_avg_travel_times.append(avg_travel_time)

            if verbose:
                print(f"  Episode reward: {episode_reward:.2f}")
                print(f"  Average per intersection: {episode_reward / len(agent_rewards):.2f}")
                print(f"  Completed vehicles: {completed_vehicles}")
                print(f"  Avg waiting time: {avg_waiting_time:.2f}s")
                print(f"  Avg travel time: {avg_travel_time:.2f}s")

                # Report safeguard usage
                if use_safeguard:
                    if fallback_agents:
                        agents_list = ", ".join([f"{aid} (step {fallback_activation_step[aid]})" for aid in sorted(fallback_agents)])
                        print(f"  🛡️  Safeguard used for {len(fallback_agents)} agent(s): {agents_list}")
                    else:
                        print(f"  ✓ Safeguard enabled but not needed (no starvation detected)")

                # Print action distribution
                self._print_action_distribution(action_counts, episode + 1)

            # Save detailed diagnostics
            self._save_detailed_diagnostics(diagnostic_data, episode, "dqn")

            env.close()

        # Calculate summary statistics
        metrics = {
            'episode_rewards': episode_rewards,
            'mean_episode_reward': np.mean(episode_rewards),
            'std_episode_reward': np.std(episode_rewards),
            'intersection_rewards': intersection_rewards,
            'mean_per_intersection': {
                agent_id: np.mean(rewards)
                for agent_id, rewards in intersection_rewards.items()
            },
            'action_distributions': all_action_distributions,
            # Vehicle metrics
            'completed_vehicles': episode_completed_vehicles,
            'mean_completed_vehicles': np.mean(episode_completed_vehicles),
            'avg_waiting_times': episode_avg_waiting_times,
            'mean_avg_waiting_time': np.mean(episode_avg_waiting_times),
            'avg_travel_times': episode_avg_travel_times,
            'mean_avg_travel_time': np.mean(episode_avg_travel_times)
        }

        # Add aggregate action statistics
        if all_action_distributions:
            metrics['action_statistics'] = self._compute_action_statistics(all_action_distributions)

        if verbose:
            print("\n" + "=" * 80)
            print("Evaluation Results:")
            print("=" * 80)
            print(f"Mean episode reward: {metrics['mean_episode_reward']:.2f} ± {metrics['std_episode_reward']:.2f}")
            print(f"Mean per intersection: {np.mean(list(metrics['mean_per_intersection'].values())):.2f}")
            print(f"Mean completed vehicles: {metrics['mean_completed_vehicles']:.0f}")
            print(f"Mean avg waiting time: {metrics['mean_avg_waiting_time']:.2f}s")
            print(f"Mean avg travel time: {metrics['mean_avg_travel_time']:.2f}s")

            # Print aggregate action statistics
            if 'action_statistics' in metrics:
                print("\n" + "-" * 80)
                print("Aggregate Action Statistics (across all episodes):")
                print("-" * 80)
                self._print_aggregate_action_statistics(metrics['action_statistics'])
            print("=" * 80)

        return metrics

    def evaluate_baseline(
        self,
        policy: str = 'fixed',
        num_episodes: int = 10,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        Evaluate a baseline policy.

        Args:
            policy: 'fixed' for fixed-time control, 'random' for random actions
            num_episodes: Number of evaluation episodes
            verbose: Whether to print progress

        Returns:
            Dictionary with evaluation metrics
        """
        if verbose:
            print("=" * 80)
            print(f"Evaluating {policy.upper()} Baseline on {self.grid_size}x{self.grid_size} Grid")
            print("=" * 80)

        episode_rewards = []
        intersection_rewards = {}
        all_action_distributions = []  # Track action distributions across episodes

        # Track vehicle metrics across episodes
        episode_completed_vehicles = []
        episode_avg_waiting_times = []
        episode_avg_travel_times = []

        for episode in range(num_episodes):
            if verbose:
                print(f"\nEpisode {episode + 1}/{num_episodes}")

            # For fixed-time baseline, use SUMO's default traffic light program
            use_fixed_ts = (policy == 'fixed')
            env = self.create_environment(output_suffix=f"{policy}_ep{episode}", fixed_ts=use_fixed_ts)

            obs = env.reset()

            if episode == 0:
                intersection_rewards = {agent_id: [] for agent_id in obs.keys()}

            done = False
            truncated = False
            episode_reward = 0
            step_count = 0
            agent_rewards = {agent_id: 0 for agent_id in obs.keys()}

            # Track action distribution for each agent
            action_counts = {agent_id: {} for agent_id in obs.keys()}

            # Track vehicle metrics
            vehicle_departures = {}
            travel_times = []
            all_waiting_times = []

            while not (done or truncated):
                # Get actions based on policy
                if policy == 'fixed':
                    # Fixed-time control: Use SUMO's default traffic light program
                    # Actions are ignored when fixed_ts=True, but we still need to provide them
                    actions = {agent_id: 0 for agent_id in obs.keys()}
                elif policy == 'random':
                    # Random actions
                    actions = {
                        agent_id: env.action_spaces(agent_id).sample()
                        for agent_id in obs.keys()
                    }
                else:
                    raise ValueError(f"Unknown policy: {policy}")

                # Track action counts
                for agent_id, action in actions.items():
                    action_int = int(action)
                    action_counts[agent_id][action_int] = action_counts[agent_id].get(action_int, 0) + 1

                obs, rewards, dones, info = env.step(actions)

                for agent_id, reward in rewards.items():
                    agent_rewards[agent_id] += reward
                    episode_reward += reward

                # Track vehicle metrics
                self._track_vehicle_metrics(vehicle_departures, travel_times, step_count, env)
                if 'system_mean_waiting_time' in info:
                    all_waiting_times.append(info['system_mean_waiting_time'])

                done = dones.get("__all__", False)
                truncated = done

                step_count += 1

                if verbose and step_count % 100 == 0:
                    print(f"  Step {step_count}, Cumulative reward: {episode_reward:.2f}")

            episode_rewards.append(episode_reward)
            for agent_id, reward in agent_rewards.items():
                intersection_rewards[agent_id].append(reward)

            # Store action distribution for this episode
            all_action_distributions.append(action_counts)

            # Store vehicle metrics for this episode
            completed_vehicles = env.num_arrived_vehicles
            avg_waiting_time = np.mean(all_waiting_times) if all_waiting_times else 0.0
            avg_travel_time = np.mean(travel_times) if travel_times else 0.0

            episode_completed_vehicles.append(completed_vehicles)
            episode_avg_waiting_times.append(avg_waiting_time)
            episode_avg_travel_times.append(avg_travel_time)

            if verbose:
                print(f"  Episode reward: {episode_reward:.2f}")
                print(f"  Completed vehicles: {completed_vehicles}")
                print(f"  Avg waiting time: {avg_waiting_time:.2f}s")
                print(f"  Avg travel time: {avg_travel_time:.2f}s")

                # Print action distribution
                self._print_action_distribution(action_counts, episode + 1)

            env.close()

        metrics = {
            'episode_rewards': episode_rewards,
            'mean_episode_reward': np.mean(episode_rewards),
            'std_episode_reward': np.std(episode_rewards),
            'intersection_rewards': intersection_rewards,
            'action_distributions': all_action_distributions,
            # Vehicle metrics
            'completed_vehicles': episode_completed_vehicles,
            'mean_completed_vehicles': np.mean(episode_completed_vehicles),
            'avg_waiting_times': episode_avg_waiting_times,
            'mean_avg_waiting_time': np.mean(episode_avg_waiting_times),
            'avg_travel_times': episode_avg_travel_times,
            'mean_avg_travel_time': np.mean(episode_avg_travel_times)
        }

        # Add aggregate action statistics
        if all_action_distributions:
            metrics['action_statistics'] = self._compute_action_statistics(all_action_distributions)

        if verbose:
            print(f"\nMean episode reward: {metrics['mean_episode_reward']:.2f} ± {metrics['std_episode_reward']:.2f}")
            print(f"Mean completed vehicles: {metrics['mean_completed_vehicles']:.0f}")
            print(f"Mean avg waiting time: {metrics['mean_avg_waiting_time']:.2f}s")
            print(f"Mean avg travel time: {metrics['mean_avg_travel_time']:.2f}s")

            # Print aggregate action statistics
            if 'action_statistics' in metrics:
                print("\n" + "-" * 80)
                print("Aggregate Action Statistics (across all episodes):")
                print("-" * 80)
                self._print_aggregate_action_statistics(metrics['action_statistics'])
                print("=" * 80)

        return metrics

    def _print_comparison_table(
        self,
        model_metrics: Dict,
        fixed_metrics: Dict,
        random_metrics: Dict
    ):
        """
        Print comparison table of traffic metrics across policies.

        Args:
            model_metrics: Metrics from trained DQN model
            fixed_metrics: Metrics from fixed-time baseline
            random_metrics: Metrics from random baseline
        """
        print("\n" + "=" * 80)
        print("Policy Comparison: Traffic Performance Metrics")
        print("=" * 80)

        # Format table header
        header = f"{'Policy':<15} | {'Completed':<10} | {'Avg Wait Time':<15} | {'Avg Travel Time':<16} | {'Mean Reward':<12}"
        separator = f"{'':<15} | {'Vehicles':<10} | {'(seconds)':<15} | {'(seconds)':<16} | {'':<12}"
        divider = "-" * 80

        print(header)
        print(separator)
        print(divider)

        # DQN Model row
        print(f"{'DQN Model':<15} | {model_metrics['mean_completed_vehicles']:>10.0f} | "
              f"{model_metrics['mean_avg_waiting_time']:>15.2f} | "
              f"{model_metrics['mean_avg_travel_time']:>16.2f} | "
              f"{model_metrics['mean_episode_reward']:>12.2f}")

        # Fixed-time baseline row
        print(f"{'Fixed-time':<15} | {fixed_metrics['mean_completed_vehicles']:>10.0f} | "
              f"{fixed_metrics['mean_avg_waiting_time']:>15.2f} | "
              f"{fixed_metrics['mean_avg_travel_time']:>16.2f} | "
              f"{fixed_metrics['mean_episode_reward']:>12.2f}")

        # Random baseline row
        print(f"{'Random':<15} | {random_metrics['mean_completed_vehicles']:>10.0f} | "
              f"{random_metrics['mean_avg_waiting_time']:>15.2f} | "
              f"{random_metrics['mean_avg_travel_time']:>16.2f} | "
              f"{random_metrics['mean_episode_reward']:>12.2f}")

        print("=" * 80)

        # Calculate improvement percentages
        print("\nDQN Model Performance vs Baselines:")

        # vs Fixed-time
        throughput_improvement_fixed = ((model_metrics['mean_completed_vehicles'] -
                                        fixed_metrics['mean_completed_vehicles']) /
                                       fixed_metrics['mean_completed_vehicles'] * 100)
        wait_improvement_fixed = ((fixed_metrics['mean_avg_waiting_time'] -
                                  model_metrics['mean_avg_waiting_time']) /
                                 fixed_metrics['mean_avg_waiting_time'] * 100)
        travel_improvement_fixed = ((fixed_metrics['mean_avg_travel_time'] -
                                    model_metrics['mean_avg_travel_time']) /
                                   fixed_metrics['mean_avg_travel_time'] * 100)

        print(f"  vs Fixed-time: {throughput_improvement_fixed:+.1f}% throughput, "
              f"{wait_improvement_fixed:+.1f}% wait time, "
              f"{travel_improvement_fixed:+.1f}% travel time")

        # vs Random
        throughput_improvement_random = ((model_metrics['mean_completed_vehicles'] -
                                         random_metrics['mean_completed_vehicles']) /
                                        random_metrics['mean_completed_vehicles'] * 100)
        wait_improvement_random = ((random_metrics['mean_avg_waiting_time'] -
                                   model_metrics['mean_avg_waiting_time']) /
                                  random_metrics['mean_avg_waiting_time'] * 100)
        travel_improvement_random = ((random_metrics['mean_avg_travel_time'] -
                                     model_metrics['mean_avg_travel_time']) /
                                    random_metrics['mean_avg_travel_time'] * 100)

        print(f"  vs Random:     {throughput_improvement_random:+.1f}% throughput, "
              f"{wait_improvement_random:+.1f}% wait time, "
              f"{travel_improvement_random:+.1f}% travel time")

        print("=" * 80)

    def compare_policies(
        self,
        model_path: Optional[str] = None,
        num_episodes: int = 10
    ) -> pd.DataFrame:
        """
        Compare trained model against baseline policies.

        Args:
            model_path: Path to trained model (if None, only compare baselines)
            num_episodes: Number of episodes per policy

        Returns:
            DataFrame with comparison results
        """
        results = []

        # Evaluate baselines
        fixed_metrics = self.evaluate_baseline('fixed', num_episodes)
        results.append({
            'Policy': 'Fixed-time',
            'Mean Reward': fixed_metrics['mean_episode_reward'],
            'Std Reward': fixed_metrics['std_episode_reward']
        })

        random_metrics = self.evaluate_baseline('random', num_episodes)
        results.append({
            'Policy': 'Random',
            'Mean Reward': random_metrics['mean_episode_reward'],
            'Std Reward': random_metrics['std_episode_reward']
        })

        # Evaluate trained model
        if model_path:
            model_metrics = self.evaluate_model(model_path, num_episodes)
            results.append({
                'Policy': 'DQN (Trained)',
                'Mean Reward': model_metrics['mean_episode_reward'],
                'Std Reward': model_metrics['std_episode_reward']
            })

        df = pd.DataFrame(results)

        # Print detailed comparison table if model is available
        if model_path:
            self._print_comparison_table(model_metrics, fixed_metrics, random_metrics)
        else:
            # Old format for baseline-only comparison
            print("\n" + "=" * 80)
            print("Policy Comparison")
            print("=" * 80)
            print(df.to_string(index=False))
            print("=" * 80)

        # Save to CSV
        csv_path = self.output_dir / f"comparison_grid{self.grid_size}x{self.grid_size}.csv"
        df.to_csv(csv_path, index=False)
        print(f"\nResults saved to: {csv_path}")

        return df


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Evaluate trained models on grid networks with Vietnamese traffic',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        '--model-path',
        type=str,
        help='Path to trained DQN model (.zip file)'
    )

    parser.add_argument(
        '--grid-size',
        type=int,
        required=True,
        choices=[2, 3, 4],
        help='Grid size (2, 3, or 4)'
    )

    parser.add_argument(
        '--observation-mode',
        type=str,
        choices=['standard', 'vtype_aware'],
        default='standard',
        help='Observation mode (default: standard)'
    )

    parser.add_argument(
        '--num-episodes',
        type=int,
        default=10,
        help='Number of evaluation episodes (default: 10)'
    )

    parser.add_argument(
        '--sim-duration',
        type=int,
        default=3600,
        help='Simulation duration in seconds (default: 3600)'
    )

    parser.add_argument(
        '--use-gui',
        action='store_true',
        help='Use SUMO GUI for visualization'
    )

    parser.add_argument(
        '--compare-baselines',
        action='store_true',
        help='Compare against fixed and random baselines'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs/grid_evaluation',
        help='Output directory for results (default: outputs/grid_evaluation)'
    )

    parser.add_argument(
        '--use-safeguard',
        action='store_true',
        help='Enable hybrid safeguard (fallback to round-robin when starvation detected)'
    )

    parser.add_argument(
        '--starvation-threshold',
        type=float,
        default=200.0,
        help='Accumulated waiting time threshold for starvation detection in seconds (default: 200.0)'
    )

    args = parser.parse_args()

    # Create evaluator
    evaluator = GridEvaluator(
        grid_size=args.grid_size,
        observation_mode=args.observation_mode,
        sim_duration=args.sim_duration,
        use_gui=args.use_gui,
        output_dir=args.output_dir
    )

    # Run evaluation
    if args.compare_baselines:
        evaluator.compare_policies(args.model_path, args.num_episodes)
    elif args.model_path:
        evaluator.evaluate_model(
            args.model_path,
            args.num_episodes,
            use_safeguard=args.use_safeguard,
            starvation_threshold=args.starvation_threshold
        )
    else:
        parser.error("Either --model-path or --compare-baselines must be specified")


if __name__ == '__main__':
    main()
