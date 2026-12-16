import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
#import gym
#import metagym.liftsim

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from metagym.liftsim.environment.env import LiftSim
from project.agents.dqn.dqn_agent.agent import DQNAgent


# Project paths
PROJECT_DIR = REPO_ROOT / "project"
CONFIG_PATH = PROJECT_DIR / "config" / "config_three_elevators.ini"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
PLOTS_DIR = PROJECT_DIR / "plots"

# Training configuration

NUM_EPISODES = 24
MAX_STEPS_PER_EPISODE = 7200

LEARNING_RATE = 1e-3
GAMMA = 0.99

BATCH_SIZE = 64
BUFFER_CAPACITY = 100000
LEARNING_STARTS = 1000

TARGET_UPDATE_FREQUENCY = 1000

EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_STEPS = 50000

SEED = 42


def get_epsilon(step):
    """Calculate epsilon using linear decay."""

    fraction = min(step / EPSILON_DECAY_STEPS, 1.0)

    return EPSILON_START + fraction * (
        EPSILON_END - EPSILON_START
    )

def reset_environment(env, seed=None):
    """Reset the environment, optionally setting its random seed."""
    if seed is not None and hasattr(env, "seed"):
        env.seed(seed)
    return env.reset()

def plot_training_results(episode_rewards, episode_losses, plots_dir=PLOTS_DIR):
    """Plot and save reward and loss against episode"""

    plots_dir.mkdir(parents=True, exist_ok=True)

    episodes = range(1, len(episode_rewards) + 1)

    # Reward vs Episode
    plt.figure(figsize=(10, 5))
    plt.plot(episodes, episode_rewards)
    plt.xlabel("Training episode")
    plt.ylabel("Total LiftSim reward")
    plt.title("DQN training reward")
    plt.grid(True)

    reward_plot = plots_dir / "dqn_standard_masked_reward_vs_episode.png"
    plt.savefig(reward_plot)
    plt.close()
    print(f"DQN training reward plot saved to {reward_plot}")

    # Loss vs Episode
    plt.figure(figsize=(10, 5))
    plt.plot(episodes, episode_losses)
    plt.xlabel("Episode")
    plt.ylabel("Average Loss")
    plt.title("Loss vs Episode")
    plt.grid(True)

    plt.savefig(plots_dir / "dqn_standard_masked_loss_vs_episode.png")
    plt.close()


def train(config_path=CONFIG_PATH, num_episodes=NUM_EPISODES, *,
          episode_steps=MAX_STEPS_PER_EPISODE, checkpoint_path=None, plots_dir=None):
    """Train DQN for one LiftSim configuration and save its checkpoint and plots."""
    config_path = Path(config_path)
    if min(num_episodes, episode_steps) < 1:
        raise ValueError("DQN training requires positive episode and step counts.")
    if checkpoint_path is None:
        checkpoint_path = CHECKPOINT_DIR / f"dqn_{config_path.stem}_standard_masked.pth"
    if plots_dir is None:
        plots_dir = PLOTS_DIR if config_path.stem == CONFIG_PATH.stem else PLOTS_DIR / config_path.stem

    torch.manual_seed(SEED)

    # Initialize environment

    # env = gym.make(
    #     "liftsim-v0",
    #     config_file=config_path,
    #     disable_env_checker=True
    # )
    env = LiftSim(config_file = config_path)

    initial_observation = reset_environment(env, seed=SEED)

    initial_states = DQNAgent.get_state(initial_observation)
    num_elevators = len(initial_states)
    num_floors = initial_observation.ElevatorStates[0].MaximumFloor

    state_dim = len(initial_states[0])
    action_dim = 2 * num_floors + 2

    print("Environment initialized.")
    print("Number of elevators:", num_elevators)
    print("Number of floors:", num_floors)
    print("State dimension:", state_dim)
    print("Action dimension:", action_dim)

    # Initialize DQN agent

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=LEARNING_RATE,
        gamma=GAMMA,
        buffer_capacity=BUFFER_CAPACITY,
        batch_size=BATCH_SIZE,
        target_update_frequency=TARGET_UPDATE_FREQUENCY,
        masked_dispatch=True,
        seed=SEED,
    )

    print("Using device:", agent.device)

    # Training

    total_steps = 0
    episode_rewards = []
    episode_losses = []

    for episode in range(num_episodes):

        # Reset environment at the beginning of each episode
        observation = reset_environment(env, seed=SEED + episode)

        states = agent.get_state(observation)

        episode_reward = 0.0
        current_episode_losses = []

        for step in range(episode_steps):

            # Calculate exploration rate.
            epsilon = get_epsilon(total_steps)

            # Select one discrete action per elevator
            action_indices = agent.select_dispatches(observation, states, epsilon)

            # Convert discrete actions into LiftSim commands
            commands = agent.actions_to_commands(action_indices, observation)

            # Execute all elevator commands together
            result = env.step(commands)

            # Handle both old and new Gym step APIs
            if len(result) == 4:
                next_observation, reward, done, info = result
                terminated = done
                truncated = False
            else:
                next_observation, reward, terminated, truncated, info = result

            next_states = agent.get_state(next_observation)
            next_masks = agent.dispatch_masks(next_observation)

            # Define the end of episode
            done = (
                terminated
                or truncated
                or step == episode_steps - 1
            )

            # Store one transition per elevator
            for i in range(num_elevators):

                agent.store_transition(
                    state=states[i],
                    action=action_indices[i],
                    reward=reward,
                    next_state=next_states[i],
                    done=done,
                    next_mask=next_masks[i],
                )

            # Learn once per simulation step after warm-up
            if len(agent.replay_buffer) >= LEARNING_STARTS:

                loss = agent.learn()

                if loss is not None:
                    current_episode_losses.append(loss)

            # Move to the next state
            observation = next_observation
            states = next_states

            episode_reward += reward
            total_steps += 1

            if done:
                break

        episode_rewards.append(episode_reward)

        # Calculate average loss for this episode
        average_loss = (
            np.mean(current_episode_losses)
            if current_episode_losses else 0.0
        )
        episode_losses.append(average_loss)

        # Print training progress

        average_reward = np.mean(episode_rewards[-10:])
        recent_average_loss = np.mean(episode_losses[-10:])

        print(
            f"Episode {episode + 1}/{num_episodes} | "
            f"Steps: {total_steps} | "
            f"Epsilon: {epsilon:.3f} | "
            f"Average Reward: {average_reward:.5f} | "
            f"Average Loss: {recent_average_loss:.5f}"
        )


    # Save trained model

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "policy_network": agent.policy_network.state_dict(),
            "target_network": agent.target_network.state_dict(),
            "optimizer": agent.optimizer.state_dict(),
            "state_dim": state_dim,
            "action_dim": action_dim,
            "masked_dispatch": agent.masked_dispatch,
            "training_episode_rewards": [float(reward) for reward in episode_rewards],
            "training_config": config_path.name,
        },
        checkpoint_path
    )

    # Plot training results
    plot_training_results(episode_rewards, episode_losses, plots_dir)

    print("\nTraining completed.")
    print("Model saved to:", checkpoint_path)

    env.close()

    return episode_rewards


if __name__ == "__main__":
    parser = ArgumentParser(description="Train DQN for a LiftSim configuration.")
    parser.add_argument("--config", default=CONFIG_PATH.name,
                        help="Configuration filename under project/config.")
    parser.add_argument("--episodes", type=int, default=NUM_EPISODES,
                        help="Number of training episodes.")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive.")
    config_path = PROJECT_DIR / "config" / args.config
    if not config_path.is_file():
        parser.error(f"Configuration file not found at {config_path}.")
    train(config_path, args.episodes)
