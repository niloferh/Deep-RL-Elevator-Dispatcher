"""Run one episode of elevator dispatch using a baseline or a saved policy."""

from argparse import ArgumentParser
from pathlib import Path

from main import interfloor_checkpoints
from project.tests.test_agents import test_agents as evaluate_agent


# The submission includes one Interfloor-trained PPO and DQN for each fleet size.
CHECKPOINT_DIR = Path(__file__).resolve().parent / "project/checkpoints/interfloor-z89vuq9w"


def run_example(agent="nearest_car", traffic="mixed", elevators=4, render=False):
    config = f"config_{elevators}_elevators_{traffic}.ini"
    checkpoints = interfloor_checkpoints(CHECKPOINT_DIR, elevators)

    # Each step is half a second. Mixed traffic cycles through three one-hour phases.
    steps = 21_600 if traffic == "mixed" else 7_200
    return evaluate_agent(
        agent_type=agent,
        config_filename=config,
        num_test_episodes=1,
        num_episode_steps=steps,
        evaluation_seed=2000,
        render=render,
        print_elevator_status=False,
        dqn_checkpoint=checkpoints["DQN"],
        ppo_checkpoint=checkpoints["PPO"],
        include_training_plots=False,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--agent", default="nearest_car",
                        choices=("random", "nearest_car", "collective_control", "DQN", "PPO"))
    parser.add_argument("--traffic", default="mixed",
                        choices=("mixed", "uppeak", "interfloor", "downpeak"))
    parser.add_argument("--elevators", type=int, default=4, choices=(4, 6, 8))
    parser.add_argument("--render", action="store_true", help="Open the LiftSim animation window.")
    args = parser.parse_args()
    run_example(args.agent, args.traffic, args.elevators, args.render)
