from argparse import ArgumentParser
from pathlib import Path
from tempfile import mkdtemp

from metagym.liftsim.environment.env import LiftSim

from project.agents.ppo_agent import PPOAgent
from project.simulation_video import save_simulation_video
from project.tests.test_agents import (
    compare_agents, plot_fleet_comparison, plot_training_reward, plot_training_series, test_agents,
)


PROJECT_DIR = Path(__file__).resolve().parent / "project"
TRAINING_EPISODES = 24
EVALUATION_EPISODES = 10
TRAIN_EPISODE_STEPS = 21600
EVAL_EPISODE_STEPS = 7200
BENCHMARK_EVALUATION_SEED = 2000
ELEVATOR_COUNTS = (4, 6, 8)
EVAL_PATTERNS = ("interfloor", "uppeak", "downpeak")

# Training data: mixed traffic. Evaluation data: interfloor, uppeak, downpeak.
# NOTE: the mixed config filenames below are assumed to follow the same naming
# scheme as the other patterns. Adjust if yours differ.
MIXED_CONFIGS = {count: f"config_{count}_elevators_mixed.ini" for count in ELEVATOR_COUNTS}
EVAL_CONFIGS = {
    pattern: {count: f"config_{count}_elevators_{pattern}.ini" for count in ELEVATOR_COUNTS}
    for pattern in EVAL_PATTERNS
}


def mixed_checkpoints(run, count):
    stem = Path(MIXED_CONFIGS[count]).stem
    return {
        "DQN": run / f"dqn_{stem}_standard_masked.pth",
        "PPO": run / f"ppo_{stem}.pt",
    }


def find_mixed_run(counts, required_agents, requested_run):
    """Locate a saved mixed-training run that has all the needed checkpoints."""
    checkpoint_dir = PROJECT_DIR / "checkpoints"
    if requested_run is not None:
        requested_run = requested_run.expanduser()
        if len(requested_run.parts) == 1:
            requested_run = checkpoint_dir / requested_run
        candidates = (requested_run.resolve(),)
    else:
        candidates = sorted(
            (path for path in checkpoint_dir.glob("mixed-*") if path.is_dir()),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )

    for run in candidates:
        checkpoints = {count: mixed_checkpoints(run, count) for count in counts}
        missing = [
            checkpoints[count][agent].name
            for count in counts
            for agent in required_agents
            if not checkpoints[count][agent].is_file()
        ]
        if not missing:
            return run, checkpoints
        if requested_run is not None:
            raise FileNotFoundError(f"Missing Mixed checkpoints in {run}: {', '.join(missing)}")

    raise FileNotFoundError("No Mixed run has the checkpoints for the selected agents and elevator counts.")


def train_on_mixed(count, training_run, *, train_ppo=True):
    """Train DQN and PPO on the mixed-traffic config for one building size."""
    from project.agents.dqn import train_dqn

    config = MIXED_CONFIGS[count]
    config_stem = Path(config).stem
    checkpoints = mixed_checkpoints(training_run, count)

    print(f"\nTraining DQN on {config} for {TRAINING_EPISODES} episodes "
          f"x {TRAIN_EPISODE_STEPS} steps", flush=True)
    train_dqn.train(PROJECT_DIR / "config" / config, TRAINING_EPISODES,
                    episode_steps=TRAIN_EPISODE_STEPS,
                    checkpoint_path=checkpoints["DQN"],
                    plots_dir=PROJECT_DIR / "plots" / training_run.name / config_stem)

    if train_ppo:
        print(f"Training PPO on {config} for {TRAINING_EPISODES} episodes "
              f"x {TRAIN_EPISODE_STEPS} steps", flush=True)
        # Same training call test_agents makes, without its evaluation phase.
        env = LiftSim(config_file=PROJECT_DIR / "config" / config)
        agent = PPOAgent(env, checkpoint=None)
        agent.fit(total_episodes=TRAINING_EPISODES, episode_steps=TRAIN_EPISODE_STEPS,
                  demo_episodes=0)
        agent.save(checkpoints["PPO"])
        print(f"PPO model saved to {checkpoints['PPO']}", flush=True)
        env.close()

        plots_dir = PROJECT_DIR / "plots" / training_run.name / config_stem
        plots_dir.mkdir(parents=True, exist_ok=True)
        rewards = getattr(agent, "training_episode_rewards", [])
        if rewards:
            plot_training_reward(rewards, plots_dir / "ppo_training_reward.png", "PPO", config)
        losses = getattr(agent, "training_episode_losses", [])
        if losses:
            plot_training_series(losses, plots_dir / "ppo_training_loss.png", "PPO",
                                 "loss", "Mean squared value error")
    return checkpoints


def main():
    parser = ArgumentParser(description="Train on mixed traffic, evaluate on Interfloor, Uppeak, and Downpeak.")
    parser.add_argument("--render", action="store_true", help="Show the LiftSim animation window.")
    parser.add_argument("--verbose", action="store_true", help="Print elevator status at every step.")
    parser.add_argument("--no-video", action="store_true", help="Skip simulation videos in --all mode.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--random", dest="agent", action="store_const", const="random", help="Evaluate Random only.")
    mode.add_argument("--nearestcar", dest="agent", action="store_const", const="nearest_car", help="Evaluate Nearest Car only.")
    mode.add_argument("--ppo", dest="agent", action="store_const", const="PPO", help="Evaluate PPO only.")
    mode.add_argument("--dqn", dest="agent", action="store_const", const="DQN", help="Evaluate DQN only.")
    mode.add_argument("--all", action="store_true",
                      help="Train DQN and PPO on Mixed traffic, then compare all agents on "
                           "Interfloor, Uppeak, and Downpeak.")
    parser.add_argument("--traffic", choices=EVAL_PATTERNS,
                        help="Evaluate a single traffic pattern (default: all three with --all, "
                             "interfloor otherwise).")
    parser.add_argument("--elevators", type=int, choices=ELEVATOR_COUNTS,
                        help="Select one building size.")
    parser.add_argument("--ppo-checkpoint", type=Path, help="Use saved PPO weights for evaluation.")
    parser.add_argument("--mixed-run", type=Path,
                        help="Mixed checkpoint folder name or path to evaluate. "
                             "Defaults to the newest run with all required checkpoints.")
    args = parser.parse_args()

    if args.ppo_checkpoint is not None:
        if args.agent not in (None, "PPO"):
            parser.error("--ppo-checkpoint can only be used with PPO or --all.")
        args.ppo_checkpoint = args.ppo_checkpoint.expanduser()
        if not args.ppo_checkpoint.is_file():
            parser.error(f"PPO checkpoint file not found at {args.ppo_checkpoint}.")
        if args.all and args.elevators is None:
            parser.error("Select --elevators when using one PPO checkpoint with --all.")
        if not args.all:
            args.agent = "PPO"

    counts = (ELEVATOR_COUNTS[0],) if args.agent else ELEVATOR_COUNTS
    if args.elevators is not None:
        counts = (args.elevators,)

    if args.all:
        patterns = (args.traffic,) if args.traffic else EVAL_PATTERNS
        if args.mixed_run is not None:
            # Evaluation only: reuse an existing Mixed run, no training.
            required_agents = ["DQN"] if args.ppo_checkpoint is not None else ["DQN", "PPO"]
            try:
                source_run, checkpoints_by_count = find_mixed_run(counts, required_agents, args.mixed_run)
            except FileNotFoundError as error:
                parser.error(str(error))
            print(f"Skipping training. Evaluating saved Mixed checkpoints from {source_run}", flush=True)
        else:
            checkpoint_dir = PROJECT_DIR / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            training_run = Path(mkdtemp(prefix="mixed-", dir=checkpoint_dir))
            checkpoints_by_count = {
                count: train_on_mixed(count, training_run, train_ppo=args.ppo_checkpoint is None)
                for count in counts
            }
            source_run = training_run
            print(f"\nEvaluating Mixed-trained checkpoints from {source_run}", flush=True)
    else:
        patterns = (args.traffic or "interfloor",)
        required_agents = []
        if args.agent in (None, "DQN"):
            required_agents.append("DQN")
        if args.agent == "PPO" and args.ppo_checkpoint is None:
            required_agents.append("PPO")
        source_run, checkpoints_by_count = None, {}
        if required_agents:
            try:
                source_run, checkpoints_by_count = find_mixed_run(counts, required_agents, args.mixed_run)
            except FileNotFoundError as error:
                parser.error(str(error))
            print(f"Evaluating saved Mixed checkpoints from {source_run}", flush=True)

    for pattern in patterns:
        evaluate_traffic(args, pattern, counts, source_run=source_run,
                         checkpoints_by_count=checkpoints_by_count)


def evaluate_traffic(args, pattern, counts, *, checkpoints_by_count, source_run=None):
    configs = EVAL_CONFIGS[pattern]
    results_by_count = {}
    for count in counts:
        print(f"\nEvaluating the {count}-elevator building with {pattern} traffic", flush=True)
        results_by_count[count] = evaluate_config(
            configs[count], pattern, args, checkpoints_by_count.get(count),
        )
    if args.all and len(results_by_count) > 1:
        plot_dir = PROJECT_DIR / "plots" / source_run.name / pattern
        plot_fleet_comparison(results_by_count, pattern,
                              plot_dir / "agent_comparison_by_elevator_count.png")


def evaluate_config(config, pattern, args, checkpoints=None):
    agents = {
        agent: {} for agent in ("random", "nearest_car", "collective_control")
        if args.agent in (None, agent)
    }
    if args.agent in (None, "DQN"):
        agents["DQN"] = {"dqn_checkpoint": checkpoints["DQN"]}
    if args.agent == "PPO" or args.all:
        ppo_checkpoint = args.ppo_checkpoint or checkpoints["PPO"]
        agents["PPO"] = {"ppo_checkpoint": ppo_checkpoint}

    results = {}
    traces = {}
    record_video = args.all and not args.no_video
    frame_stride = 5
    for agent, options in agents.items():
        print(f"Evaluating {agent}", flush=True)
        frames = [] if record_video else None
        results[agent] = test_agents(
            agent, config, num_test_episodes=EVALUATION_EPISODES,
            num_episode_steps=EVAL_EPISODE_STEPS,
            print_elevator_status=args.verbose, render=args.render,
            evaluation_seed=BENCHMARK_EVALUATION_SEED, video_frames=frames,
            frame_stride=frame_stride, include_training_plots=False, **options,
        )
        if frames:
            traces[agent] = frames
    if args.agent is None:
        compare_agents(results, config)
    if traces:
        save_simulation_video(traces, config, frame_stride)
    return results


if __name__ == "__main__":
    main()