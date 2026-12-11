from argparse import ArgumentParser
from pathlib import Path
from tempfile import mkdtemp

from project.agents.dqn.dqn_agent.agent import DQNCheckpointMismatch
from project.simulation_video import save_simulation_video
from project.tests.test_agents import compare_agents, test_agents


PROJECT_DIR = Path(__file__).resolve().parent / "project"
CONFIGS = {
    3: "config_three_elevators.ini",
    5: "config_five_elevators.ini",
    8: "config_eight_elevators.ini",
}
TRAFFIC_CONFIGS = {
    "uniform": CONFIGS,
    "interfloor": {
        4: "config_4_elevators_interfloor.ini",
        6: "config_6_elevators_interfloor.ini",
        8: "config_8_elevators_interfloor.ini",
    },
}


def main():
    parser = ArgumentParser(description="Compare elevator dispatch agents.")
    parser.add_argument("--render", action="store_true", help="Show the LiftSim animation window.")
    parser.add_argument("--verbose", action="store_true", help="Print elevator status at every step.")
    parser.add_argument("--no-video", action="store_true", help="Skip simulation videos in --all mode.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--random", dest="agent", action="store_const", const="random", help="Evaluate Random only.")
    mode.add_argument("--nearestcar", dest="agent", action="store_const", const="nearest_car", help="Evaluate Nearest Car only.")
    mode.add_argument("--ppo", dest="agent", action="store_const", const="PPO", help="Evaluate PPO only.")
    mode.add_argument("--dqn", dest="agent", action="store_const", const="DQN", help="Evaluate DQN only.")
    mode.add_argument("--all", action="store_true", help="Train PPO and DQN on Interfloor and compare agents.")
    parser.add_argument("--traffic", choices=TRAFFIC_CONFIGS,
                        help="Use Interfloor (4, 6, 8 elevators) or uniform traffic (3, 5, 8 elevators). "
                             "Defaults to Interfloor with --all and uniform otherwise.")
    parser.add_argument("--elevators", type=int,
                        help="Select one building size for the chosen traffic pattern.")
    parser.add_argument("--ppo-checkpoint", type=Path, help="Use saved PPO weights for evaluation.")
    parser.add_argument("--ppo-train-decisions", type=int, default=60_000,
                        help="PPO training decisions without a checkpoint (default: 60000).")
    parser.add_argument("--dqn-train-episodes", type=int,
                        help="DQN training episodes per setup with --all on Interfloor (default: 500).")
    args = parser.parse_args()
    args.traffic = args.traffic or ("interfloor" if args.all else "uniform")
    configs = TRAFFIC_CONFIGS[args.traffic]
    if args.elevators is not None and args.elevators not in configs:
        sizes = ", ".join(str(count) for count in configs)
        parser.error(f"--elevators must be one of {sizes} for {args.traffic} traffic.")
    if args.dqn_train_episodes is not None and args.dqn_train_episodes < 1:
        parser.error("--dqn-train-episodes must be positive.")
    if args.ppo_train_decisions < 1:
        parser.error("--ppo-train-decisions must be positive.")

    if args.ppo_checkpoint is not None:
        if args.agent not in (None, "PPO"):
            parser.error("--ppo-checkpoint can only be used with PPO or --all.")
        args.ppo_checkpoint = args.ppo_checkpoint.expanduser()
        if not args.ppo_checkpoint.is_file():
            parser.error(f"PPO checkpoint file not found at {args.ppo_checkpoint}. "
                         "Run 'python3 main.py --ppo' to train and evaluate PPO.")

    if args.ppo_checkpoint is not None and not args.all:
        args.agent = "PPO"
    if args.all and args.ppo_checkpoint is not None and args.elevators is None:
        parser.error("Select --elevators when using one PPO checkpoint with --all.")

    counts = (next(iter(configs)),) if args.agent else tuple(configs)
    if args.elevators is not None:
        counts = (args.elevators,)
    training_run = None
    if args.all and args.traffic == "interfloor":
        checkpoint_dir = PROJECT_DIR / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        training_run = Path(mkdtemp(prefix="interfloor-", dir=checkpoint_dir))
    for count in counts:
        print(f"\nEvaluating the {count}-elevator building with {args.traffic} traffic", flush=True)
        evaluate_config(configs[count], args, training_run)


def evaluate_config(config, args, training_run=None):
    agents = {
        agent: {} for agent in ("random", "nearest_car")
        if args.agent in (None, agent)
    }
    evaluation_seed = 42
    if training_run is not None:
        from project.agents.dqn import train_dqn

        episodes = args.dqn_train_episodes or train_dqn.NUM_EPISODES
        config_stem = Path(config).stem
        dqn_checkpoint = training_run / f"dqn_{config_stem}_standard_masked.pth"
        print(f"Training DQN on {config} for {episodes} episodes", flush=True)
        train_dqn.train(PROJECT_DIR / "config" / config, episodes,
                        checkpoint_path=dqn_checkpoint,
                        plots_dir=PROJECT_DIR / "plots" / training_run.name / config_stem)
        agents["DQN"] = {"dqn_checkpoint": dqn_checkpoint}
        evaluation_seed = max(2000, train_dqn.SEED + episodes)
    elif args.agent in (None, "DQN"):
        checkpoint_dir = PROJECT_DIR / "checkpoints"
        checkpoint_stem = f"dqn_{Path(config).stem}"
        configured_checkpoint = checkpoint_dir / f"{checkpoint_stem}_standard_masked.pth"
        if not configured_checkpoint.is_file():
            configured_checkpoint = checkpoint_dir / f"{checkpoint_stem}.pth"
        dqn_checkpoint = configured_checkpoint
        observed_elevators = None
        if config == CONFIGS[3] and not dqn_checkpoint.is_file():
            dqn_checkpoint = checkpoint_dir / "dqn_elevator.pth"
        elif not dqn_checkpoint.is_file():
            transfer_stem = f"dqn_{Path(CONFIGS[3]).stem}"
            dqn_checkpoint = checkpoint_dir / f"{transfer_stem}_standard_masked.pth"
            if not dqn_checkpoint.is_file():
                dqn_checkpoint = checkpoint_dir / f"{transfer_stem}.pth"
            if dqn_checkpoint.is_file():
                observed_elevators = 3
                print("Reusing the 3-elevator DQN weights. Each car observes itself and its two nearest peers.")
        if dqn_checkpoint.is_file():
            agents["DQN"] = {
                "dqn_checkpoint": dqn_checkpoint.name,
                "dqn_observed_elevators": observed_elevators,
            }
        else:
            print("Skipping DQN evaluation because no compatible or 3-elevator checkpoint was found.")

    if args.agent == "PPO" or args.all:
        agents["PPO"] = {
            "ppo_checkpoint": args.ppo_checkpoint,
            "ppo_train_decisions": args.ppo_train_decisions,
        }
        if training_run is not None and args.ppo_checkpoint is None:
            agents["PPO"]["ppo_output_checkpoint"] = training_run / f"ppo_{Path(config).stem}.pt"

    results = {}
    traces = {}
    record_video = args.all and not args.no_video
    frame_stride = 5
    for agent, options in agents.items():
        message = "Training and evaluating PPO" if agent == "PPO" and args.ppo_checkpoint is None else f"Evaluating {agent}"
        print(message, flush=True)
        frames = [] if record_video else None
        try:
            results[agent] = test_agents(
                agent, config, num_test_episodes=10, num_episode_steps=2000,
                print_elevator_status=args.verbose, render=args.render,
                evaluation_seed=evaluation_seed, video_frames=frames, frame_stride=frame_stride, **options,
            )
            if frames:
                traces[agent] = frames
        except DQNCheckpointMismatch as error:
            print(f"Skipping DQN evaluation with {options['dqn_checkpoint']}. {error}")
            print(f"Train DQN with 'python3 -m project.agents.dqn.train_dqn --config {config}'.")
    if args.agent is None:
        compare_agents(results, config)
    if traces:
        save_simulation_video(traces, config, frame_stride)


if __name__ == "__main__":
    main()
