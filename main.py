from argparse import ArgumentParser
from copy import copy
from pathlib import Path
from tempfile import mkdtemp

from project.agents.dqn.dqn_agent.agent import DQNCheckpointMismatch
from project.simulation_video import save_simulation_video
from project.tests.test_agents import compare_agents, plot_fleet_comparison, test_agents


PROJECT_DIR = Path(__file__).resolve().parent / "project"
TRAINING_EPISODES = 24
EVALUATION_EPISODES = 10
EPISODE_STEPS = 7200
BENCHMARK_EVALUATION_SEED = 2000
PEAK_TRAFFIC = ("uppeak", "downpeak")
CONFIGS = {
    3: "config_three_elevators.ini",
    5: "config_five_elevators.ini",
    8: "config_eight_elevators.ini",
}
TRAFFIC_CONFIGS = {
    "uniform": CONFIGS,
    **{
        pattern: {count: f"config_{count}_elevators_{pattern}.ini" for count in (4, 6, 8)}
        for pattern in ("interfloor", *PEAK_TRAFFIC)
    },
}


def interfloor_checkpoints(run, count):
    stem = Path(TRAFFIC_CONFIGS["interfloor"][count]).stem
    return {
        "DQN": run / f"dqn_{stem}_standard_masked.pth",
        "PPO": run / f"ppo_{stem}.pt",
    }


def find_interfloor_run(counts, required_agents, requested_run):
    checkpoint_dir = PROJECT_DIR / "checkpoints"
    if requested_run is not None:
        requested_run = requested_run.expanduser()
        if len(requested_run.parts) == 1:
            requested_run = checkpoint_dir / requested_run
        candidates = (requested_run.resolve(),)
    else:
        candidates = sorted(
            (path for path in checkpoint_dir.glob("interfloor-*") if path.is_dir()),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )

    for run in candidates:
        checkpoints = {count: interfloor_checkpoints(run, count) for count in counts}
        missing = [
            checkpoints[count][agent].name
            for count in counts
            for agent in required_agents
            if not checkpoints[count][agent].is_file()
        ]
        if not missing:
            return run, checkpoints
        if requested_run is not None:
            raise FileNotFoundError(f"Missing Interfloor checkpoints in {run}: {', '.join(missing)}")

    raise FileNotFoundError("No Interfloor run has the checkpoints for the selected agents and elevator counts.")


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
    mode.add_argument("--all", action="store_true",
                      help="Compare all agents on Interfloor, Uppeak, and Downpeak. "
                           "Train on Interfloor and reuse those checkpoints for both peak patterns.")
    parser.add_argument("--eval-only", action="store_true",
                        help="Use saved Interfloor checkpoints and skip training. Defaults to the full benchmark.")
    parser.add_argument("--traffic", choices=TRAFFIC_CONFIGS,
                        help="Run a single traffic pattern. Interfloor, Uppeak, and Downpeak use "
                             "4, 6, or 8 elevators. Uniform uses 3, 5, or 8 and is the default "
                             "without --all or --eval-only.")
    parser.add_argument("--elevators", type=int,
                        help="Select one building size for the chosen traffic pattern.")
    parser.add_argument("--ppo-checkpoint", type=Path, help="Use saved PPO weights for evaluation.")
    parser.add_argument("--interfloor-run", type=Path,
                        help="Interfloor checkpoint folder name or path for --eval-only or peak traffic. "
                             "Defaults to the newest run with all required checkpoints.")
    parser.add_argument("--ppo-train-decisions", type=int,
                        help=f"Use a decision budget for a standalone PPO run instead of {TRAINING_EPISODES} episodes.")
    args = parser.parse_args()
    if args.eval_only and args.agent is None and args.ppo_checkpoint is None:
        args.all = True
    all_traffic_patterns = args.all and args.traffic is None
    args.traffic = args.traffic or ("interfloor" if args.all or args.eval_only else "uniform")
    peak_traffic = args.traffic in PEAK_TRAFFIC
    use_saved_run = args.eval_only or peak_traffic
    if args.interfloor_run is not None and not use_saved_run:
        parser.error("--interfloor-run requires --eval-only, Uppeak, or Downpeak.")
    configs = TRAFFIC_CONFIGS[args.traffic]
    if args.elevators is not None and args.elevators not in configs:
        sizes = ", ".join(str(count) for count in configs)
        parser.error(f"--elevators must be one of {sizes} for {args.traffic} traffic.")
    if args.ppo_train_decisions is not None:
        if use_saved_run:
            parser.error("--ppo-train-decisions cannot be used for evaluation-only runs.")
        if args.ppo_train_decisions < 1:
            parser.error("--ppo-train-decisions must be positive.")
        if args.all:
            parser.error(f"--all uses the same {TRAINING_EPISODES} training episodes for PPO and DQN.")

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
    source_run = None
    checkpoints_by_count = {}
    if use_saved_run:
        required_agents = []
        if args.agent in (None, "DQN"):
            required_agents.append("DQN")
        if (args.all or args.agent == "PPO") and args.ppo_checkpoint is None:
            required_agents.append("PPO")
        if required_agents:
            if not all(count in TRAFFIC_CONFIGS["interfloor"] for count in counts):
                parser.error("Saved Interfloor models support Uniform traffic with --elevators 8.")
            try:
                source_run, checkpoints_by_count = find_interfloor_run(
                    counts, required_agents, args.interfloor_run,
                )
            except FileNotFoundError as error:
                parser.error(str(error))
            print(f"Evaluating saved Interfloor checkpoints from {source_run}", flush=True)
    elif args.all:
        checkpoint_dir = PROJECT_DIR / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        training_run = Path(mkdtemp(prefix=f"{args.traffic}-", dir=checkpoint_dir))
    evaluate_traffic(args, counts, training_run=training_run, source_run=source_run,
                     checkpoints_by_count=checkpoints_by_count)

    if all_traffic_patterns:
        if training_run is not None:
            required_agents = ["DQN"] if args.ppo_checkpoint is not None else ["DQN", "PPO"]
            try:
                source_run, checkpoints_by_count = find_interfloor_run(counts, required_agents, training_run)
            except FileNotFoundError as error:
                parser.error(str(error))
        print(f"Reusing Interfloor checkpoints from {source_run} for Uppeak and Downpeak", flush=True)
        for pattern in PEAK_TRAFFIC:
            peak_args = copy(args)
            peak_args.traffic = pattern
            evaluate_traffic(peak_args, counts, source_run=source_run,
                             checkpoints_by_count=checkpoints_by_count)


def evaluate_traffic(args, counts, *, checkpoints_by_count, training_run=None, source_run=None):
    configs = TRAFFIC_CONFIGS[args.traffic]
    results_by_count = {}
    for count in counts:
        print(f"\nEvaluating the {count}-elevator building with {args.traffic} traffic", flush=True)
        results_by_count[count] = evaluate_config(
            configs[count], args, training_run, checkpoints_by_count.get(count),
        )
    if args.all and len(results_by_count) > 1:
        if source_run is not None:
            plot_dir = PROJECT_DIR / "plots" / source_run.name / args.traffic
        else:
            plot_dir = PROJECT_DIR / "plots" / training_run.name
        plot_fleet_comparison(results_by_count, args.traffic,
                              plot_dir / "agent_comparison_by_elevator_count.png")


def evaluate_config(config, args, training_run=None, transfer_checkpoints=None):
    agents = {
        agent: {} for agent in ("random", "nearest_car", "collective_control")
        if args.agent in (None, agent)
    }
    evaluation_seed = 42
    use_saved_run = args.eval_only or args.traffic in PEAK_TRAFFIC
    if use_saved_run:
        evaluation_seed = BENCHMARK_EVALUATION_SEED
        if args.agent in (None, "DQN"):
            agents["DQN"] = {"dqn_checkpoint": transfer_checkpoints["DQN"]}
    elif training_run is not None:
        from project.agents.dqn import train_dqn

        config_stem = Path(config).stem
        dqn_checkpoint = training_run / f"dqn_{config_stem}_standard_masked.pth"
        print(f"Training DQN on {config} for {TRAINING_EPISODES} episodes", flush=True)
        train_dqn.train(PROJECT_DIR / "config" / config, TRAINING_EPISODES,
                        episode_steps=EPISODE_STEPS,
                        checkpoint_path=dqn_checkpoint,
                        plots_dir=PROJECT_DIR / "plots" / training_run.name / config_stem)
        agents["DQN"] = {"dqn_checkpoint": dqn_checkpoint}
        evaluation_seed = max(BENCHMARK_EVALUATION_SEED, train_dqn.SEED + TRAINING_EPISODES)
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
        ppo_checkpoint = args.ppo_checkpoint
        if use_saved_run and ppo_checkpoint is None:
            ppo_checkpoint = transfer_checkpoints["PPO"]
        agents["PPO"] = {"ppo_checkpoint": ppo_checkpoint}
        if ppo_checkpoint is None:
            if args.ppo_train_decisions is None:
                agents["PPO"]["ppo_train_episodes"] = TRAINING_EPISODES
            else:
                agents["PPO"]["ppo_train_decisions"] = args.ppo_train_decisions
            if training_run is not None:
                agents["PPO"]["ppo_output_checkpoint"] = training_run / f"ppo_{Path(config).stem}.pt"

    results = {}
    traces = {}
    record_video = args.all and not args.no_video
    frame_stride = 5
    for agent, options in agents.items():
        message = (
            "Training and evaluating PPO"
            if agent == "PPO" and options["ppo_checkpoint"] is None else f"Evaluating {agent}"
        )
        print(message, flush=True)
        frames = [] if record_video else None
        try:
            results[agent] = test_agents(
                agent, config, num_test_episodes=EVALUATION_EPISODES, num_episode_steps=EPISODE_STEPS,
                print_elevator_status=args.verbose, render=args.render,
                evaluation_seed=evaluation_seed, video_frames=frames, frame_stride=frame_stride,
                include_training_plots=not use_saved_run, **options,
            )
            if frames:
                traces[agent] = frames
        except DQNCheckpointMismatch as error:
            if use_saved_run:
                raise
            print(f"Skipping DQN evaluation with {options['dqn_checkpoint']}. {error}")
            print(f"Train DQN with 'python3 -m project.agents.dqn.train_dqn --config {config}'.")
    if args.agent is None:
        compare_agents(results, config)
    if traces:
        save_simulation_video(traces, config, frame_stride)
    return results


if __name__ == "__main__":
    main()
