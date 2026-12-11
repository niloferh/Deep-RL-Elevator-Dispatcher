from pathlib import Path
import csv
from configparser import ConfigParser
from statistics import mean
from datetime import datetime

from metagym.liftsim.environment.env import LiftSim
from metagym.liftsim.environment.mansion import mansion_manager
from metagym.liftsim.environment.animation_scene import capture_scene

### COMPLETE - ADD LIBRARIES THAT YOU NEED TO RUN YOUR AGENT
from project.agents.random_agent import RandomAgent
from project.agents.nearest_car_agent import NearestCarAgent
from project.agents.collective_control_agent import CollectiveControlAgent
from project.agents.ppo_agent import PPOAgent
from project.agents.dqn.dqn_agent.agent import DQNAgent
from project.simulation_video import POLICY_LABELS


def test_agents(agent_type, config_filename, num_test_episodes, num_episode_steps,
                print_elevator_status=True, render=True, *, ppo_checkpoint=None,
                ppo_train_decisions=60_000, ppo_train_episodes=None, ppo_output_checkpoint=None,
                dqn_checkpoint='dqn_elevator.pth', dqn_observed_elevators=None,
                evaluation_seed=None, video_frames=None, frame_stride=5, include_training_plots=True):
    
    # SET CONFIG FILE BASED ON INPUT PARAMETER

    # Get config file path
    PROJECT_DIR = Path(__file__).resolve().parent.parent # get file path of project folder 
    CONFIG_DIR = PROJECT_DIR / "config"                 # get file path of config folder
    config_file_path = CONFIG_DIR / config_filename      # get file path of input parameter config file
    
    # verify config file path exists 
    if not config_file_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_file_path}")
    
    # INITIALIZE AND SET CONFIG FILE FOR ENVIRONMENT
    env = LiftSim(config_file = config_file_path)
    
    # INITIALIZE AGENT SPECIFIED IN INPUT PARAMETER
    match agent_type:
        case "random":
            agent = RandomAgent(num_elevators=env._mansion._elevator_number, seed=42) 
        case "nearest_car":
            agent = NearestCarAgent(num_elevators=env._mansion._elevator_number)
        case "collective_control":
            agent = CollectiveControlAgent(num_elevators=env._mansion._elevator_number)
        case "DQN":
            observation = env.reset()
            states = DQNAgent.get_state(observation, dqn_observed_elevators)
            state_dim = len(states[0])
            num_floors = observation.ElevatorStates[0].MaximumFloor
            action_dim = 2 * num_floors + 2

            agent = DQNAgent(state_dim=state_dim, action_dim=action_dim, observed_elevators=dqn_observed_elevators)

            checkpoint_path = PROJECT_DIR / "checkpoints" / dqn_checkpoint
            agent.load_checkpoint(checkpoint_path)
        case "PPO":
            agent = PPOAgent(env, checkpoint=ppo_checkpoint)
            if ppo_checkpoint is None:
                if ppo_train_episodes is None:
                    agent.fit(total_decisions=ppo_train_decisions, episode_steps=num_episode_steps)
                else:
                    agent.fit(total_episodes=ppo_train_episodes, episode_steps=num_episode_steps, demo_episodes=0)
                if ppo_output_checkpoint is not None:
                    agent.save(ppo_output_checkpoint)
                    print(f"PPO model saved to {ppo_output_checkpoint}", flush=True)
        case _:
            raise ValueError(f"Unknown agent type: {agent_type}")
    
    # INITIALIZE LIST TO STORE EPISODE RESULTS     
    all_results = []
    
    # START AGENT-ENVIRONMENT INTERACTION ACROSS TEST EPISODES
    for episode in range(1, num_test_episodes+1):
        
        # initialize environment
        if evaluation_seed is not None:
            env.seed(evaluation_seed + episode - 1)
        observation = env.reset()
        reset_agent = getattr(agent, "reset", None)
        if reset_agent is not None:
            reset_agent()
        record_episode = video_frames is not None and episode == 1
        if record_episode:
            video_frames.append(capture_scene(env._mansion))
        done = False
        step = 0
        
        # initialize parameters to track evaluation metrics per episode
        episode_reward = 0
        total_waiting_time = 0
        total_energy_consumed = 0
        total_abandoned_passengers = 0
        
        # reset mansion statistics (otherwise will accumulate over episodes)
        env._mansion._delivered_person.clear()
        env._mansion._generated_person.clear()
        env._mansion._abandoned_person.clear()
        env._mansion._cumulative_waiting_time.clear()
        env._mansion._cumulative_energy_consumption.clear()
        

        while not done and step < num_episode_steps:
            # call agent algorithm to generate action - COMPLETE -  EITHER WE ALL HAVE AN ACTION FUNCTION CALLED act() OR I IMPLEMENT ANOTHER MATCH/CASE STATEMENT HERE
            action = agent.act(observation)
            
            observation, reward, done, info = env.step(action)
            
            # increment step index
            step += 1
            if record_episode and step % frame_stride == 0:
                video_frames.append(capture_scene(env._mansion))

            # update metrics per episode from info dictionary
            episode_reward += reward
            total_waiting_time += info['time_consume']
            total_energy_consumed += info['energy_consume']
            total_abandoned_passengers += info['given_up_persons']
            
            # update animation
            if render: 
                env.render()

            # print out information during episode while running - for debugging purposes
            # print(f"Step: {step}")
            # print(f"Action: {action}") 
            # print(f"Reward: {reward}")
            # print(info)
            
            if print_elevator_status == True:
                # print out elevator statuses 
                print("-----------------------------------------------------------")
                default_action = [-1, 0]
                for elevator in range(env._mansion._elevator_number):
                    curr_action = [action[2 * elevator], action[2 * elevator +1]]
                    if curr_action == default_action:
                        if observation.ElevatorStates[elevator].ReservedTargetFloors:
                            print(f"Elevator {elevator} Drop Off in Progress at {observation.ElevatorStates[elevator].ReservedTargetFloors}")
                        elif observation.ElevatorStates[elevator].DoorState > 0:
                            print(f"Elevator {elevator} Door Opening/Closing")
                        else:
                            print(f"Elevator {elevator} Stopped")

                    else:
                        print(f"Elevator {elevator} Pickup at {curr_action}")

        
        # for each episode get statistics provided by environment
        environment_statistics = env._mansion.get_statistics()

        # collect episode results
        episode_results = {
            "episode": episode,
            "agent": agent_type,
            "configuration": config_filename,
            "steps": step,
            "total_reward": episode_reward,
            "total_waiting_time": total_waiting_time,
            "total_energy_consumed": total_energy_consumed,
            "total_abandoned_passengers": total_abandoned_passengers,
        }
        
        # add environment statistics as individual dictionary items
        for key, value in environment_statistics.items():
            episode_results[f"Environment Stat - {key}"] = value

        all_results.append(episode_results)

        # print out statistics after each episode - for debugging purposes
        # print(f"\nTotal reward: {episode_reward}")
        # print(f"Total waiting time: {total_waiting_time}")
        # print(f"Total energy consumed: {total_energy_consumed}")
        # print(f"Total abandoned passengers: {total_abandoned_passengers}")
        # print(environment_statistics)        
        
        # print progress
        print(f"Episode {episode} completed")
        
    # close environment
    env.close()
    
    # save all results to file
    results_file = save_results(all_results, agent_type, config_filename)
    if include_training_plots:
        training_rewards = getattr(agent, "training_episode_rewards", [])
        if training_rewards:
            training_plot = PROJECT_DIR / "plots" / f"{results_file.stem}_training_reward.png"
            training_config = getattr(agent, "training_config", None)
            plot_training_reward(training_rewards, training_plot, agent_type, training_config)
        training_losses = getattr(agent, "training_episode_losses", [])
        if training_losses:
            loss_plot = PROJECT_DIR / "plots" / f"{results_file.stem}_training_loss.png"
            plot_training_series(training_losses, loss_plot, agent_type, "loss", "Mean squared value error")
    return all_results


def save_results(results, agent_type, config_filename):

    # create results directory for agent and configuration
    PROJECT_DIR = Path(__file__).resolve().parent.parent # get file path of project folder 
    RESULTS_DIR = PROJECT_DIR / "results"
    config_name = Path(config_filename).stem
    results_dir = RESULTS_DIR / agent_type / config_name
    results_dir.mkdir(parents=True, exist_ok=True)

    # generate unique results filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = results_dir / f"{agent_type}_{config_name}_results_{timestamp}.csv"

    # create CSV file and write results
    with open(results_file, "w", newline="", encoding="utf-8") as file:

        # define CSV headers
        fieldnames = results[0].keys()

        writer = csv.DictWriter(file, fieldnames=fieldnames)

        # write headers
        writer.writeheader()

        # write episode results
        writer.writerows(results)

    print(f"Results saved to: {results_file}")
    if agent_type in ("PPO", "DQN"):
        plot_file = PROJECT_DIR / "plots" / results_file.with_suffix(".png").name
        plot_agent_results(results, plot_file, agent_type)
    return results_file


def plot_training_reward(rewards, plot_file, agent_type, training_config=None):
    plot_training_series(rewards, plot_file, agent_type, "reward", "Total LiftSim reward", training_config)


def plot_training_series(values, plot_file, agent_type, metric, y_label, training_config=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    figure = Figure(figsize=(9, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    episodes = range(1, len(values) + 1)
    window = 10
    rolling_average = [
        mean(values[max(0, episode - window):episode])
        for episode in episodes
    ]
    axis.plot(episodes, values, color="#246784", alpha=0.35, marker=".", label=f"Episode {metric}")
    axis.plot(episodes, rolling_average, color="#246784", linewidth=2,
              label=f"{window}-episode rolling average")
    title = f"{agent_type} training {metric}"
    if training_config:
        title += f"\nTrained with {training_config}"
    axis.set(title=title, xlabel="Training episode", ylabel=y_label)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(plot_file, dpi=160)
    print(f"{agent_type} training {metric} plot saved to: {plot_file}")


EVALUATION_METRICS = (
    ("total_reward", "Total reward"),
    ("total_waiting_time", "Total waiting time (s)"),
    ("total_energy_consumed", "Total energy consumed"),
    ("Environment Stat - GeneratedPersons", "Passengers generated"),
    ("Environment Stat - DeliveredPersons", "Passengers delivered"),
    ("total_abandoned_passengers", "Passengers abandoned"),
)


def plot_agent_results(results, plot_file, agent_type):
    for result in results:
        print(f"{agent_type} episode {result['episode']} ({result['steps']} steps)")
        for key, label in EVALUATION_METRICS:
            print(f"  {label} = {result[key]:,.6g}")

    plot_evaluation_metrics(
        results, [str(result["episode"]) for result in results],
        f"{agent_type} evaluation", "Episode", plot_file,
    )
    print(f"{agent_type} evaluation plot saved to: {plot_file}")


def compare_agents(results_by_agent, config_filename):
    agents = list(results_by_agent)
    agent_labels = [POLICY_LABELS.get(agent, agent) for agent in agents]
    column_width = max(16, max(map(len, agent_labels), default=0) + 2)
    averages = [
        {key: mean(row[key] for row in results_by_agent[agent])
         for key, _ in EVALUATION_METRICS}
        for agent in agents
    ]

    print("\nAgent comparison (mean per evaluation episode)")
    print(f"{'Metric':<24}" + "".join(f"{label:>{column_width}}" for label in agent_labels))
    for key, label in EVALUATION_METRICS:
        print(f"{label:<24}" + "".join(f"{row[key]:>{column_width},.8g}" for row in averages))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    config_name = Path(config_filename).stem
    project_dir = Path(__file__).resolve().parent.parent
    plot_file = project_dir / "plots" / f"agent_comparison_{config_name}_{timestamp}.png"

    config = ConfigParser()
    config.read(project_dir / "config" / config_filename)
    building = config["MansionInfo"]
    traffic = config["PersonGenerator"]
    traffic_label = traffic["PersonGeneratorType"].title()
    if traffic["PersonGeneratorType"].upper() == "UNIFORM":
        traffic_label += f" · ParticleNumber={traffic['ParticleNumber']} · GenerationInterval={traffic['GenerationInterval']} s"

    title = (
        "Agent comparison · Mean per evaluation episode\n"
        f"Building · {building['ElevatorNumber']} elevators · {building['NumberOfFloors']} floors · "
        f"{building['FloorHeight']} m between floors\n"
        f"Passenger traffic · {traffic_label}"
    )
    plot_labels = [label.replace(" ", "\n") for label in agent_labels]
    plot_evaluation_metrics(averages, plot_labels, title, "Agent", plot_file)
    print(f"Comparison plot saved to: {plot_file}")


def plot_fleet_comparison(results_by_count, traffic, plot_file):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    counts = sorted(results_by_count)
    agents = list(dict.fromkeys(agent for count in counts for agent in results_by_count[count]))
    markers = ("o", "s", "^", "D", "v")

    figure = Figure(figsize=(13, 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(f"{traffic.title()} traffic · Mean totals per evaluation episode")
    axes = figure.subplots(1, 3)
    for axis, (key, label) in zip(axes, EVALUATION_METRICS[:3]):
        for index, agent in enumerate(agents):
            values = []
            for count in counts:
                episodes = results_by_count[count].get(agent, [])
                values.append(mean(row[key] for row in episodes) if episodes else float("nan"))
            axis.plot(counts, values, marker=markers[index % len(markers)], linewidth=1.8,
                      label=POLICY_LABELS.get(agent, agent))
        axis.set(title=label, xlabel="Number of elevators", xticks=counts)
        axis.grid(axis="y", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(agents), frameon=False)
    plot_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_file, dpi=160)
    print(f"Fleet comparison plot saved to {plot_file}")


def plot_evaluation_metrics(results, labels, title, x_label, plot_file):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 6), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(title)
    for axis, (key, label) in zip(figure.subplots(2, 3).flat, EVALUATION_METRICS):
        values = [result[key] for result in results]
        bars = axis.bar(labels, values, color="#246784", width=0.5)
        if len(labels) <= 10:
            axis.bar_label(bars, fmt="%.5g", padding=3)
        axis.margins(y=0.25)
        axis.set(title=label, xlabel=x_label)

    plot_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_file, dpi=160)
