
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .network import DQN
from .replay_buffer import ReplayBuffer


EMPTY_LOAD_TOLERANCE = 1e-9


class DQNCheckpointMismatch(ValueError):
    """The checkpoint dimensions differ from the evaluation environment."""


class DQNAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        learning_rate=1e-3,
        gamma=0.99,
        buffer_capacity=100000,
        batch_size=64,
        target_update_frequency=1000,
        device=None,
        observed_elevators=None,
        masked_dispatch=False,
        seed=None,
    ):
        """Initialize the DQN agent"""

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.observed_elevators = observed_elevators
        self.masked_dispatch = masked_dispatch
        self._random = random.Random(seed)
        self.training_episode_rewards = []
        self.training_config = None

        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_frequency = target_update_frequency

        # Select CPU or GPU
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        # Policy network
        self.policy_network = DQN(
            state_dim,
            action_dim
        ).to(self.device)

        # Target network
        self.target_network = DQN(
            state_dim,
            action_dim
        ).to(self.device)

        # Initially, both networks have identical weights
        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )

        self.target_network.eval()

        # Optimizer and loss function
        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=learning_rate
        )

        self.loss_function = nn.MSELoss()

        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_capacity, rng=self._random)

        self.learn_steps = 0

    @staticmethod
    def get_state(observation, observed_elevators=None):
        """
        Convert a raw MansionState into one numerical state per elevator.

        Each elevator receives the full building state, its own identity,
        and the outstanding passenger requests.
        """

        elevator_states = observation.ElevatorStates
        upward = observation.RequiringUpwardFloors
        downward = observation.RequiringDownwardFloors

        num_elevators = len(elevator_states)
        num_floors = elevator_states[0].MaximumFloor

        features = []

        for elevator_id, elevator in enumerate(elevator_states):

            elevator_features = []
            visible_ids = range(num_elevators)
            if observed_elevators is not None and observed_elevators < num_elevators:
                peers = sorted(
                    (i for i in visible_ids if i != elevator_id),
                    key=lambda i: (abs(elevator_states[i].Floor - elevator.Floor), i),
                )
                visible_ids = sorted([elevator_id, *peers[:observed_elevators - 1]])

            for i in visible_ids:
                other = elevator_states[i]
                elevator_features.extend([
                    other.Floor / other.MaximumFloor,
                    other.Velocity / other.MaximumSpeed
                    if other.MaximumSpeed != 0 else 0.0,
                    float(other.Direction),
                    other.DoorState,
                    float(other.DoorIsOpening),
                    float(other.DoorIsClosing),
                    other.LoadWeight / other.MaximumLoad
                    if other.MaximumLoad != 0 else 0.0,
                    other.CurrentDispatchTarget / other.MaximumFloor
                    if other.MaximumFloor != 0 else 0.0,
                ])

            # Identity of the elevator making the decision.
            elevator_features.extend([
                1.0 if i == elevator_id else 0.0
                for i in visible_ids
            ])

            # Outstanding upward requests.
            elevator_features.extend([
                1.0 if floor in upward else 0.0
                for floor in range(1, num_floors + 1)
            ])

            # Outstanding downward requests.
            elevator_features.extend([
                1.0 if floor in downward else 0.0
                for floor in range(1, num_floors + 1)
            ])

            features.append(elevator_features)

        return features


    def action_to_command(self, action_index, num_floors):
        """Convert a discrete action into a two-value LiftSim command."""

        if not 0 <= action_index < self.action_dim:
            raise ValueError("Action index is outside the action space.")

        real_dim = 2 * num_floors

        if action_index == real_dim:
            return [0, 0]

        if action_index == real_dim + 1:
            return [-1, 1]

        if action_index < num_floors:
            return [action_index + 1, 1]

        return [action_index - num_floors + 1, -1]

    def actions_to_commands(self, action_indices, observation):
        """Convert all elevator actions into a flattened LiftSim command."""

        num_floors = observation.ElevatorStates[0].MaximumFloor

        commands = []

        for action_index in action_indices:
            commands.extend(
                self.action_to_command(int(action_index), num_floors)
            )

        return commands
    

    def select_action(self, state, epsilon=0.0, mask=None):
        """
        Select an action using an epsilon-greedy policy.

        With probability epsilon, choose a random action.
        Otherwise, choose the action with the highest Q-value.
        """

        if epsilon > 0 and self._random.random() < epsilon:
            if mask is not None:
                return int(self._random.choice(np.flatnonzero(mask)))
            return self._random.randrange(self.action_dim)

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_network(state_tensor)

        if mask is not None:
            q_values = q_values.masked_fill(~torch.as_tensor(mask, device=self.device), -torch.inf)
        return q_values.argmax(dim=1).item()

    def dispatch_masks(self, observation):
        """Allow idle cars to claim active, unassigned hall calls."""
        cars = observation.ElevatorStates
        floors = cars[0].MaximumFloor
        active_calls = {
            (floor, direction)
            for direction, requests in ((1, observation.RequiringUpwardFloors),
                                        (-1, observation.RequiringDownwardFloors))
            for floor in requests
        }
        occupied = {
            (car.CurrentDispatchTarget, car.DispatchTargetDirection)
            for car in cars if car.CurrentDispatchTarget > 0
        }
        calls = active_calls - occupied
        masks = np.zeros((len(cars), self.action_dim), dtype=bool)
        for index, car in enumerate(cars):
            # Boarding and unloading can leave a tiny positive load on an empty car.
            idle = (car.CurrentDispatchTarget <= 0 and not car.ReservedTargetFloors
                    and abs(car.Velocity) < 0.04 and car.DoorState < 0.03
                    and not car.DoorIsOpening and not car.DoorIsClosing
                    and car.LoadWeight <= EMPTY_LOAD_TOLERANCE)
            if idle:
                for floor, direction in calls:
                    masks[index, floor - 1 + (floors if direction == -1 else 0)] = True
            masks[index, -1] = not masks[index].any()
        return masks

    def select_dispatches(self, observation, states, epsilon=0.0):
        masks = self.dispatch_masks(observation)
        cars = observation.ElevatorStates
        floors = cars[0].MaximumFloor
        # Give the car closest to a feasible call first choice.
        eligible = [index for index, mask in enumerate(masks) if not mask[-1]]
        eligible.sort(key=lambda index: min(
            abs(cars[index].Floor - (action % floors + 1))
            for action in np.flatnonzero(masks[index])
        ))
        actions = [self.action_dim - 1] * len(cars)
        for index in eligible:
            if masks[index].any():
                action = self.select_action(states[index], epsilon, masks[index])
                actions[index] = action
                masks[:, action] = False
        return actions

    def act(self, observation):
        """
        Select greedy action for each elevator.
        
        Accepts a raw MansionState and returns commands in the format
        expected by LiftSim.step().
        """

        states = self.get_state(observation, self.observed_elevators)
        if self.masked_dispatch:
            action_indices = self.select_dispatches(observation, states)
        else:
            action_indices = [self.select_action(state) for state in states]

        return self.actions_to_commands(action_indices, observation)
    

    def store_transition(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_mask=None,
    ):
        """Store an experience in the replay buffer."""

        self.replay_buffer.add(
            np.array(state, dtype=np.float32, copy=True),
            action,
            reward,
            np.array(next_state, dtype=np.float32, copy=True),
            done,
            next_mask,
        )

    def learn(self):
        """Sample experiences and perform one DQN update."""

        if len(self.replay_buffer) < self.batch_size:
            return None

        # Sample a batch of experiences
        states, actions, rewards, next_states, dones, next_masks = (
            self.replay_buffer.sample(self.batch_size)
        )

        # Convert sampled experiences into tensors
        states = torch.tensor(
            np.array(states),
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.tensor(
            actions,
            dtype=torch.long,
            device=self.device
        ).unsqueeze(1)

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(1)

        next_states = torch.tensor(
            np.array(next_states),
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.tensor(
            dones,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(1)

        # Calculate current Q-values for the selected actions
        current_q_values = self.policy_network(states).gather(1, actions)

        # Calculate target Q-values
        with torch.no_grad():
            next_values = self.target_network(next_states)
            if any(mask is not None for mask in next_masks):
                unrestricted = np.ones(self.action_dim, dtype=bool)
                masks = torch.as_tensor(
                    np.stack([mask if mask is not None else unrestricted for mask in next_masks]),
                    device=self.device,
                )
                next_values = next_values.masked_fill(~masks, -torch.inf)
            next_q_values = next_values.max(dim=1, keepdim=True).values

            target_q_values = (
                rewards
                + self.gamma * (1 - dones) * next_q_values
            )

        # Calculate loss
        loss = self.loss_function(current_q_values,target_q_values)

        # Update policy network
        self.optimizer.zero_grad()
        loss.backward()

        # Limit large gradients for more stable updates
        nn.utils.clip_grad_norm_(
            self.policy_network.parameters(),
            max_norm=10.0
        )

        self.optimizer.step()

        # Periodically update the target network
        self.learn_steps += 1

        if self.learn_steps % self.target_update_frequency == 0:
            self.target_network.load_state_dict(
                self.policy_network.state_dict()
            )

        return loss.item()

    def load_checkpoint(self, checkpoint_path):
        """Load trained policy weights and any saved training history."""

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device
        )

        # Verify network dimensions match the checkpoint
        if checkpoint["state_dim"] != self.state_dim:
            raise DQNCheckpointMismatch("Checkpoint state dimension mismatch.")
        if checkpoint["action_dim"] != self.action_dim:
            raise DQNCheckpointMismatch("Checkpoint action dimension mismatch.")

        self.masked_dispatch = checkpoint.get("masked_dispatch", False)
        self.policy_network.load_state_dict(
            checkpoint["policy_network"]
        )
        self.policy_network.eval()
        self.training_episode_rewards = checkpoint.get("training_episode_rewards", [])
        self.training_config = checkpoint.get("training_config")

        print(f"DQN checkpoint loaded from: {checkpoint_path}")
