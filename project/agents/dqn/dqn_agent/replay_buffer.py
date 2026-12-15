
import random
from collections import deque


class ReplayBuffer:
    def __init__(self, capacity, rng=None):
        """Initialize the replay buffer."""

        self._rng = rng if rng is not None else random
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done, next_mask=None):
        """Store one experience."""

        experience = (
            state,
            action,
            reward,
            next_state,
            done,
            next_mask,
        )

        self.buffer.append(experience)

    def sample(self, batch_size):
        """Randomly sample a batch of experiences."""

        experiences = self._rng.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones, next_masks = zip(
            *experiences
        )

        return (
            states,
            actions,
            rewards,
            next_states,
            dones,
            next_masks,
        )

    def __len__(self):
        """Return the number of experiences currently stored."""

        return len(self.buffer)
