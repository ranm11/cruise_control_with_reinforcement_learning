import numpy as np
import torch


class Buffer:
    def __init__(self, num_states, num_actions,
                 buffer_capacity=100000, batch_size=64,
                 device="cpu"):

        self.buffer_capacity = buffer_capacity
        self.batch_size = batch_size
        self.device = device

        # Number of stored transitions
        self.buffer_counter = 0

        # Replay buffers
        self.state_buffer = np.zeros(
            (buffer_capacity, num_states), dtype=np.float32
        )
        self.action_buffer = np.zeros(
            (buffer_capacity, num_actions), dtype=np.float32
        )
        self.reward_buffer = np.zeros(
            (buffer_capacity, 1), dtype=np.float32
        )
        self.next_state_buffer = np.zeros(
            (buffer_capacity, num_states), dtype=np.float32
        )

    def record(self, obs_tuple):
        """
        obs_tuple = (state, action, reward, next_state)
        """
        index = self.buffer_counter % self.buffer_capacity

        self.state_buffer[index] = obs_tuple[0]
        self.action_buffer[index] = obs_tuple[1]
        self.reward_buffer[index] = obs_tuple[2]
        self.next_state_buffer[index] = obs_tuple[3]

        self.buffer_counter += 1

    def get_mini_batch(self):
        record_range = min(self.buffer_counter, self.buffer_capacity)

        batch_indices = np.random.choice(
            record_range,
            self.batch_size,
            replace=False
        )

        state_batch = torch.as_tensor(
            self.state_buffer[batch_indices],
            dtype=torch.float32,
            device=self.device,
        )

        action_batch = torch.as_tensor(
            self.action_buffer[batch_indices],
            dtype=torch.float32,
            device=self.device,
        )

        reward_batch = torch.as_tensor(
            self.reward_buffer[batch_indices],
            dtype=torch.float32,
            device=self.device,
        )

        next_state_batch = torch.as_tensor(
            self.next_state_buffer[batch_indices],
            dtype=torch.float32,
            device=self.device,
        )

        return state_batch, action_batch, reward_batch, next_state_batch