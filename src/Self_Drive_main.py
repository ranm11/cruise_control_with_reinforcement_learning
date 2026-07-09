import numpy as np
import torch
import matplotlib.pyplot as plt

from lane_gym import CarLaneTrackingEnv
from replay_buffer import Buffer
from DDPG_network import DDPGNetwork


enable_lane_curvature = True
speed_update_enable = True

env = CarLaneTrackingEnv(enable_lane_curvature)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_states = env.observation_space.shape[0]
num_actions = env.action_space.shape[0]

print(f"State dimension : {num_states}")
print(f"Action dimension: {num_actions}")

upper_bound = env.action_space.high[0]
lower_bound = env.action_space.low[0]

print(f"Max action: {upper_bound}")
print(f"Min action: {lower_bound}")

###################################################
# Hyperparameters
###################################################

total_episodes = 900

buffer = Buffer(
    num_states,
    num_actions,
    buffer_capacity=50000,
    batch_size=64,
    device=device,
)

ddpg = DDPGNetwork(
    num_states,
    num_actions,
    lower_bound,
    upper_bound,
    device=device,
)

ep_reward_list = []
avg_reward_list = []

###################################################
# Training
###################################################

for episode in range(total_episodes):

    state = env.reset()

    # Gymnasium compatibility
    if isinstance(state, tuple):
        state = state[0]

    episode_reward = 0

    done = False

    while not done:

        ###################################################
        # Select action
        ###################################################

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

        action = ddpg.policy(state_tensor)

        ###################################################
        # Environment step
        ###################################################

        step_result = env.step(action)

        # Support Gym and Gymnasium
        if len(step_result) == 4:
            next_state, reward, done, _ = step_result
        else:
            next_state, reward, terminated, truncated, _ = step_result
            done = terminated or truncated

        env.render()

        ###################################################
        # Optional speed update
        ###################################################

        if speed_update_enable:

            current_speed = (
                next_state[2] * env.speedNormalizeFactor
            )

            updated_speed = (
                current_speed + 0.1
                if current_speed < 27
                else 28
            )

            env.SpeedUpdate(updated_speed)

        ###################################################
        # Store transition
        ###################################################

        buffer.record(
            (
                state,
                action,
                reward,
                next_state,
            )
        )

        episode_reward += reward

        ###################################################
        # Learn
        ###################################################

        if buffer.buffer_counter >= buffer.batch_size:

            (
                state_batch,
                action_batch,
                reward_batch,
                next_state_batch,
            ) = buffer.get_mini_batch()

            critic_loss, actor_loss = ddpg.update(
                state_batch,
                action_batch,
                reward_batch,
                next_state_batch,
            )

        ###################################################
        # Move to next state
        ###################################################

        state = next_state

    ###################################################
    # Logging
    ###################################################

    ep_reward_list.append(episode_reward)

    avg_reward = np.mean(ep_reward_list[-40:])
    avg_reward_list.append(avg_reward)

    print(
        f"Episode {episode:4d} | "
        f"Reward: {episode_reward:8.2f} | "
        f"Average(40): {avg_reward:8.2f}"
    )

###################################################
# Plot
###################################################

plt.figure(figsize=(10, 5))
plt.plot(avg_reward_list)
plt.xlabel("Episode")
plt.ylabel("Average Reward (40)")
plt.title("DDPG Training")
plt.grid(True)
plt.show()