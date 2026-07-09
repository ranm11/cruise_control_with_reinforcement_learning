import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ou_Noise_generator import OUActionNoise


class Actor(nn.Module):
    def __init__(self, num_states, num_actions, upper_bound):
        super().__init__()

        self.upper_bound = upper_bound

        self.net = nn.Sequential(
            nn.Linear(num_states, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions),
            nn.Tanh()
        )

        # Equivalent to RandomUniform(-0.003, 0.003)
        nn.init.uniform_(self.net[-2].weight, -3e-3, 3e-3)
        nn.init.uniform_(self.net[-2].bias, -3e-3, 3e-3)

    def forward(self, state):
        return self.net(state) * self.upper_bound


class Critic(nn.Module):
    def __init__(self, num_states, num_actions):
        super().__init__()

        self.state_net = nn.Sequential(
            nn.Linear(num_states, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU()
        )

        self.action_net = nn.Sequential(
            nn.Linear(num_actions, 32),
            nn.ReLU()
        )

        self.q_net = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, state, action):
        s = self.state_net(state)
        a = self.action_net(action)
        x = torch.cat([s, a], dim=1)
        return self.q_net(x)


class DDPGNetwork:

    def __init__(self,
                 num_states,
                 num_actions,
                 lower_bound,
                 upper_bound,
                 device="cpu"):

        self.device = device

        self.NOF_states = num_states
        self.NOF_actions = num_actions

        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

        self.gamma = 0.99
        self.tau = 0.005

        self.std_dev = 0.2
        self.ou_noise = OUActionNoise(
            mean=np.zeros(num_actions),
            std_deviation=self.std_dev * np.ones(num_actions)
        )

        self.actor_model = Actor(
            num_states,
            num_actions,
            upper_bound
        ).to(device)

        self.critic_model = Critic(
            num_states,
            num_actions
        ).to(device)

        self.target_actor = copy.deepcopy(self.actor_model)
        self.target_critic = copy.deepcopy(self.critic_model)

        self.actor_optimizer = optim.Adam(
            self.actor_model.parameters(),
            lr=1e-3
        )

        self.critic_optimizer = optim.Adam(
            self.critic_model.parameters(),
            lr=2e-3
        )

        self.critic_loss = nn.MSELoss()

    def policy(self, state):

        self.actor_model.eval()

        with torch.no_grad():

            if not torch.is_tensor(state):
                state = torch.FloatTensor(state)

            if state.ndim == 1:
                state = state.unsqueeze(0)

            state = state.to(self.device)

            action = self.actor_model(state).cpu().numpy()[0]

        self.actor_model.train()

        action += self.ou_noise()

        action = np.clip(
            action,
            self.lower_bound,
            self.upper_bound
        )

        return action

    def update_target(self):

        for target_param, param in zip(
                self.target_actor.parameters(),
                self.actor_model.parameters()):

            target_param.data.copy_(
                self.tau * param.data +
                (1 - self.tau) * target_param.data
            )

        for target_param, param in zip(
                self.target_critic.parameters(),
                self.critic_model.parameters()):

            target_param.data.copy_(
                self.tau * param.data +
                (1 - self.tau) * target_param.data
            )

    def update(self,
               state_batch,
               action_batch,
               reward_batch,
               next_state_batch):

        ##################################
        # Critic update
        ##################################

        with torch.no_grad():

            target_actions = self.target_actor(next_state_batch)

            y = reward_batch + self.gamma * self.target_critic(
                next_state_batch,
                target_actions
            )

        critic_value = self.critic_model(
            state_batch,
            action_batch
        )

        critic_loss = self.critic_loss(
            critic_value,
            y
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        ##################################
        # Actor update
        ##################################

        actions = self.actor_model(state_batch)

        actor_loss = -self.critic_model(
            state_batch,
            actions
        ).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        ##################################
        # Soft target update
        ##################################

        self.update_target()

        return critic_loss.item(), actor_loss.item()