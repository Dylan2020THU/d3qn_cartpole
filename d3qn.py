import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import gymnasium as gym
from collections import deque
import random



class D3QN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(D3QN, self).__init__()

        # 公共特征层
        self.feature_layer = nn.Sequential(nn.Linear(state_dim, hidden_dim),
            nn.ReLU())

        # 价值流
        self.value_layer = nn.Sequential(nn.Linear(hidden_dim, hidden_dim),
                                         nn.ReLU(),
                                         nn.Linear(hidden_dim, 1))

        # 优势流
        self.advantage_layer = nn.Sequential(nn.Linear(hidden_dim, hidden_dim),
                                             nn.ReLU(),
                                             nn.Linear(hidden_dim, action_dim))

    def forward(self, x):
        features = self.feature_layer(x)
        value = self.value_layer(features)
        advantage = self.advantage_layer(features)

        # Dueling Aggregation: Q = V + (A- mean(A))
        q_values = value + (advantage-advantage.mean(dim=1, keepdim=True))

        return q_values


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity) # double-ended queue

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        states, actions, rewards, next_states, dones = zip(*random.sample(self.buffer, batch_size))
        return np.array(states), actions, rewards, np.array(next_states), dones

    def __len__(self):
        return len(self.buffer)

class D3QNAgent:
    def __init__(self, state_dim, action_dim, learning_rate=1e-3, gamma=0.99, buffer_size=10000, tau=0.003,
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.999, batch_size=64):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.buffer_size = buffer_size
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.tau = tau
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.device = torch.device( "cuda" if torch.cuda.is_available() else "cpu")

        # Initialize neural networks: online network, target network
        self.online_net = D3QN(self.state_dim, self.action_dim).to(self.device)
        self.target_net = D3QN(self.state_dim, self.action_dim).to(self.device)

        # Copy the param of online net to target net
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()  # not for training, evaluation only

        # Initialize the optimizer
        self.optimizer = optim.Adam(self.online_net.parameters(), lr= self.learning_rate)

        # Initialize the experience buffer
        self.buffer = ReplayBuffer(self.buffer_size)

    def select_action(self, state):
        # Epislon-greedy policy
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        else:
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.online_net(state)
            return q_values.argmax().item()

    def learn(self):
        if len(self.buffer) < self.batch_size:
            return

        # Sample
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Double DQN
        # 1.Select the action using online net
        next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)

        # 2.Evaluate the action using target net
        next_q_values = self.target_net(next_states).gather(1, next_actions)

        # 3.Calculate target Q value
        target_q_values = (rewards + self.gamma * next_q_values * (1 - dones))

        # 4.Calculate current Q value using online net
        current_q_values = self.online_net(states).gather(1, actions)

        # 5.Loss
        loss = F.mse_loss(current_q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        for param in self. online_net.parameters():
            param.grad.data.clamp_(-1,1)
        self.optimizer.step()

        # 6.Update target net using soft update
        for target_param, online_param in zip(self.target_net.parameters(), self.online_net.parameters()):
            target_param.data.copy_(self.tau * online_param.data + (1.0 - self.tau)*target_param.data)

        # 7.Update epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

def train(num_episode, num_step):
    env = gym.make(id="CartPole-v1", render_mode=None)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = D3QNAgent(state_dim, action_dim)

    EPISODE_REWARD_BUFFER = []
    for episode_i in range(num_episode):
        state, _ = env.reset()
        episode_reward = 0
        for step_i in range(num_step):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.buffer.push(state, action, reward, next_state, done)
            agent.learn()
            state = next_state
            episode_reward += reward

            if done:
                break
        EPISODE_REWARD_BUFFER.append(episode_reward)

        print(f"Episode {episode_i+1}/{num_episode}, Reward: {episode_reward}, Epsilon: {agent.epsilon:.2f}")

        # Check if converged
        if np.mean(EPISODE_REWARD_BUFFER[-10:]) >= 300 and len(EPISODE_REWARD_BUFFER) >= 50:
            print(f"This env is solved in {episode_i+1} episodes!")
            break

    env.close()

    # Save model
    save_dir = "./agent"
    if not os.path.join(save_dir):
        os.makedirs(save_dir)
    model_path = os.path.join(save_dir, "d3qn_cartpole.pth")

    torch.save(agent.online_net.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    return EPISODE_REWARD_BUFFER

def test(num_test_episode):
    env = gym.make(id="CartPole-v1", render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = D3QNAgent(state_dim, action_dim)

    # Load model
    save_dir = "./agent"
    model_path = os.path.join(save_dir, "d3qn_cartpole.pth")
    agent.online_net.load_state_dict(torch.load(model_path, map_location=agent.device))
    agent.online_net.eval() # Set to evaluate
    agent.epsilon = 0.0

    TOTAL_SCORE_BUFFER = []
    for test_episode_i in range(num_test_episode):
        state, _ = env.reset()
        done =False
        total_score = 0
        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = next_state
            total_score += reward
        TOTAL_SCORE_BUFFER.append(total_score)
        print(f"Test Episode {test_episode_i+1}/{num_test_episode}, Score: {total_score}")
    env.close()
    return TOTAL_SCORE_BUFFER

if __name__ == "__main__":
    IS_TRAIN = False
    if IS_TRAIN:
        EPISODE_REWARDS = train(num_episode=500, num_step=500)
        plt.plot(EPISODE_REWARDS)
        plt.title("Training Reward")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.show()

    IS_TEST = input("Do you want to test the agent? (y/n)")
    if IS_TEST == "y" or IS_TEST == "Y":
        TOTAL_SCORE = test(num_test_episode=10)
        plt.plot(TOTAL_SCORE)
        plt.title("Test Score")
        plt.xlabel("Episode")
        plt.ylabel("Score")
        plt.show()
