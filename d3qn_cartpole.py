import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import gymnasium as gym  # 如果报错没有 gymnasium，请使用 pip install gymnasium[classic_control]
import random
from collections import deque
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. 网络定义 (Dueling 架构)
# ==========================================
class D3QN(nn.Module):
    def __init__(self, state_dim, action_dim,
                 hidden_dim=64):
        super(D3QN, self).__init__()
        
        # 公共特征层
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            # nn.Linear(hidden_dim, hidden_dim),
            # nn.ReLU()
        )
        
        # 优势流 (Advantage Stream): 估计动作优势 A(s, a)
        self.advantage_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        # 价值流 (Value Stream): 估计状态价值 V(s)
        self.value_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        features = self.feature_layer(x)
        
        advantage = self.advantage_layer(features)
        value = self.value_layer(features)
        
        # Dueling 合并公式: Q = V + (A - mean(A))
        # 减去均值是为了保证 V 和 A 的可识别性
        # (Identifiability)
        # TODO
        q_values = (value +
                    (advantage -
                     advantage.mean(dim=1,keepdim=True)))
        # TODO advantage 是一个形状为 (64, 2) 的张量。
        # dim=1：表示沿着第 1 个维度（列/动作维度）求平均值。
        # 也就是对每一行（每个样本），算出它所有动作优势值的平均数。
        # keepdim=True：表示保持维度不变。
        # 如果不加 keepdim=True，结果形状会变成 (64,)。
        # 加了 keepdim=True，结果形状会变成 (64, 1)。
        
        return q_values

# ==========================================
# 2. 经验回放池 (Replay Buffer)
# ==========================================
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
        # TODO double-ended queue，双端队列
        # 主要利用maxlen自动溢出：当队列装满10000个后，
        # 如果再往里 append 一个新数据，
        # 最老的那一个数据（队头）会自动被挤出去（删除）
        # TODO 不需要手动写 if len(list) > max: list.pop(0)
        # TODO 对比：
        # 末端添加append: deuqe(O(1)); list(O(1))
        # 头部删除pop(0): deque(O(1)); list(O(N))
    
    def push(self, state, action, reward,
             next_state, done):
        self.buffer.append((state, action,
                            reward, next_state, done))
    
    def sample(self, batch_size):
        # TODO
        (state, action, reward,
         next_state, done) = (
            zip(*random.sample(self.buffer, batch_size)))
        return (np.array(state), action,
                reward, np.array(next_state), done)
    
    def __len__(self):
        return len(self.buffer)
        # TODO 这是 Python 的一个魔法方法 (Magic Method)，
        #  它的作用是让你的对象支持 len() 操作。

# ==========================================
# 3. D3QN 智能体 (Double + Dueling)
# ==========================================
class D3QNAgent:
    def __init__(self, state_dim, action_dim,
                 learning_rate=1e-3, gamma=0.99,
                 buffer_size=10000, tau=0.003, epsilon_start=1.0,
                 epsilon_end=0.01, epsilon_decay=0.999,
                 batch_size=64):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = tau
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.device = (
            torch.device(
                "cuda" if torch.cuda.is_available()
                else "cpu"))
        

        # 初始化 评估网络 (Main Net) 和 目标网络 (Target Net)
        self.online_net = (
            D3QN(state_dim, action_dim).to(self.device))
        self.target_net = (
            D3QN(state_dim, action_dim).to(self.device))
        
        # 复制参数，保证初始状态一致
        self.target_net.load_state_dict(
            self.online_net.state_dict())
        self.target_net.eval()
        # TODO 目标网络不需要计算梯度，设置为评估模式。
        # TODO .eval主要用于Dropout层和BatchNorm层

        self.optimizer = optim.Adam(
            self.online_net.parameters(),
            lr=learning_rate)
        # TODO Adam为自适应梯度下降方法
        self.buffer = ReplayBuffer(buffer_size)
        
    def select_action(self, state):
        # Epsilon-Greedy 策略
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        else:
            state = (torch.FloatTensor(
                    state).unsqueeze(0).to(self.device))
            with torch.no_grad():
                # TODO 此刻只是在使用模型做预测，而不训练模型
                q_values = self.online_net(state)
            return q_values.argmax().item()
            # TODO argmax()：寻找最大值的索引
            # TODO .item()：把张量变成数字

    def learn(self):
        if len(self.buffer) < self.batch_size:
            return

        # 采样数据
        (states, actions, rewards, next_states,
         dones) = self.buffer.sample(self.batch_size)

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(
            actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(
            rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(
            next_states).to(self.device)
        dones = torch.FloatTensor(
            dones).unsqueeze(1).to(self.device)

        # ---------------------------------------------------------
        # 核心逻辑：Double DQN 的目标值计算
        # 公式: Y = R + gamma * Target_Net(next_state, argmax(Main_Net(next_state)))
        # ---------------------------------------------------------
        
        # 1. 动作选择 (使用 Online Net)
        next_actions = self.online_net(
            next_states).argmax(dim=1, keepdim=True)
        
        # 2. 动作评估 (使用 Target Net)
        next_q_values = self.target_net(
            next_states).gather(1, next_actions)
        
        # 3. 计算目标 Q 值
        target_q_values = (rewards + self.gamma
                           * next_q_values * (1 - dones))

        # 4. 计算当前 Q 值 (使用 Main Net)
        current_q_values = self.online_net(
            states).gather(1, actions)

        # 5. 计算 Loss 并反向传播
        loss = F.mse_loss(current_q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        for param in self.online_net.parameters():
            param.grad.data.clamp_(-1, 1)
        self.optimizer.step()

        # 每次学习后进行软更新
        for target_param, local_param in zip(
                self.target_net.parameters(),
                self.online_net.parameters()):
            target_param.data.copy_(self.tau
                                    * local_param.data
                                    + (1.0 - self.tau)
                                    * target_param.data)

        # 更新 Epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon
                           * self.epsilon_decay)

def train(num_episode, num_step):
    env = gym.make("CartPole-v1", render_mode=None)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = D3QNAgent(state_dim, action_dim)
    EPISODE_REWARD_BUFFER = []

    for episode_i in range(num_episode):
        state, _ = env.reset()
        episode_reward = 0
        
        for step_i in range(num_step):
            action = agent.select_action(state)
            (next_state, reward, terminated, truncated,
             _) = env.step(action)
            done = terminated or truncated
            agent.buffer.push(state, action ,reward,
                              next_state, done)
            agent.learn()
            state = next_state
            episode_reward += reward
            if done:
                break

        EPISODE_REWARD_BUFFER.append(episode_reward)

        print(f"Episode {episode_i+1}/{num_episode}, "
              f"Reward: {episode_reward}, "
              f"Epsilon: {agent.epsilon:.2f}")

        # Check if converged
        if (np.mean(EPISODE_REWARD_BUFFER[-10:]) >= 300
                and len(EPISODE_REWARD_BUFFER) >= 50):
            print(f"This environment is solved in "
                  f"{episode_i+1} episodes!")
            break
    
    env.close()

    # 保存模型
    save_dir = "./agent"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    model_path = os.path.join(save_dir,
                              "d3qn_cartpole.pth")
    
    torch.save(agent.online_net.state_dict(),
               model_path)
    print(f"Model saved to {model_path}")

    return EPISODE_REWARD_BUFFER

def test(num_test_episodes):
    env = gym.make("CartPole-v1", render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = D3QNAgent(state_dim, action_dim)
    # 加载模型
    save_dir = "./agent"
    model_path = os.path.join(save_dir,
                              "d3qn_cartpole.pth")
    agent.online_net.load_state_dict(
        torch.load(model_path,
                   map_location=agent.device))
    agent.online_net.eval() # 设为评估模式
    agent.epsilon = 0.0 # test时关闭随机探索，完全使用模型决策

    TOTAL_SCORE_BUFFER = []
    for test_episode_i in range(num_test_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        while not done:
            action = agent.select_action(state)
            (next_state, reward, terminated,
             truncated, _) = env.step(action)
            done = terminated or truncated
            state = next_state
            total_reward += reward
        TOTAL_SCORE_BUFFER.append(total_reward)
        print(f"Test Episode {test_episode_i+1}"
              f"/{num_test_episodes}, "
              f"Reward: {total_reward}")
    env.close()
    return TOTAL_SCORE_BUFFER

if __name__ == "__main__":
    IS_TRAIN = 1

    if IS_TRAIN:
        EPISODE_REWARDS = train(num_episode=500, num_step=500)
        plt.plot(EPISODE_REWARDS)
        plt.title("Training Reward")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.show()
    IS_TEST = input("Do you want to test the agent? (y/n)")
    if IS_TEST == "y" or IS_TEST == "Y":
        TOTAL_SCORE = test(num_test_episodes=10)
        plt.plot(TOTAL_SCORE)
        plt.title("Test Reward")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.show()
    else:
        print("Bye bye.")