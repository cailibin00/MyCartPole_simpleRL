import gymnasium as gym
import torch , time
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt

# --- 1. 配置参数 (Hyperparameters) ---
class Config:
    ENV_NAME = "CartPole-v1"
    LEARNING_RATE = 1e-4      # 降低学习率以获得更稳定的收敛
    GAMMA = 0.99              # 折扣因子
    BUFFER_SIZE = 10000       # 经验池容量
    BATCH_SIZE = 128          # 批量大小
    EPSILON_START = 1.0       # 初始探索率
    EPSILON_END = 0.05        # 最小探索率
    EPSILON_DECAY = 0.995     # 衰减率
    TARGET_UPDATE_FREQ = 10   # 目标网络更新频率 (episodes)
    NUM_EPISODES = 1000        # 总训练回合
    HIDDEN_DIM = 128          # 隐藏层维度
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 2. 经验回放池 (Replay Buffer) ---
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (
            torch.FloatTensor(np.array(state)).to(Config.DEVICE),
            torch.LongTensor(action).unsqueeze(1).to(Config.DEVICE),
            torch.FloatTensor(reward).unsqueeze(1).to(Config.DEVICE),
            torch.FloatTensor(np.array(next_state)).to(Config.DEVICE),
            torch.FloatTensor(done).unsqueeze(1).to(Config.DEVICE)
        )

    def __len__(self):
        return len(self.buffer)

# --- 3. Q 网络 (Q-Network) ---
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, Config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(Config.HIDDEN_DIM, Config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(Config.HIDDEN_DIM, Config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(Config.HIDDEN_DIM, action_dim)
        )
        
    def forward(self, x):
        return self.net(x)

# --- 4. DQN 智能体 (Agent) ---
class DQNAgent:
    def __init__(self, state_dim, action_dim):
        self.action_dim = action_dim
        self.epsilon = Config.EPSILON_START
        
        # 策略网络 (当前网络) & 目标网络
        self.policy_net = QNetwork(state_dim, action_dim).to(Config.DEVICE)
        self.target_net = QNetwork(state_dim, action_dim).to(Config.DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval() # 目标网络仅用于推断，不进行反向传播
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=Config.LEARNING_RATE)
        self.memory = ReplayBuffer(Config.BUFFER_SIZE)

    def select_action(self, state):
        # Epsilon-Greedy 策略
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        else:
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(Config.DEVICE)
                q_values = self.policy_net(state_t)
                return q_values.argmax().item()

    def update_epsilon(self):
        self.epsilon = max(Config.EPSILON_END, self.epsilon * Config.EPSILON_DECAY)

    def train_step(self):
        if len(self.memory) < Config.BATCH_SIZE:
            return
        
        # 1. 采样
        states, actions, rewards, next_states, dones = self.memory.sample(Config.BATCH_SIZE)

        # 2. 计算当前 Q(s, a)
        # gather(1, actions) 选取实际执行动作对应的 Q 值
        curr_q = self.policy_net(states).gather(1, actions)

        # 3. 计算目标 Q_target = r + gamma * max Q_target(s', a')
        # 使用 max(1)[0] 获取最大值，并 detach 防止梯度传导至目标网络
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0].unsqueeze(1)
            expected_q = rewards + (Config.GAMMA * next_q * (1 - dones))

        # 4. 计算 Loss (使用 SmoothL1Loss 增强稳定性)
        loss = nn.MSELoss()(curr_q, expected_q)

        # 5. 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪：防止梯度爆炸
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

    def update_target_net(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

# --- 5. 主训练流程 ---
def train():
    env = gym.make(Config.ENV_NAME)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = DQNAgent(state_dim, action_dim)
    rewards_history = []
    
    print(f"Start Training on {Config.DEVICE}...")
    
    for episode in range(Config.NUM_EPISODES):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            # 只有 terminated (杆子倒了/出界) 才是真正的失败，done=1
            # truncated (时间耗尽) 不应该视为失败，对价值估计来说未来仍有价值
            done_mask = 1.0 if terminated else 0.0
            
            # 存入经验
            agent.memory.push(state, action, reward, next_state, done_mask)
            
            state = next_state
            episode_reward += reward
            
            # 更新网络
            agent.train_step()
            
            done = terminated or truncated

        # 更新 Epsilon 和 记录数据
        agent.update_epsilon()
        rewards_history.append(episode_reward)
        
        # 更新目标网络
        if episode % Config.TARGET_UPDATE_FREQ == 0:
            agent.update_target_net()
            
        if episode % 20 == 0:
            avg_reward = np.mean(rewards_history[-20:])
            print(f"Episode {episode}, Avg Reward: {avg_reward:.2f}, Epsilon: {agent.epsilon:.2f}")
            if avg_reward >= 495: # CartPole-v1 最高分 500
                print(f"Solved at episode {episode}!")
                break
    
    env.close()
    # 保存模型
    torch.save(agent.policy_net.state_dict(), f"output/{Config.ENV_NAME}_dqn.pth")

    # 简单的绘图
    plt.plot(rewards_history)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('DQN Training on CartPole-v1')
    plt.show()
    return agent

# --- 6. 可视化函数 (新增) ---
def visualize_model(agent, num_episodes=3):
    """
    创建一个新的环境窗口来展示训练好的模型。
    使用 render_mode='human' 是看到动画的关键。
    """
    print(f"\n=== Visualizing Model for {num_episodes} episodes ===")
    print("Pop-up window should appear now...")
    
    # 关键点：这里必须指定 render_mode='human'，否则不会弹出游戏窗口
    env = gym.make(Config.ENV_NAME, render_mode='human')
    
    # 测试时，我们不需要随机探索，将 epsilon 设为 0，完全展示训练好的策略
    agent.epsilon = 0.0
    
    for i in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # 渲染由 gym 环境自动处理，我们只需要 step
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            state = next_state
            episode_reward += reward
            done = terminated or truncated
            
            # 关键优化：加入延时！
            # 否则模型计算太快（几毫秒跑完），肉眼根本看不清动画细节
            time.sleep(0.02) 
            
        print(f"Test Episode {i+1}: Reward = {episode_reward}")
        time.sleep(0.5) # 回合间稍微停顿
    
    env.close()
    print("=== Visualization Finished ===")
#加载预训练模型
def load_model(env_name):
    model = DQNAgent(4, 2)
    model.policy_net.load_state_dict(torch.load(f"output/{env_name}_dqn.pth" , weights_only=True))
    model.policy_net.eval()
    return model

if __name__ == "__main__":
    agent = train()
    visualize_model(agent)

    
    