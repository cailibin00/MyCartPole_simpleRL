import torch.nn as nn
import torch
import random
import numpy as np
import gymnasium as gym
from collections import deque # 双向队列，用于高效地实现“经验回放池”


class QNet(nn.Module):
    def __init__(self, state_dim, output_dim , hidden_dim = 128):
        super(QNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


LEARNING_RATE = 0.001     # 学习率：决定网络学得有多快，太快容易学乱，太慢学不动
GAMMA = 0.99              # 折扣因子：0.99 意味着每多过一步，奖励打 99 折。防止智能体为了更远的奖励而在原地转圈
BUFFER_SIZE = 10000       # 经验池容量：最多存 10000 条记忆，满了就扔掉旧的
BATCH_SIZE = 64           # 批次大小：每次从记忆里随机抽 64 条数据来复习（训练）
EPSILON_START = 1.0       # 初始探索率：1.0 代表 100% 瞎走（因为刚开始什么都不知道）
EPSILON_END = 0.01        # 最终探索率：学成之后，保留 1% 的概率瞎走，保持一点好奇心
EPSILON_DECAY = 0.995     # 衰减率：每玩一局，探索率乘以 0.995，慢慢变小
TARGET_UPDATE = 10        # 目标网络更新频率：每 10 局把“老师”的讲义更新一下

env = gym.make("CartPole-v1")             # 创建游戏环境 "CartPole-v1"（倒立摆）
state_dim = env.observation_space.shape[0] # 获取状态数量，结果是 4 (位置, 速度, 角度, 角速度)
action_dim = env.action_space.n            # 获取动作数量，结果是 2 (向左推, 向右推)

policy_net = QNet(state_dim, action_dim) # 实例化【策略网络】：这是真正干活、时刻在学习的“学生”
target_net = QNet(state_dim, action_dim) # 实例化【目标网络】：这是暂时固定的“参考答案/老师”

target_net.load_state_dict(policy_net.state_dict()) # 把“学生”当前的脑子完全复制给“老师”，保证起点一样
target_net.eval() # 告诉 PyTorch，target_net 进入评估模式，不要计算梯度，也不要训练它

optimizer = torch.optim.Adam(policy_net.parameters(), lr=LEARNING_RATE) # 创建优化器，只负责更新 policy_net 的参数
replay_buffer = deque(maxlen=BUFFER_SIZE) # 创建一个最大长度为 10000 的队列，作为记忆库


epsilon = EPSILON_START # 初始化当前探索率，从 1.0 开始

def select_action(state):
    global epsilon # 声明我们要使用外部定义的全局变量 epsilon
    
    # --- 这是一个 Epsilon-Greedy 逻辑 ---
    # 生成一个 0 到 1 的随机小数。如果小于 epsilon (比如 0.9)，说明我们要“探索”
    if random.random() < epsilon:
        return env.action_space.sample() # 随机瞎选一个动作 (0 或 1)
    else:
        # 否则，我们要“利用”现在的知识，选个最好的
        with torch.no_grad(): # 这一步不需要计算梯度，为了省内存和加速
            # 把普通数组 state 变成 PyTorch 能读懂的 Tensor，并增加一个维度变成 [1, 4]
            state_t = torch.FloatTensor(state).unsqueeze(0)
            # 输入网络，得到两个动作的 Q 值，比如 [-0.5, 1.2]
            q_values = policy_net(state_t)
            # argmax() 找出最大值的索引（是 0 还是 1），.item() 把 Tensor 转回普通数字
            return q_values.argmax().item()

num_episodes = 500 # 设定总共玩 500 局游戏

for i_episode in range(num_episodes): # 开始循环每一局
    state, _ = env.reset() # 重置环境，开始新的一局。state 是初始状态（比如杆子稍微歪了一点）
    total_reward = 0       # 记录这局得了多少分
    done = False           # 标记这局游戏有没有结束
    
    while not done: # 只要游戏没结束，就一直循环每一帧
        # --- A. 玩一步 ---
        action = select_action(state) # 根据当前状态，用上面的函数选一个动作
        # 执行动作，环境返回：新状态、奖励、是否结束(terminated/truncated)、其他信息
        next_state, reward, terminated, truncated, _ = env.step(action)
        # 只要 terminated 或 truncated 有一个为 True，就算结束
        done = terminated or truncated
        
        # --- 这里的逻辑是人工修改奖励 ---
        # 原版游戏里，坚持住给 +1 分，倒了结束。
        # 这里修改为：如果没倒 (not done) 给奖励，如果倒了 (done) 强行扣 10 分，为了让机器更怕倒
        r = reward if not done else -10 

        # --- B. 存记忆 ---
        # 把这一瞬间发生的事打包成一个元组，塞进队列里
        replay_buffer.append((state, action, r, next_state, done))
        
        # 更新当前状态，准备下一帧
        state = next_state
        total_reward += reward # 累加显示用的分数（注意这里加的是原始 reward，不是修改后的 r）
        
        # --- C. 学习 (回顾) ---
        # 只有当记忆库里的存货超过 64 条，才开始学习，否则样本太少没法学
        if len(replay_buffer) > BATCH_SIZE:
            
            # C1. 随机抽查
            # 从记忆库里随机抓 64 条数据出来
            batch = random.sample(replay_buffer, BATCH_SIZE)
            # 这是一个 Python 技巧：把 [(s1,a1..), (s2,a2..)] 拆成 ([s1,s2..], [a1,a2..]...)
            state_batch, action_batch, reward_batch, next_state_batch, done_batch = zip(*batch)
            
            # 把这些数据全部转成 PyTorch 的 Tensor 格式，方便 GPU/CPU 批量计算
            state_batch = torch.FloatTensor(np.array(state_batch))             # 形状 [64, 4]
            action_batch = torch.LongTensor(action_batch).unsqueeze(1)         # 形状 [64, 1] (动作是整数)
            reward_batch = torch.FloatTensor(reward_batch).unsqueeze(1)        # 形状 [64, 1]
            next_state_batch = torch.FloatTensor(np.array(next_state_batch))   # 形状 [64, 4]
            done_batch = torch.FloatTensor(done_batch).unsqueeze(1)            # 形状 [64, 1] (0或1)
            
            # C2. 计算“我当时认为这一步值多少分” (Current Q)
            # policy_net(state_batch) 算出 64 个状态下，每个状态的 [Q_左, Q_右]
            # .gather(1, action_batch) 根据我当时实际选的动作，把对应的那个 Q 值提取出来
            current_q_values = policy_net(state_batch).gather(1, action_batch)
            
            # C3. 计算“这步实际值多少分” (Target Q)
            # with torch.no_grad() 表示这部分计算不需要反向传播，因为这是我们在计算“标准答案”
            with torch.no_grad():
                # 让目标网络看一眼“下一步的状态”，算出下一步 [Q_左, Q_右]
                # .max(1)[0] 挑出其中较大的那个 Q 值（代表未来最好的可能性）
                # .unsqueeze(1) 调整形状保持一致
                next_q_values = target_net(next_state_batch).max(1)[0].unsqueeze(1)
                
                # 贝尔曼方程核心公式： 目标值 = 拿到手的奖励 + 0.99 * 未来的最大奖励
                # *(1 - done_batch) 的意思是：如果游戏结束了(done=1)，就没有未来了，后面一项变成0
                expected_q_values = reward_batch + (GAMMA * next_q_values * (1 - done_batch))
            
            # C4. 算账 (计算误差)
            # 均方误差 (MSE)：比较“我预测的”和“实际算的”差多少
            loss = nn.MSELoss()(current_q_values, expected_q_values)
            
            # C5. 更新网络
            optimizer.zero_grad() # 清空之前的梯度残余
            loss.backward()       # 反向传播，计算梯度
            optimizer.step()      # 根据梯度更新 policy_net 的权重参数

    # --- D. 回合结束后的操作 ---
    
    # 衰减探索率：比如从 1.0 -> 0.995 -> 0.99... 直到不能低于 0.01
    epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
    
    # E. 更新目标网络
    # 每隔 10 局，把 policy_net 学到的新参数，同步给 target_net
    if i_episode % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())
        
    # 打印这一局的分数和当前的 epsilon
    print(f"Episode {i_episode}, Total Reward: {total_reward}, Epsilon: {epsilon:.2f}")

    # 判断是否通关：如果坚持了很久（比如得分超过195），就认为训练成功，提前退出
    if total_reward >= 195: 
        print("训练完成！环境已解决。")
        break

# 关闭环境，释放资源
env.close()

