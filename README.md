# DQN (Deep Q-Network) 学习笔记

## 📚 项目简介

这是一个使用 **DQN 算法**解决 **CartPole-v0** 环境的强化学习项目。DQN 是 DeepMind 在 2015 年提出的算法，首次将深度学习与 Q-learning 结合，实现了在复杂环境中的端到端学习。

**环境说明：CartPole-v0**
- 一个倒立摆问题：在小车上平衡一根杆子
- 目标：通过左右移动小车，让杆子尽可能长时间保持竖直
- 动作空间：2 个动作（向左推/向右推）
- 状态空间：4 维连续向量（小车位置、速度、杆子角度、角速度）
- 奖励：每个时间步杆子保持竖直 +1 分

---

## 🧠 核心概念

### 1. Q-Learning 基础

**Q 值（Q-value）**：在状态 s 下采取动作 a 能获得的期望累积奖励
```
Q(s, a) = 即时奖励 + 未来奖励的折扣值
```

**Bellman 方程**：
```
Q(s, a) = r + γ × max Q(s', a')
         └─当前奖励  └─折扣因子  └─下一状态的最大Q值
```

**例子**：
- 状态 s：杆子向右倾斜 10°
- 动作 a：向右推车
- 即时奖励 r：+1（杆子还没倒）
- γ = 0.98（折扣因子）
- 下一状态 s' 的最大 Q 值：假设为 50
- 则 Q(s, a) = 1 + 0.98 × 50 = 50

### 2. DQN 的三大创新

#### ① 经验回放（Experience Replay）
**问题**：强化学习中连续的样本高度相关，导致训练不稳定

**解决方案**：使用回放缓冲区存储过往经验，随机采样训练
- 打破样本相关性
- 提高样本利用率（一个经验可以被多次使用）

**代码实现**：`ReplayBuffer` 类

#### ② 目标网络（Target Network）
**问题**：Q 网络在更新时，目标值也在变化，导致训练不稳定

**解决方案**：使用两个网络
- **Q 网络**：频繁更新，用于选择动作
- **目标网络**：延迟更新（每 N 步同步一次），用于计算目标 Q 值

#### ③ 深度神经网络
用神经网络拟合 Q 函数，可以处理高维连续状态空间

---

## 🏗️ 代码结构详解

### 类 1：ReplayBuffer（经验回放池）

```python
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)
```

**作用**：存储智能体与环境交互的经验

**关键方法**：
- `add(state, action, reward, next_state, done)`：添加一条经验
- `sample(batch_size)`：随机采样一批经验用于训练
- `size()`：返回当前存储的经验数量

**例子**：
```python
# 经验格式：(状态, 动作, 奖励, 下一状态, 是否结束)
experience = (
    [0.02, 0.5, 0.1, -0.3],  # state: 小车位置、速度、杆子角度、角速度
    1,                        # action: 向右推
    1.0,                      # reward: +1
    [0.03, 0.6, 0.12, -0.2], # next_state
    False                     # done: 未结束
)
replay_buffer.add(*experience)
```

### 类 2：Qnet（Q 网络）

```python
class Qnet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(Qnet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)
```

**网络结构**：
```
输入层（状态维度4）→ 隐藏层（128个神经元，ReLU激活）→ 输出层（动作维度2）
```

**输入输出例子**：
```python
# 输入：状态 [0.02, 0.5, 0.1, -0.3]
# 输出：每个动作的Q值 [2.3, 3.1]
#       → 动作0（向左）的Q值为2.3
#       → 动作1（向右）的Q值为3.1
#       → 选择动作1（Q值更大）
```

### 类 3：DQN（核心算法）

#### 初始化
```python
self.q_net = Qnet(...)           # Q网络（主网络）
self.target_q_net = Qnet(...)    # 目标网络
self.optimizer = torch.optim.Adam(...)  # 优化器
```

#### 关键方法 1：take_action（动作选择）

```python
def take_action(self, state):
    if np.random.random() < self.epsilon:  # ε-贪婪策略
        action = np.random.randint(self.action_dim)  # 探索：随机动作
    else:
        state = torch.tensor([state], dtype=torch.float)
        action = self.q_net(state).argmax().item()   # 利用：选最大Q值
    return action
```

**ε-贪婪策略（Epsilon-Greedy）**：
- ε = 0.01 表示 1% 的概率随机探索，99% 的概率选择最优动作
- 平衡探索（Exploration）和利用（Exploitation）

**例子**：
```python
epsilon = 0.01
state = [0.02, 0.5, 0.1, -0.3]

# 生成随机数 0.005 < 0.01 → 探索
# 生成随机数 0.95 > 0.01 → 利用（选择Q值最大的动作）
```

#### 关键方法 2：update（网络更新）

这是 DQN 的核心！理解这个方法就理解了 DQN。

**步骤 1：计算当前 Q 值**
```python
q_values = self.q_net(states).gather(1, actions)
```
使用 Q 网络预测所有动作的 Q 值，然后提取实际采取的动作的 Q 值。

**步骤 2：计算目标 Q 值**
```python
max_next_q_values = self.target_q_net(next_states).max(1)[0]
q_targets = rewards + self.gamma * max_next_q_values * (1 - dones)
```
这就是 Bellman 方程的实现！

**详细例子**：
```
假设批次中有一个样本：
- state = [0.02, 0.5, 0.1, -0.3]
- action = 1（向右推）
- reward = 1.0
- next_state = [0.03, 0.6, 0.12, -0.2]
- done = False
- gamma = 0.98

步骤1：Q网络预测当前状态
q_net([0.02, 0.5, 0.1, -0.3]) = [2.3, 3.1]
实际动作是1，所以 q_value = 3.1

步骤2：目标网络预测下一状态
target_q_net([0.03, 0.6, 0.12, -0.2]) = [4.5, 5.2]
max_next_q_value = max(4.5, 5.2) = 5.2

步骤3：计算目标Q值
q_target = 1.0 + 0.98 × 5.2 × (1-0) = 1.0 + 5.096 = 6.096

步骤4：计算损失
loss = (q_value - q_target)² = (3.1 - 6.096)² = 8.976

步骤5：反向传播，更新Q网络参数
目标：让 q_value(3.1) 接近 q_target(6.096)
```

**步骤 3：更新目标网络**
```python
if self.count % self.target_update == 0:
    self.target_q_net.load_state_dict(self.q_net.state_dict())
```
每隔 `target_update` 次更新（代码中是 10 次），将 Q 网络的参数复制给目标网络。

---

## 🔄 完整训练流程

### 主循环结构
```
外层循环：10个迭代（Iteration）
├─ 内层循环：每个迭代50个回合（Episode）
   ├─ 环境交互：智能体与环境交互直到回合结束
   │  ├─ 选择动作（ε-贪婪）
   │  ├─ 执行动作，获得奖励和下一状态
   │  ├─ 存入经验回放池
   │  └─ 如果经验足够，采样训练
   └─ 记录回合奖励
```

### 详细步骤

**第 1 步：初始化**
```python
env = gym.make('CartPole-v0')  # 创建环境
replay_buffer = ReplayBuffer(10000)  # 容量10000的回放池
agent = DQN(...)  # 创建DQN智能体
```

**第 2 步：收集初始经验**
```python
# 前 minimal_size=500 步只收集经验，不训练
# 目的：让回放池有足够多样的经验
```

**第 3 步：训练循环**
```python
for episode in range(500):  # 500个回合
    state = env.reset()  # 重置环境
    episode_return = 0   # 本回合累计奖励
    
    while not done:  # 直到回合结束
        # 3.1 选择动作
        action = agent.take_action(state)
        
        # 3.2 执行动作
        next_state, reward, done = env.step(action)
        
        # 3.3 存储经验
        replay_buffer.add(state, action, reward, next_state, done)
        
        # 3.4 训练（如果经验足够）
        if replay_buffer.size() > 500:
            batch = replay_buffer.sample(64)  # 采样64条经验
            agent.update(batch)  # 更新网络
        
        state = next_state
        episode_return += reward
```

**第 4 步：评估**
```python
# 每10个回合打印平均奖励
if (episode + 1) % 10 == 0:
    print(f'平均奖励: {np.mean(return_list[-10:])}')
```

---

## 📊 超参数说明

| 参数 | 值 | 含义 | 调参建议 |
|------|-----|------|---------|
| `lr` | 2e-3 | 学习率 | 太大不稳定，太小收敛慢 |
| `gamma` | 0.98 | 折扣因子 | 0.95-0.99，越大越重视长期奖励 |
| `epsilon` | 0.01 | 探索率 | 训练初期可以大一些（如0.1） |
| `hidden_dim` | 128 | 隐藏层神经元数 | 根据问题复杂度调整 |
| `buffer_size` | 10000 | 回放池容量 | 越大越好，但占内存 |
| `batch_size` | 64 | 批次大小 | 32-256，权衡速度和稳定性 |
| `target_update` | 10 | 目标网络更新频率 | 10-100，越大越稳定但学习慢 |
| `minimal_size` | 500 | 开始训练的最小经验数 | 至少是batch_size的几倍 |

---

## 🎯 关键点总结

### 1. 为什么需要经验回放？
❌ **没有经验回放**：
```
时刻1: 状态A → 动作1 → 状态B
时刻2: 状态B → 动作2 → 状态C  (与时刻1高度相关)
时刻3: 状态C → 动作1 → 状态D  (与时刻2高度相关)
→ 训练数据相关性强，网络容易过拟合
```

✅ **有经验回放**：
```
随机采样: [状态M, 状态A, 状态Z, 状态K, ...]
→ 打破时间相关性，训练更稳定
```

### 2. 为什么需要目标网络？
❌ **没有目标网络**：
```
Q网络同时用于：
- 预测当前Q值（用于计算损失）
- 预测目标Q值（作为学习目标）
→ 目标一直在动，像"追逐自己的尾巴"
```

✅ **有目标网络**：
```
Q网络：频繁更新，预测当前Q值
目标网络：延迟更新，提供稳定的学习目标
→ 目标相对稳定，训练更容易收敛
```

### 3. ε-贪婪策略的作用
```
探索（Exploration）：尝试新动作，发现更好的策略
利用（Exploitation）：选择已知最好的动作，获得更高奖励

平衡点：
- 训练初期：ε 大（如0.1），多探索
- 训练后期：ε 小（如0.01），多利用
```

### 4. TD 误差（时序差分误差）
```
TD Target = r + γ × max Q(s', a')  (目标Q值)
TD Error = Q(s, a) - TD Target     (当前Q值 - 目标Q值)
Loss = TD Error²                    (均方误差)

目标：最小化损失，让 Q(s,a) 接近 TD Target
```

---

## 🚀 运行结果

**预期效果**：
- 训练初期：平均奖励 20-50（杆子很快倒下）
- 训练中期：平均奖励 100-150（可以保持一段时间）
- 训练后期：平均奖励接近 200（接近最优策略）

**收敛曲线**：
```
奖励
200 |                    ************
    |                ****
150 |            ****
    |        ****
100 |    ****
    | ***
50  |*
    |________________________回合数
    0   100   200   300   400   500
```

---

## 📝 学习检查清单

- [ ] 理解 Q-Learning 的 Bellman 方程
- [ ] 理解经验回放的作用（打破样本相关性）
- [ ] 理解目标网络的作用（稳定学习目标）
- [ ] 理解 ε-贪婪策略（探索与利用的平衡）
- [ ] 理解 TD 误差的计算过程
- [ ] 能解释 `gather()` 操作的作用
- [ ] 能解释 `(1 - dones)` 的作用（终止状态Q值为0）
- [ ] 了解超参数对训练的影响

---

## 🔍 常见问题

### Q1: 为什么 CartPole 的最大奖励是 200？
A: Gym 环境设置了最大步数限制（通常 200 步），到达后自动结束回合。

### Q2: `gather(1, actions)` 是什么意思？
A: 从 Q 网络输出的所有动作 Q 值中，提取实际采取的动作的 Q 值。
```python
# 例子
q_values = [[2.3, 3.1], [1.5, 2.8]]  # 两个样本，每个2个动作的Q值
actions = [[1], [0]]  # 实际采取的动作索引
result = q_values.gather(1, actions)  # [[3.1], [1.5]]
```

### Q3: `(1 - dones)` 的作用？
A: 当回合结束时（done=True），下一状态没有未来奖励，Q值应为0。
```python
# done=False: q_target = r + γ × max_Q  (正常计算)
# done=True:  q_target = r + γ × max_Q × 0 = r  (只有即时奖励)
```

### Q4: 为什么训练初期不稳定？
A: 
1. 经验回放池中经验不够多样
2. 网络参数随机初始化，Q 值估计不准确
3. 需要一定时间探索环境

### Q5: 如何加速训练？
1. 增大 `batch_size`（如 128）
2. 使用 GPU（代码已支持）
3. 调整学习率（如 5e-3）
4. 使用优先经验回放（PER）

---

## 📚 扩展阅读

### DQN 变体
- **Double DQN**：解决 Q 值过估计问题
- **Dueling DQN**：分离状态价值和动作优势
- **Prioritized Experience Replay**：优先采样重要经验
- **Rainbow DQN**：结合多种改进的 SOTA 算法

### 进阶环境
- **Atari 游戏**：使用 CNN 处理像素输入
- **LunarLander**：连续控制问题
- **自定义环境**：使用 Gym API 构建

---

## 💻 代码运行

```bash
# 安装依赖
pip install gym torch numpy tqdm matplotlib

# 运行训练
python dqn_cartpole.py

# 可视化训练过程（需添加）
# 在训练结束后添加：
# plt.plot(return_list)
# plt.xlabel('Episode')
# plt.ylabel('Return')
# plt.show()
```

---

## ✅ 总结

DQN 通过三个关键技术解决了深度强化学习的稳定性问题：

1. **深度神经网络**：拟合 Q 函数，处理高维状态
2. **经验回放**：打破样本相关性，提高样本效率
3. **目标网络**：稳定学习目标，避免目标值震荡

**核心公式**：
```
Q(s, a) ← Q(s, a) + α × [r + γ × max Q(s', a') - Q(s, a)]
                         └────────TD Target────────┘ └─TD Error─┘
```

**训练流程**：收集经验 → 随机采样 → 计算损失 → 更新网络 → 同步目标网络

这个代码实现了完整的 DQN 算法，适合作为强化学习入门的第一个项目！

---

**作者**: 学习笔记  
**日期**: 2026/07  
**环境**: Python 3.x + PyTorch + Gym
