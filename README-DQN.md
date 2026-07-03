1. ReplayBuffer (经验回放池)
class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = collections.deque(maxlen=capacity)
    
    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size=64):
        transitions = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*transitions)
        return np.array(state), action, reward, np.array(next_state), done
例子：
# 存入经验
buffer.add([0.1,-0.2,0.3,0.1], action=1, reward=1, [0.08,-0.15,0.32,0.12], done=False)
buffer.add([0.08,-0.15,0.32,0.12], action=0, reward=1, [0.06,-0.1,0.34,0.15], done=False)
# ... 存了500+条

# 随机采样64条
b_s, b_a, b_r, b_ns, b_d = buffer.sample(64)
# b_s: [[0.08,-0.15,0.32,0.12], [0.1,-0.2,0.3,0.1], ...] 乱序的!

2.Qnet网络
class Qnet(torch.nn.Module):
    def __init__(self, state_dim=4, hidden_dim=128, action_dim=2):
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 128)
        self.fc2 = torch.nn.Linear(128, 2)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)
q_net = Qnet()
state = torch.tensor([[0.1, -0.2, 0.3, 0.1]])  # [1, 4]
q_values = q_net(state)  # [[15.3, 22.7]]
# Q(向左)=15.3, Q(向右)=22.7 → 选向右!

核心办法：
1. update
def update(self, transition_dict):
    # ① 数据准备
    states = torch.tensor(transition_dict['states'], dtype=torch.float).to(device)     # [64,4]
    actions = torch.tensor(transition_dict['actions']).view(-1,1).to(device)           # [64,1]
    rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1,1).to(device)  # [64,1]
    next_states = torch.tensor(transition_dict['next_states'], dtype=torch.float).to(device)  # [64,4]
    dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1,1).to(device)  # [64,1]
    
    # ② 计算当前Q值
    q_values = self.q_net(states).gather(1, actions)  # [64,1]
    
    # ③ 计算TD目标
    max_next_q_values = self.target_q_net(next_states).max(1)[0].view(-1,1)
    q_targets = rewards + self.gamma * max_next_q_values * (1 - dones)
    
    # ④ 计算损失
    dqn_loss = torch.mean(F.mse_loss(q_values, q_targets))
    
    # ⑤ 反向传播
    self.optimizer.zero_grad()
    dqn_loss.backward()
    self.optimizer.step()
    
    # ⑥ 定期同步目标网络
    if self.count % self.target_update == 0:
        self.target_q_net.load_state_dict(self.q_net.state_dict())
    self.count += 1
