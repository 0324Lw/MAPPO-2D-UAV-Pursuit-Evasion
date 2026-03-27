import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
import math


class Config:
    """集中保存环境中所有可调参数 - 融入人工势场与防自杀机制"""
    # 空间参数
    W, H = 100.0, 100.0  # 环境宽和高

    # 智能体运动学参数
    DT = 0.1  # 仿真步长 (秒)
    V_P_MAX = 5.0  # 追逐机最大线速度 (原10.0)
    V_E_MAX = 4.0  # 逃跑机最大线速度 (原8.0)
    OMEGA_MAX = np.pi * 0.75  # 最大转向角速度 (约135度/s)
    ACC_MAX = 3.0  # 最大加速度 (m/s^2)

    # 交互与终局参数
    MAX_STEPS = 800  # 最大回合步数
    D_TRACK = 12.0  # 有效追踪距离
    T_LIMIT = 25  # 追踪达到此时限(步数)视为追逐成功 (课程学习初期降低难度)

    # 传感器参数
    NUM_RAYS = 24  # LiDAR 射线数量
    LIDAR_RANGE = 50.0  # LiDAR 最大探测距离

    # 障碍物与初始化约束
    NUM_OBSTACLES = 12  # 随机障碍物数量
    MIN_OBS_RADIUS = 3.0
    MAX_OBS_RADIUS = 5.0
    OBS_MIN_SPACING = 7.0  # 障碍物边缘最小间距
    AGENT_SAFE_DIST = 8.0  # 无人机出生点安全半径
    MIN_CHASE_DIST = 20.0  # 初始最小追逃间距

    # --- 新增：人工势场 (排斥区) 参数 ---
    WARN_DIST = 2.0  # 距离障碍物/边界多少米开始触发排斥惩罚
    REP_PENALTY_MAX = -0.5  # 贴着障碍物时的最大单步排斥惩罚

    # --- 重构：追逐机 (P) 奖励系数 ---
    P_STEP_PENALTY = -0.005  # 时间步惩罚
    P_PROX_WEIGHT = 0.8  # 靠近奖励
    P_DIR_WEIGHT = 0.3  # 方向引导奖励
    P_HOLD_REWARD = 0.15  # 追踪保持奖励
    P_SMOOTH_PENALTY = 0.01  # 动作平滑惩罚
    P_CRASH_PENALTY = -10.0  # 碰撞惩罚
    P_WIN_REWARD = 10.0  # 任务完成大奖

    # --- 重构：逃跑机 (E) 奖励层级 (防自杀设计) ---
    E_SURVIVE_REWARD = 0.08  # 只要活着，每步给高额生存奖励 (鼓励不撞墙)
    E_ESC_WEIGHT = 0.6  # 逃跑拉开距离奖励
    E_CHASED_PENALTY = -0.05  # 如果处于被追踪状态(距离内且有视线)，每步扣分
    E_LOS_BREAK = 1.0  # [极高] 成功卡掉追逐机视野的一次性红利
    E_SMOOTH_PENALTY = 0.01  # 动作平滑惩罚
    E_CAUGHT_PENALTY = -5.0  # 被追逐机达成 T_LIMIT 抓捕成功 (比撞墙惩罚轻)
    E_CRASH_PENALTY = -20.0  # 撞墙惩罚 (远大于被抓)
    E_WIN_REWARD = 10.0  # 存活到最大步数大奖


class Plot:
    """训练数据绘制通用接口"""

    @staticmethod
    def plot_learning_curve(rewards_dict, window=10, filename="learning_curve.png"):
        plt.figure(figsize=(10, 6))
        for agent_name, rewards in rewards_dict.items():
            if len(rewards) < window: continue
            smoothed = np.convolve(rewards, np.ones(window) / window, mode='valid')
            plt.plot(smoothed, label=f'{agent_name} (MA-{window})')
            plt.plot(rewards, alpha=0.2)
        plt.title('Multi-Agent Pursuit-Evasion Learning Curve')
        plt.xlabel('Episodes / Updates')
        plt.ylabel('Total Reward / Metric')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(filename)
        plt.close()


class PursuitEvasionEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(self, config=Config()):
        super().__init__()
        self.cfg = config

        self.action_space = spaces.Dict({
            'p1': spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
            'p2': spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
            'e': spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        })

        # P: 38 dims, E: 37 dims
        self.observation_space = spaces.Dict({
            'p1': spaces.Box(low=-1.0, high=1.0, shape=(38,), dtype=np.float32),
            'p2': spaces.Box(low=-1.0, high=1.0, shape=(38,), dtype=np.float32),
            'e': spaces.Box(low=-1.0, high=1.0, shape=(37,), dtype=np.float32)
        })

        self.agents = ['p1', 'p2', 'e']
        self.state = {}
        self.prev_actions = {}
        self.obstacles = []

        self.current_step = 0
        self.track_timer = 0
        self.prev_distances = {}
        self.prev_los = {'p1': False, 'p2': False}
        self.crashed = {'p1': False, 'p2': False, 'e': False}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        self.current_step = 0
        self.track_timer = 0
        self.crashed = {a: False for a in self.agents}
        self.prev_actions = {a: np.zeros(2) for a in self.agents}
        self.state = {a: {'x': 0, 'y': 0, 'v': 0, 'theta': 0} for a in self.agents}

        # 1. 优先生成无人机坐标
        for p in ['p1', 'p2']:
            while True:
                x, y = np.random.uniform(10, self.cfg.W - 10), np.random.uniform(10, self.cfg.H - 10)
                if p == 'p2' and np.hypot(x - self.state['p1']['x'], y - self.state['p1']['y']) < 5.0:
                    continue
                self.state[p].update({'x': x, 'y': y, 'v': np.random.uniform(0, self.cfg.V_P_MAX * 0.5),
                                      'theta': np.random.uniform(-np.pi, np.pi)})
                break

        while True:
            x, y = np.random.uniform(10, self.cfg.W - 10), np.random.uniform(10, self.cfg.H - 10)
            d_p1 = np.hypot(x - self.state['p1']['x'], y - self.state['p1']['y'])
            d_p2 = np.hypot(x - self.state['p2']['x'], y - self.state['p2']['y'])
            if d_p1 >= self.cfg.MIN_CHASE_DIST and d_p2 >= self.cfg.MIN_CHASE_DIST:
                self.state['e'].update({'x': x, 'y': y, 'v': np.random.uniform(0, self.cfg.V_E_MAX * 0.5),
                                        'theta': np.random.uniform(-np.pi, np.pi)})
                break

        # 2. 障碍物生成 (避开无人机且保持间距)
        self.obstacles = []
        max_attempts = 150
        while len(self.obstacles) < self.cfg.NUM_OBSTACLES and max_attempts > 0:
            max_attempts -= 1
            r = np.random.uniform(self.cfg.MIN_OBS_RADIUS, self.cfg.MAX_OBS_RADIUS)
            ox, oy = np.random.uniform(r, self.cfg.W - r), np.random.uniform(r, self.cfg.H - r)

            if any(np.hypot(ox - self.state[a]['x'], oy - self.state[a]['y']) < (r + self.cfg.AGENT_SAFE_DIST) for a in
                   self.agents):
                continue
            if any(np.hypot(ox - ex, oy - ey) - r - er < self.cfg.OBS_MIN_SPACING for (ex, ey, er) in self.obstacles):
                continue
            self.obstacles.append((ox, oy, r))

        self.prev_distances = {'p1': self._dist('p1', 'e'), 'p2': self._dist('p2', 'e')}
        self.prev_los = {'p1': self._check_los('p1', 'e'), 'p2': self._check_los('p2', 'e')}

        return self._get_obs(), {}

    def _get_repulsion_penalty(self, agent):
        """计算人工势场排斥惩罚 (距离墙壁或障碍物太近)"""
        x, y = self.state[agent]['x'], self.state[agent]['y']
        min_dist_to_hazard = min(x, self.cfg.W - x, y, self.cfg.H - y)  # 边界距离

        for ox, oy, orad in self.obstacles:
            dist = np.hypot(x - ox, y - oy) - orad
            if dist < min_dist_to_hazard:
                min_dist_to_hazard = dist

        if min_dist_to_hazard < self.cfg.WARN_DIST:
            # 线性插值：越近惩罚越大，贴紧时等于 REP_PENALTY_MAX
            penalty_ratio = 1.0 - (min_dist_to_hazard / self.cfg.WARN_DIST)
            return self.cfg.REP_PENALTY_MAX * max(0.0, penalty_ratio)
        return 0.0

    def step(self, action_dict):
        self.current_step += 1
        info = {a: {} for a in self.agents}
        rewards = {a: 0.0 for a in self.agents}

        # 1. 运动学更新与碰撞检测
        for agent in self.agents:
            if self.crashed[agent]: continue
            act = np.clip(action_dict[agent], -1.0, 1.0)
            a_t, omega_t = act[0] * self.cfg.ACC_MAX, act[1] * self.cfg.OMEGA_MAX
            v_max = self.cfg.V_E_MAX if agent == 'e' else self.cfg.V_P_MAX

            self.state[agent]['v'] = np.clip(self.state[agent]['v'] + a_t * self.cfg.DT, 0, v_max)
            self.state[agent]['theta'] = (self.state[agent]['theta'] + omega_t * self.cfg.DT + np.pi) % (
                        2 * np.pi) - np.pi
            self.state[agent]['x'] += self.state[agent]['v'] * np.cos(self.state[agent]['theta']) * self.cfg.DT
            self.state[agent]['y'] += self.state[agent]['v'] * np.sin(self.state[agent]['theta']) * self.cfg.DT

            info[agent]['r_smooth'] = -self.cfg.P_SMOOTH_PENALTY * (act[1] - self.prev_actions[agent][1]) ** 2
            self.prev_actions[agent] = act

            # 计算排斥场惩罚
            info[agent]['r_rep'] = self._get_repulsion_penalty(agent)

            # 碰撞检测
            x, y = self.state[agent]['x'], self.state[agent]['y']
            if x <= 0 or x >= self.cfg.W or y <= 0 or y >= self.cfg.H:
                self.crashed[agent] = True
            for ox, oy, orad in self.obstacles:
                if np.hypot(x - ox, y - oy) <= orad:
                    self.crashed[agent] = True
                    break

        # 2. LOS 与追踪判定
        curr_dist = {'p1': self._dist('p1', 'e'), 'p2': self._dist('p2', 'e')}
        curr_los = {'p1': self._check_los('p1', 'e') if not self.crashed['p1'] else False,
                    'p2': self._check_los('p2', 'e') if not self.crashed['p2'] else False}

        is_tracking_p1 = curr_dist['p1'] < self.cfg.D_TRACK and curr_los['p1']
        is_tracking_p2 = curr_dist['p2'] < self.cfg.D_TRACK and curr_los['p2']
        e_is_chased = is_tracking_p1 or is_tracking_p2

        if e_is_chased and not self.crashed['e']:
            self.track_timer += 1
        else:
            self.track_timer = 0

        # 3. 奖励重构计算
        # --- 追逐机 (P) ---
        for p in ['p1', 'p2']:
            if self.crashed[p]: continue
            info[p]['r_step'] = self.cfg.P_STEP_PENALTY
            info[p]['r_prox'] = self.cfg.P_PROX_WEIGHT * (self.prev_distances[p] - curr_dist[p])

            dx, dy = self.state['e']['x'] - self.state[p]['x'], self.state['e']['y'] - self.state[p]['y']
            target_angle = np.arctan2(dy, dx)
            angle_diff = abs((target_angle - self.state[p]['theta'] + np.pi) % (2 * np.pi) - np.pi)
            info[p]['r_dir'] = self.cfg.P_DIR_WEIGHT * (1.0 - angle_diff / np.pi)

            # 基础感知奖励 + 深度追踪重赏
            info[p]['r_hold'] = 0.01 if curr_los[p] else 0.0
            if (curr_dist[p] < self.cfg.D_TRACK and curr_los[p]):
                info[p]['r_hold'] += self.cfg.P_HOLD_REWARD

            rewards[p] = sum([info[p][k] for k in ['r_step', 'r_prox', 'r_dir', 'r_hold', 'r_smooth', 'r_rep']])

        # --- 逃跑机 (E) 防自杀层级 ---
        if not self.crashed['e']:
            info['e']['r_survive'] = self.cfg.E_SURVIVE_REWARD
            info['e']['r_rep'] = info['e'].get('r_rep', 0.0)
            info['e']['r_esc'] = self.cfg.E_ESC_WEIGHT * (
                        min(curr_dist['p1'], curr_dist['p2']) - min(self.prev_distances['p1'],
                                                                    self.prev_distances['p2']))

            # 状态惩罚：被盯着就持续扣分，逼迫其寻找掩体
            info['e']['r_chased'] = self.cfg.E_CHASED_PENALTY if e_is_chased else 0.0

            # 视野消失红利：前一秒被盯着，这一秒成功卡掉所有追逐机视野
            prev_chased = (self.prev_distances['p1'] < self.cfg.D_TRACK and self.prev_los['p1']) or \
                          (self.prev_distances['p2'] < self.cfg.D_TRACK and self.prev_los['p2'])
            info['e']['r_los'] = self.cfg.E_LOS_BREAK if (prev_chased and not e_is_chased) else 0.0

            rewards['e'] = sum([info['e'][k] for k in ['r_survive', 'r_esc', 'r_chased', 'r_los', 'r_smooth', 'r_rep']])

        # 4. 终局条件 (Terminal)
        terminated = {a: False for a in self.agents}
        truncated = {a: False for a in self.agents}

        pursuers_win = self.track_timer >= self.cfg.T_LIMIT
        evader_win = self.current_step >= self.cfg.MAX_STEPS or (self.crashed['p1'] and self.crashed['p2'])

        if pursuers_win or evader_win or self.crashed['e']:
            for a in self.agents: terminated[a] = True

            # 结算大额稀疏奖励
            if pursuers_win:
                info['p1']['r_term'] = self.cfg.P_WIN_REWARD if not self.crashed['p1'] else 0.0
                info['p2']['r_term'] = self.cfg.P_WIN_REWARD if not self.crashed['p2'] else 0.0
                info['e']['r_term'] = self.cfg.E_CAUGHT_PENALTY  # 被抓，中等惩罚 (-5.0)
            elif evader_win:
                info['e']['r_term'] = self.cfg.E_WIN_REWARD
                info['p1']['r_term'] = -self.cfg.P_WIN_REWARD if not self.crashed['p1'] else 0.0
                info['p2']['r_term'] = -self.cfg.P_WIN_REWARD if not self.crashed['p2'] else 0.0

            # 独立结算坠毁 (如果逃跑机是因为坠毁结束游戏)
            if self.crashed['e'] and not pursuers_win:
                info['e']['r_term'] = self.cfg.E_CRASH_PENALTY  # 绝对禁忌惩罚 (-20.0)

        # 追逐机单方面坠毁的额外处理
        for p in ['p1', 'p2']:
            if self.crashed[p] and not terminated[p]:
                info[p]['r_term'] = self.cfg.P_CRASH_PENALTY

        # 5. 安全截断 (防止单步奖励梯度爆炸)
        for a in self.agents:
            raw_total = rewards[a] + info[a].get('r_term', 0.0)
            rewards[a] = float(np.clip(raw_total, -25.0, 25.0))

        self.prev_distances, self.prev_los = curr_dist, curr_los
        return self._get_obs(), rewards, terminated, truncated, info

    def _dist(self, a1, a2):
        return np.hypot(self.state[a1]['x'] - self.state[a2]['x'], self.state[a1]['y'] - self.state[a2]['y'])

    def _check_los(self, p, e):
        x1, y1, x2, y2 = self.state[p]['x'], self.state[p]['y'], self.state[e]['x'], self.state[e]['y']
        dx, dy = x2 - x1, y2 - y1
        length_sq = dx ** 2 + dy ** 2
        if length_sq < 1e-6: return True
        for ox, oy, orad in self.obstacles:
            t = max(0.0, min(1.0, ((ox - x1) * dx + (oy - y1) * dy) / length_sq))
            if (x1 + t * dx - ox) ** 2 + (y1 + t * dy - oy) ** 2 <= orad ** 2: return False
        return True

    def _get_lidar(self, agent):
        x, y, theta = self.state[agent]['x'], self.state[agent]['y'], self.state[agent]['theta']
        angles = np.linspace(theta, theta + 2 * np.pi, self.cfg.NUM_RAYS, endpoint=False)
        distances = np.full(self.cfg.NUM_RAYS, self.cfg.LIDAR_RANGE)

        for i, angle in enumerate(angles):
            dx, dy = np.cos(angle), np.sin(angle)
            t_bounds = []
            if dx > 1e-6:
                t_bounds.append((self.cfg.W - x) / dx)
            elif dx < -1e-6:
                t_bounds.append((0 - x) / dx)
            if dy > 1e-6:
                t_bounds.append((self.cfg.H - y) / dy)
            elif dy < -1e-6:
                t_bounds.append((0 - y) / dy)

            min_t = min([t for t in t_bounds if t > 0] + [self.cfg.LIDAR_RANGE])
            for ox, oy, orad in self.obstacles:
                fx, fy = x - ox, y - oy
                a, b, c = dx ** 2 + dy ** 2, 2 * (fx * dx + fy * dy), (fx ** 2 + fy ** 2) - orad ** 2
                discriminant = b ** 2 - 4 * a * c
                if discriminant >= 0:
                    t = (-b - np.sqrt(discriminant)) / (2 * a)
                    if 0 < t < min_t: min_t = t
            distances[i] = min_t
        return distances / self.cfg.LIDAR_RANGE * 2.0 - 1.0

    def _get_obs(self):
        obs = {}
        MAX_D = np.hypot(self.cfg.W, self.cfg.H)
        MAX_RELATIVE_V = self.cfg.V_P_MAX + self.cfg.V_E_MAX

        def norm_pos(val, max_val):
            return np.clip(val / max_val * 2.0 - 1.0, -1.0, 1.0)

        def norm_v(val, max_limit):
            return np.clip(val / max_limit, -1.0, 1.0)

        def norm_dist(d):
            return np.clip(d / MAX_D * 2.0 - 1.0, -1.0, 1.0)

        for agent in self.agents:
            s = self.state[agent]
            v_max = self.cfg.V_E_MAX if agent == 'e' else self.cfg.V_P_MAX
            self_obs = [norm_v(s['v'], v_max), float(np.cos(s['theta'])), float(np.sin(s['theta']))]
            lidar_obs = self._get_lidar(agent).tolist()

            if agent in ['p1', 'p2']:
                friend = 'p2' if agent == 'p1' else 'p1'
                fs, es = self.state[friend], self.state['e']

                dx_e, dy_e = es['x'] - s['x'], es['y'] - s['y']
                alpha_e = np.arctan2(dy_e, dx_e) - s['theta']
                target_obs = [norm_dist(np.hypot(dx_e, dy_e)), float(np.cos(alpha_e)), float(np.sin(alpha_e)),
                              norm_v(es['v'] - s['v'], MAX_RELATIVE_V), 1.0 if self._check_los(agent, 'e') else -1.0]

                dx_f, dy_f = fs['x'] - s['x'], fs['y'] - s['y']
                alpha_f = np.arctan2(dy_f, dx_f) - s['theta']
                friend_obs = [norm_dist(np.hypot(dx_f, dy_f)), float(np.cos(alpha_f)), float(np.sin(alpha_f)),
                              norm_v(fs['v'], self.cfg.V_P_MAX), float(np.cos(fs['theta'])), float(np.sin(fs['theta']))]

                obs[agent] = np.array(self_obs + friend_obs + target_obs + lidar_obs, dtype=np.float32)

            else:
                p1_s, p2_s = self.state['p1'], self.state['p2']
                dx1, dy1 = p1_s['x'] - s['x'], p1_s['y'] - s['y']
                alpha1 = np.arctan2(dy1, dx1) - s['theta']
                p1_obs = [norm_dist(np.hypot(dx1, dy1)), float(np.cos(alpha1)), float(np.sin(alpha1)),
                          norm_v(p1_s['v'] - s['v'], MAX_RELATIVE_V), 1.0 if self._check_los('p1', 'e') else -1.0]

                dx2, dy2 = p2_s['x'] - s['x'], p2_s['y'] - s['y']
                alpha2 = np.arctan2(dy2, dx2) - s['theta']
                p2_obs = [norm_dist(np.hypot(dx2, dy2)), float(np.cos(alpha2)), float(np.sin(alpha2)),
                          norm_v(p2_s['v'] - s['v'], MAX_RELATIVE_V), 1.0 if self._check_los('p2', 'e') else -1.0]

                obs[agent] = np.array(self_obs + p1_obs + p2_obs + lidar_obs, dtype=np.float32)

        for a in obs: obs[a] = np.clip(obs[a], -1.0, 1.0)
        return obs