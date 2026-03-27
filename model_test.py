import os
import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
from env import PursuitEvasionEnv, Config


# ==========================================
# 1. 提取网络结构 (与训练时保持绝对一致)
# ==========================================
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class Actor(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)), nn.Tanh(),
            layer_init(nn.Linear(256, 128)), nn.Tanh(),
            layer_init(nn.Linear(128, 64)), nn.Tanh(),
        )
        self.mu = layer_init(nn.Linear(64, action_dim), std=0.01)
        self.log_std = nn.Parameter(torch.zeros(1, action_dim))

    def get_action(self, x):
        # 测试时采用确定性策略 (Deterministic Policy)，取均值 mu
        probs = self.network(x)
        mu = self.mu(probs)
        return torch.clamp(mu, -1.0, 1.0)  # 直接输出网络认为的最优动作


# ==========================================
# 2. 测试与渲染主类
# ==========================================
class ModelTester:
    def __init__(self, p_model_path, e_model_path):
        self.cfg = Config()
        self.env = PursuitEvasionEnv(self.cfg)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 初始化网络
        self.p_actor = Actor(self.env.observation_space['p1'].shape[0], self.env.action_space['p1'].shape[0]).to(
            self.device)
        self.e_actor = Actor(self.env.observation_space['e'].shape[0], self.env.action_space['e'].shape[0]).to(
            self.device)

        # 加载权重
        print(f"正在加载模型...\n 追逐机: {p_model_path}\n 逃跑机: {e_model_path}")
        self.p_actor.load_state_dict(torch.load(p_model_path, map_location=self.device))
        self.e_actor.load_state_dict(torch.load(e_model_path, map_location=self.device))

        self.p_actor.eval()
        self.e_actor.eval()

        os.makedirs('test_gifs', exist_ok=True)

    def run_and_render(self, num_episodes=10):
        print(f"开始执行 {num_episodes} 场随机环境测试...")

        for ep in range(1, num_episodes + 1):
            obs, _ = self.env.reset()
            frames_data = []

            # 记录环境初始障碍物
            obstacles = self.env.obstacles.copy()

            done = False
            step = 0

            # 运行单个 Episode
            while not done:
                actions = {}
                with torch.no_grad():
                    # 追逐机动作
                    for p in ['p1', 'p2']:
                        o_tensor = torch.FloatTensor(obs[p]).unsqueeze(0).to(self.device)
                        a = self.p_actor.get_action(o_tensor)
                        actions[p] = a.cpu().numpy()[0]
                    # 逃跑机动作
                    o_e_tensor = torch.FloatTensor(obs['e']).unsqueeze(0).to(self.device)
                    a_e = self.e_actor.get_action(o_e_tensor)
                    actions['e'] = a_e.cpu().numpy()[0]

                next_obs, rewards, terminated, truncated, info = self.env.step(actions)

                # 收集用于绘图的帧数据
                frame = {'step': step}
                for a in self.env.agents:
                    frame[a] = {
                        'x': self.env.state[a]['x'],
                        'y': self.env.state[a]['y'],
                        'theta': self.env.state[a]['theta'],
                        'crashed': self.env.crashed[a]
                    }
                # 记录追踪锁定状态，用于绘制视线
                frame['p1_tracking'] = (self.env._dist('p1', 'e') < self.cfg.D_TRACK) and self.env._check_los('p1', 'e')
                frame['p2_tracking'] = (self.env._dist('p2', 'e') < self.cfg.D_TRACK) and self.env._check_los('p2', 'e')

                frames_data.append(frame)
                obs = next_obs
                step += 1

                if all(terminated.values()) or all(truncated.values()):
                    done = True

            # 判定胜负
            if self.env.track_timer >= self.cfg.T_LIMIT or self.env.crashed['e']:
                result = "Pursuers Win (Caught or E-Crash)"
            else:
                result = "Evader Wins (Survived)"

            print(f"Episode {ep} 结束 | 总步数: {step} | 结果: {result}")
            self._render_gif(frames_data, obstacles, ep, result)

    def _render_gif(self, frames_data, obstacles, ep_num, result):
        filename = f"test_gifs/episode_{ep_num:02d}.gif"
        print(f"正在渲染动画: {filename} ...")

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xlim(0, self.cfg.W)
        ax.set_ylim(0, self.cfg.H)
        ax.set_aspect('equal')
        ax.set_title(f"Episode {ep_num} | {result}\nSteps: {len(frames_data)}", fontsize=12)
        ax.grid(True, linestyle=':', alpha=0.5)

        # 1. 绘制静态障碍物
        for ox, oy, orad in obstacles:
            ax.add_patch(Circle((ox, oy), orad, color='#555555', alpha=0.7))
            # 绘制排斥警告区 (淡红色)
            ax.add_patch(
                Circle((ox, oy), orad + self.cfg.WARN_DIST, color='red', fill=False, linestyle='--', alpha=0.2))

        # 2. 初始化动态图元
        colors = {'p1': '#E63946', 'p2': '#F4A261', 'e': '#457B9D'}
        labels = {'p1': 'Pursuer 1', 'p2': 'Pursuer 2', 'e': 'Evader'}

        # 轨迹线 (Trail)
        trail_plots = {a: ax.plot([], [], color=colors[a], alpha=0.4, linewidth=2)[0] for a in self.env.agents}
        # 无人机本体 (Body)
        body_plots = {a: ax.plot([], [], marker='o', color=colors[a], markersize=8, label=labels[a], zorder=5)[0] for a
                      in self.env.agents}
        # 航向箭头 (Heading)
        arrow_plots = {
            a: ax.annotate('', xy=(0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=colors[a], lw=2),
                           zorder=6) for a in self.env.agents}
        # 视线锁定射线 (LOS)
        los_p1, = ax.plot([], [], color='#E63946', linestyle='--', linewidth=1.5, alpha=0.8, zorder=4)
        los_p2, = ax.plot([], [], color='#F4A261', linestyle='--', linewidth=1.5, alpha=0.8, zorder=4)

        ax.legend(loc='upper right')

        # 轨迹历史记录器
        history = {a: {'x': [], 'y': []} for a in self.env.agents}

        def update(frame_idx):
            state = frames_data[frame_idx]

            for a in self.env.agents:
                x, y, theta = state[a]['x'], state[a]['y'], state[a]['theta']

                # 如果坠毁，变成灰色叉叉
                if state[a]['crashed']:
                    body_plots[a].set_marker('X')
                    body_plots[a].set_color('gray')
                    arrow_plots[a].set_visible(False)
                else:
                    # 更新轨迹 (仅保留最近 30 步的拖尾)
                    history[a]['x'].append(x)
                    history[a]['y'].append(y)
                    trail_length = 30
                    trail_plots[a].set_data(history[a]['x'][-trail_length:], history[a]['y'][-trail_length:])

                    # 更新本体和箭头
                    body_plots[a].set_data([x], [y])
                    dx, dy = np.cos(theta) * 3, np.sin(theta) * 3
                    arrow_plots[a].xy = (x + dx, y + dy)
                    arrow_plots[a].set_position((x, y))

            # 更新视线锁定射线
            ex, ey = state['e']['x'], state['e']['y']
            if state['p1_tracking'] and not state['e']['crashed'] and not state['p1']['crashed']:
                los_p1.set_data([state['p1']['x'], ex], [state['p1']['y'], ey])
            else:
                los_p1.set_data([], [])

            if state['p2_tracking'] and not state['e']['crashed'] and not state['p2']['crashed']:
                los_p2.set_data([state['p2']['x'], ex], [state['p2']['y'], ey])
            else:
                los_p2.set_data([], [])

            return list(trail_plots.values()) + list(body_plots.values()) + list(arrow_plots.values()) + [los_p1,
                                                                                                          los_p2]

        # interval=80 保证了视觉上的丝滑慢放，兼顾流畅与观感
        ani = animation.FuncAnimation(fig, update, frames=len(frames_data), interval=80, blit=False)
        ani.save(filename, writer='pillow', fps=15)
        plt.close(fig)


if __name__ == "__main__":
    # 注意：请确保你的模型文件名与这里严格一致
    p_model = "models/p_actor_final.pth"
    e_model = "models/e_actor_final.pth"

    if os.path.exists(p_model) and os.path.exists(e_model):
        tester = ModelTester(p_model, e_model)
        tester.run_and_render(num_episodes=10)
    else:
        print(f"找不到模型文件！请检查路径：\n {p_model}\n {e_model}")