import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
import pandas as pd
from collections import deque
from env import PursuitEvasionEnv, Config, Plot


# ==========================================
# 1. 神经网络与初始化 (正交初始化增强稳定性)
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

    def get_action(self, x, action=None):
        probs = self.network(x)
        mu = self.mu(probs)
        std = torch.exp(self.log_std)
        probs = Normal(mu, std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1)


class Critic(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)), nn.Tanh(),
            layer_init(nn.Linear(256, 128)), nn.Tanh(),
            layer_init(nn.Linear(128, 1)),
        )

    def forward(self, x):
        return self.network(x)


# ==========================================
# 2. MAPPO 核心训练类 (含课程学习与交替博弈)
# ==========================================
class MAPPOTrainer:
    def __init__(self, env, cfg):
        self.env = env
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.p_obs_dim = env.observation_space['p1'].shape[0]  # 38
        self.p_act_dim = env.action_space['p1'].shape[0]
        self.e_obs_dim = env.observation_space['e'].shape[0]  # 37
        self.e_act_dim = env.action_space['e'].shape[0]

        self.p_actor = Actor(self.p_obs_dim, self.p_act_dim).to(self.device)
        self.p_critic = Critic(self.p_obs_dim).to(self.device)
        self.e_actor = Actor(self.e_obs_dim, self.e_act_dim).to(self.device)
        self.e_critic = Critic(self.e_obs_dim).to(self.device)

        # 初始学习率 (阶段三会动态降低)
        self.base_lr = 3e-4
        self.p_optimizer = optim.Adam(list(self.p_actor.parameters()) + list(self.p_critic.parameters()),
                                      lr=self.base_lr, eps=1e-5)
        self.e_optimizer = optim.Adam(list(self.e_actor.parameters()) + list(self.e_critic.parameters()),
                                      lr=self.base_lr, eps=1e-5)

        # PPO 超参数
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.clip_coef = 0.2
        self.ent_coef = 0.01
        self.vf_coef = 0.5
        self.max_grad_norm = 0.5

        self.stats = {"p_rewards": [], "e_rewards": [], "p_win_rate": [], "e_win_rate": []}

    def _mask_opponent_obs(self, obs):
        """阶段一专用：遮蔽对手观测，强迫智能体只关注自身和 LiDAR，学习飞行与避障"""
        masked_obs = {}
        # 目标遮蔽向量: [距离=1.0最远, cos=1, sin=0, 相对速度=0, LOS=-1(不可见)]
        dummy_target = np.array([1.0, 1.0, 0.0, 0.0, -1.0], dtype=np.float32)

        for agent, o in obs.items():
            mo = o.copy()
            if agent in ['p1', 'p2']:
                # P 的 target 在索引 9 到 13 (前3是自身，4-9是友机)
                mo[9:14] = dummy_target
            else:
                # E 的 target1 在 3-7, target2 在 8-12
                mo[3:8] = dummy_target
                mo[8:13] = dummy_target
            masked_obs[agent] = mo
        return masked_obs

    def train(self, total_timesteps=3000000, batch_size=2048):
        obs, _ = self.env.reset()
        num_updates = total_timesteps // batch_size

        # 阶段阈值划分
        stage1_end = int(num_updates * 0.20)  # 0-20%: 独立生存 (隐身)
        stage2_end = int(num_updates * 0.80)  # 20-80%: 交替博弈
        stage3_end = num_updates  # 80-100%: 联合微调

        switch_freq = 20  # 在阶段二中，每 20 个 update (约 4万步) 切换一次攻防训练权

        # 滑动窗口统计
        p_win_buf, p_crash_buf = deque(maxlen=50), deque(maxlen=50)
        e_win_buf, e_crash_buf = deque(maxlen=50), deque(maxlen=50)
        ep_len_buf = deque(maxlen=50)

        print(f"🚀 MAPPO 课程学习启动 | 设备: {self.device}")
        print(f"📊 总步数: {total_timesteps} | 更新周期: {num_updates} | Batch: {batch_size}")
        print(f"   [阶段 1] 独立生存期: Update 1 -> {stage1_end}")
        print(f"   [阶段 2] 交替博弈期: Update {stage1_end + 1} -> {stage2_end} (切换频率: {switch_freq})")
        print(f"   [阶段 3] 联合微调期: Update {stage2_end + 1} -> {stage3_end}\n")

        for update in range(1, num_updates + 1):
            # --- 核心：课程学习状态机 ---
            if update <= stage1_end:
                stage_name = "Stage 1: 独立生存 (隐身)"
                train_p, train_e = True, True
                use_mask = True
                curr_lr = self.base_lr
            elif update <= stage2_end:
                stage_name = "Stage 2: 交替博弈"
                use_mask = False
                curr_lr = self.base_lr
                # 每 switch_freq 次更新轮换一次主场
                cycle = (update - stage1_end - 1) // switch_freq
                if cycle % 2 == 0:
                    train_e, train_p = True, False
                    stage_name += " [逃跑机进化中 (P冻结)]"
                else:
                    train_p, train_e = True, False
                    stage_name += " [追逐机狩猎中 (E冻结)]"
            else:
                stage_name = "Stage 3: 联合微调 (低学习率)"
                train_p, train_e = True, True
                use_mask = False
                curr_lr = self.base_lr * 0.1  # 学习率降为 1/10

            # 更新优化器学习率
            for opt in [self.p_optimizer, self.e_optimizer]:
                for param_group in opt.param_groups:
                    param_group['lr'] = curr_lr

            storage = {a: [] for a in self.env.agents}
            curr_obs = obs

            # --- 1. 采集数据 (Rollout) ---
            for _ in range(batch_size):
                # 阶段一应用遮蔽，强迫智能体只看 LiDAR
                net_obs = self._mask_opponent_obs(curr_obs) if use_mask else curr_obs

                actions = {}
                log_probs = {}
                values = {}

                with torch.no_grad():
                    # 追逐机决策
                    for p in ['p1', 'p2']:
                        o = torch.FloatTensor(net_obs[p]).to(self.device).unsqueeze(0)
                        a, lp, _ = self.p_actor.get_action(o)
                        v = self.p_critic(o)
                        actions[p], log_probs[p], values[p] = a.cpu().numpy()[0], lp.cpu().item(), v.cpu().item()

                    # 逃跑机决策
                    o_e = torch.FloatTensor(net_obs['e']).to(self.device).unsqueeze(0)
                    a_e, lp_e, _ = self.e_actor.get_action(o_e)
                    v_e = self.e_critic(o_e)
                    actions['e'], log_probs['e'], values['e'] = a_e.cpu().numpy()[
                        0], lp_e.cpu().item(), v_e.cpu().item()

                next_obs, rewards, terminated, truncated, info = self.env.step(actions)

                # 存储原始观测用于价值估计
                for a in self.env.agents:
                    storage[a].append({
                        'obs': net_obs[a], 'act': actions[a], 'rew': rewards[a],
                        'done': terminated[a], 'lp': log_probs[a], 'val': values[a]
                    })

                curr_obs = next_obs

                if any(terminated.values()) or any(truncated.values()):
                    p_win = 1.0 if self.env.track_timer >= self.cfg.T_LIMIT else 0.0
                    e_crash = 1.0 if self.env.crashed['e'] else 0.0
                    p_crash = 1.0 if (self.env.crashed['p1'] or self.env.crashed['p2']) else 0.0
                    e_win = 1.0 if (not self.env.crashed['e'] and p_win < 1.0) else 0.0

                    p_win_buf.append(p_win);
                    e_win_buf.append(e_win)
                    p_crash_buf.append(p_crash);
                    e_crash_buf.append(e_crash)
                    ep_len_buf.append(self.env.current_step)
                    curr_obs, _ = self.env.reset()

            # --- 2. 策略更新 (按照阶段逻辑冻结) ---
            # 熵系数随时间衰减，鼓励中后期收敛
            self.ent_coef = max(0.001, 0.01 * (1 - update / num_updates))

            if train_p: self._update_policy(storage, 'p')
            if train_e: self._update_policy(storage, 'e')

            # --- 3. 美观的日志输出 ---
            if update % 10 == 0 or update == 1:
                avg_p_r = np.mean([s['rew'] for p in ['p1', 'p2'] for s in storage[p]])
                avg_e_r = np.mean([s['rew'] for s in storage['e']])
                pw, ew = np.mean(p_win_buf) if p_win_buf else 0, np.mean(e_win_buf) if e_win_buf else 0
                pc, ec = np.mean(p_crash_buf) if p_crash_buf else 0, np.mean(e_crash_buf) if e_crash_buf else 0

                print(f"[{update:04d}/{num_updates}] 🛡️ {stage_name} | Lr: {curr_lr:.0e}")
                print(f" 📈 Rewards  | P_Avg: {avg_p_r:+.4f} | E_Avg: {avg_e_r:+.4f}")
                print(f" 🎯 P-Side   | WinRate: {pw:5.1%} | CrashRate: {pc:5.1%}")
                print(f" 🛸 E-Side   | WinRate: {ew:5.1%} | CrashRate: {ec:5.1%}")
                print(f" ⏱️ Misc     | AvgEpLen: {np.mean(ep_len_buf):.1f} | Ent_Coef: {self.ent_coef:.4f}")
                print("-" * 75)

                self.stats['p_rewards'].append(avg_p_r);
                self.stats['e_rewards'].append(avg_e_r)
                self.stats['p_win_rate'].append(pw);
                self.stats['e_win_rate'].append(ew)

        self.save_models("final")
        self._final_plot()

    def _update_policy(self, storage, agent_type):
        """标准 PPO 更新 (复用逻辑)"""
        agents = ['p1', 'p2'] if agent_type == 'p' else ['e']
        actor = self.p_actor if agent_type == 'p' else self.e_actor
        critic = self.p_critic if agent_type == 'p' else self.e_critic
        optimizer = self.p_optimizer if agent_type == 'p' else self.e_optimizer

        all_obs, all_acts, all_log_probs, all_rewards, all_dones, all_values = [], [], [], [], [], []
        for a in agents:
            for s in storage[a]:
                all_obs.append(s['obs']);
                all_acts.append(s['act']);
                all_log_probs.append(s['lp'])
                all_rewards.append(s['rew']);
                all_dones.append(s['done']);
                all_values.append(s['val'])

        b_obs = torch.FloatTensor(np.array(all_obs)).to(self.device)
        b_acts = torch.FloatTensor(np.array(all_acts)).to(self.device)
        b_log_probs = torch.FloatTensor(np.array(all_log_probs)).to(self.device)
        b_rewards = torch.FloatTensor(np.array(all_rewards)).to(self.device)
        b_dones = torch.FloatTensor(np.array(all_dones)).to(self.device)
        b_values = torch.FloatTensor(np.array(all_values)).to(self.device)

        with torch.no_grad():
            advantages = torch.zeros_like(b_rewards).to(self.device)
            lastgaelam = 0
            for t in reversed(range(len(b_rewards) - 1)):
                next_value = b_values[t + 1]
                delta = b_rewards[t] + self.gamma * next_value * (1 - b_dones[t]) - b_values[t]
                advantages[t] = lastgaelam = delta + self.gamma * self.gae_lambda * (1 - b_dones[t]) * lastgaelam
            returns = advantages + b_values

        for _ in range(4):  # Epoch = 4
            _, new_log_prob, entropy = actor.get_action(b_obs, b_acts)
            new_value = critic(b_obs).flatten()

            logratio = new_log_prob - b_log_probs
            ratio = logratio.exp()

            mb_advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            pg_loss1 = -mb_advantages * ratio
            pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - self.clip_coef, 1 + self.clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            v_loss = 0.5 * ((new_value - returns) ** 2).mean()
            loss = pg_loss - self.ent_coef * entropy.mean() + v_loss * self.vf_coef

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), self.max_grad_norm)
            optimizer.step()

    def save_models(self, suffix):
        os.makedirs('models', exist_ok=True)
        torch.save(self.p_actor.state_dict(), f"models/p_actor_{suffix}.pth")
        torch.save(self.e_actor.state_dict(), f"models/e_actor_{suffix}.pth")

    def _final_plot(self):
        os.makedirs('output', exist_ok=True)
        Plot.plot_learning_curve({"P_Reward": self.stats['p_rewards'], "E_Reward": self.stats['e_rewards']},
                                 filename="output/reward_curve.png")
        Plot.plot_learning_curve({"P_WinRate": self.stats['p_win_rate'], "E_WinRate": self.stats['e_win_rate']},
                                 filename="output/win_rate_curve.png")


if __name__ == "__main__":
    # 配置总步数建议放大，让课程学习的每个阶段都能充分收敛
    trainer = MAPPOTrainer(PursuitEvasionEnv(Config()), Config())
    trainer.train(total_timesteps=3000000, batch_size=2048)