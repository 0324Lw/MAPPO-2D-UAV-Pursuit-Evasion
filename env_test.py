import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from env import PursuitEvasionEnv, Config
import os


def test_spaces_and_dimensions(env):
    print("=== 1. 测试空间维度与数值输出 ===")
    obs, info = env.reset(seed=42)

    print("观测空间维度检查:")
    for agent, space in env.observation_space.spaces.items():
        print(f"  {agent}: {space.shape}, 类型: {space.dtype}")
        assert obs[agent].shape == space.shape, f"{agent} 观测维度不匹配!"
        assert np.all((obs[agent] >= -1.0) & (obs[agent] <= 1.0)), f"{agent} 观测值未严格归一化至 [-1, 1]!"

    print("\n动作空间维度检查:")
    for agent, space in env.action_space.spaces.items():
        print(f"  {agent}: {space.shape}, 范围: [{space.low[0]}, {space.high[0]}]")

    print("\n单步核心交互 (step) 测试...")
    actions = env.action_space.sample()
    next_obs, rewards, terminated, truncated, info = env.step(actions)

    print(" -> 交互成功! 数值边界检查通过。")
    print(f" -> 示例单步奖励输出: {rewards}")
    print("===================================\n")


def generate_static_plots(env, num_plots=3):
    print(f"=== 2. 生成 {num_plots} 张静态环境布局图 ===")
    os.makedirs('output', exist_ok=True)

    for i in range(num_plots):
        env.reset(seed=100 + i)  # 使用不同种子保证多样性
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_xlim(0, env.cfg.W)
        ax.set_ylim(0, env.cfg.H)
        ax.set_aspect('equal')
        ax.set_title(f"Environment Layout with Safe Zones - Map {i + 1}")

        # 绘制障碍物
        for ox, oy, orad in env.obstacles:
            circle = Circle((ox, oy), orad, color='gray', alpha=0.5)
            ax.add_patch(circle)

            # 绘制人工势场警告区 (虚线)
            warn_circle = Circle((ox, oy), orad + env.cfg.WARN_DIST, color='red', fill=False, linestyle='--', alpha=0.3)
            ax.add_patch(warn_circle)

        # 绘制无人机及其朝向
        colors = {'p1': 'red', 'p2': 'orange', 'e': 'blue'}
        labels = {'p1': 'Pursuer 1', 'p2': 'Pursuer 2', 'e': 'Evader'}
        for agent in env.agents:
            state = env.state[agent]
            ax.plot(state['x'], state['y'], marker='o', color=colors[agent], markersize=8, label=labels[agent])
            dx, dy = np.cos(state['theta']) * 3, np.sin(state['theta']) * 3
            ax.arrow(state['x'], state['y'], dx, dy, head_width=1, head_length=1.5, fc=colors[agent], ec=colors[agent])

        ax.legend()
        plt.grid(True, linestyle=':', alpha=0.6)
        filename = f"output/static_map_{i + 1}.png"
        plt.savefig(filename, dpi=150)
        plt.close()
        print(f"已保存: {filename}")
    print("===================================\n")


def run_10000_steps_and_analyze(env):
    print("=== 3 & 4. 运行 10000 步大样本测试并进行数据分析 ===")
    env.reset()
    records = []

    steps = 0
    episodes = 0
    while steps < 10000:
        actions = env.action_space.sample()
        _, _, terminated, truncated, info = env.step(actions)

        # 展平 info 字典，提取每个奖励组件
        flat_info = {}
        for agent, agent_info in info.items():
            for key, val in agent_info.items():
                flat_info[f"{agent}_{key}"] = val
        records.append(flat_info)

        steps += 1
        if all(terminated.values()) or all(truncated.values()):
            env.reset()
            episodes += 1

    print(f"运行完毕！总计步数: 10000, 触发了 {episodes} 个完整回合。")

    # 转换为 DataFrame 并填充 NaN (某些稀疏奖励只有在回合结束时才有)
    df = pd.DataFrame(records).fillna(0.0)

    # 定义统计函数
    stats = df.agg([
        'mean', 'var', 'min',
        lambda x: x.quantile(0.25),
        'median',
        lambda x: x.quantile(0.75),
        'max'
    ]).T
    stats.columns = ['mean', 'var', 'min', '25%', '50%', '75%', 'max']

    pd.set_option('display.max_rows', None)
    pd.set_option('display.float_format', '{:.4f}'.format)

    print("\n--- 追逐机 1 (p1) 奖励组件统计 ---")
    p1_cols = [c for c in df.columns if c.startswith('p1_')]
    print(stats.loc[p1_cols])

    print("\n--- 逃跑机 (e) 奖励组件统计 ---")
    e_cols = [c for c in df.columns if c.startswith('e_')]
    print(stats.loc[e_cols])
    print("===================================\n")


if __name__ == "__main__":
    # 实例化环境
    test_env = PursuitEvasionEnv(Config())

    # 执行测试流程
    test_spaces_and_dimensions(test_env)
    generate_static_plots(test_env)
    run_10000_steps_and_analyze(test_env)