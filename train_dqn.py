import torch
import matplotlib.pyplot as plt

from evacuation_gym_env import EvacuationEnv
from dqn_agent import DQNAgent


def train(episodes=1500):
    env = EvacuationEnv()
    agent = DQNAgent(10, env.action_space.n)

    reward_history = []

    print("=" * 70)
    print("DQN TRAINING STARTED")
    print("=" * 70)

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0

        for step in range(env.max_steps):
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)

            agent.remember(state, action, reward, next_state, done)
            agent.replay()

            state = next_state
            total_reward += reward

            if done:
                break

        reward_history.append(total_reward)

        if ep % 10 == 0:
            agent.target.load_state_dict(agent.model.state_dict())

        print(
            f"Episode {ep+1:04d} | "
            f"Reward={total_reward:10.2f} | "
            f"Steps={step+1:4d} | "
            f"Epsilon={agent.epsilon:.3f}"
        )

    torch.save(agent.model.state_dict(), "dynamic_city_dqn.pth")
    print("\nModel saved as dynamic_city_dqn.pth")

    
    plt.figure(figsize=(12, 6))
    plt.plot(reward_history, linewidth=1)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("DQN Training Reward Convergence")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    train()