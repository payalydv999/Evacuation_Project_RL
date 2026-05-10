from evacuation_gym_env import EvacuationEnv
import numpy as np


env = EvacuationEnv()
state = env.reset()

print("\nENVIRONMENT TEST")
print(f"State Shape  : {state.shape}")
print(f"Action Space : {env.action_space.n}")

total_reward = 0

for i in range(20):
    action = np.random.randint(0, env.action_space.n)
    next_state, reward, done, _ = env.step(action)

    total_reward += reward

    print(f"Step {i+1:02d} | Reward={reward:.2f} | Done={done}")

    if done:
        break

print(f"\nTotal Reward: {total_reward:.2f}")
print(f"Visited Nodes: {len(env.path)}")
print(f"Path Cost: {env.path_length:.2f}")