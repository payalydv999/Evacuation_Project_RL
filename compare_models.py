import time
import torch
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

from evacuation_gym_env import EvacuationEnv
from dqn_agent import DQN


def run_dqn(env, model):
    state = env.reset()
    success = False

    for _ in range(env.max_steps):
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            action = torch.argmax(model(state_tensor)).item()

        state, _, done, _ = env.step(action)

        if done:
            success = env.current_node == env.goal_node
            break

    return env.path_length, success


def run_dijkstra(env):
    try:
        path = nx.shortest_path(
            env.G,
            env.start_node,
            env.goal_node
        )

        cost = 0
        success = True

        for i in range(len(path) - 1):
            edge_cost = env._edge_cost(path[i], path[i + 1])

            if edge_cost >= 10000:
                success = False
                break

            cost += edge_cost

        return cost, success

    except:
        return 9999, False


def compare_dynamic(num_trials=50):
    env = EvacuationEnv()

    model = DQN(10, env.action_space.n)
    model.load_state_dict(
        torch.load("dynamic_city_dqn.pth", map_location="cpu")
    )
    model.eval()

    dqn_costs = []
    dij_costs = []

    dqn_success = 0
    dij_success = 0

    for trial in range(num_trials):
        print(f"Running scenario {trial+1}/{num_trials}")

        env.reset()

        dqn_cost, dqn_ok = run_dqn(env, model)
        dij_cost, dij_ok = run_dijkstra(env)

        dqn_costs.append(dqn_cost)
        dij_costs.append(dij_cost)

        dqn_success += int(dqn_ok)
        dij_success += int(dij_ok)

    avg_dqn = np.mean(dqn_costs)
    avg_dij = np.mean(dij_costs)

    dqn_success_rate = (dqn_success / num_trials) * 100
    dij_success_rate = (dij_success / num_trials) * 100

    print("\nDYNAMIC ENVIRONMENT COMPARISON")
    print("-" * 60)
    print(f"DQN Avg Cost         : {avg_dqn:.2f}")
    print(f"Dijkstra Avg Cost    : {avg_dij:.2f}")
    print(f"DQN Success Rate     : {dqn_success_rate:.2f}%")
    print(f"Dijkstra Success Rate: {dij_success_rate:.2f}%")

    # average cost
    plt.figure(figsize=(8, 5))
    plt.bar(["DQN", "Dijkstra"], [avg_dqn, avg_dij])
    plt.ylabel("Average Path Cost")
    plt.title("Dynamic Scenario Average Path Cost")
    plt.grid(True)
    plt.show()

    # success rate
    plt.figure(figsize=(8, 5))
    plt.bar(["DQN", "Dijkstra"], [dqn_success_rate, dij_success_rate])
    plt.ylabel("Success Rate (%)")
    plt.title("Dynamic Environment Goal Success Rate")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    compare_dynamic()