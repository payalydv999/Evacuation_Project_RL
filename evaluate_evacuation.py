import torch
import osmnx as ox
import matplotlib.pyplot as plt

from evacuation_gym_env import EvacuationEnv
from dqn_agent import DQN


def evaluate():
    env = EvacuationEnv()

    model = DQN(10, env.action_space.n)
    model.load_state_dict(
        torch.load("dynamic_city_dqn.pth", map_location="cpu")
    )
    model.eval()

    state = env.reset()

    for _ in range(env.max_steps):
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            action = torch.argmax(model(state_tensor)).item()

        state, reward, done, _ = env.step(action)

        if done:
            break

    print("\nEVALUATION RESULTS")
    print("-" * 60)
    print(f"Visited Nodes     : {len(env.path)}")
    print(f"Final Path Cost   : {env.path_length:.2f}")
    print(f"Goal Reached      : {env.current_node == env.goal_node}")

    fig, ax = ox.plot_graph_route(
        env.G,
        env.path,
        route_linewidth=4,
        node_size=0,
        show=False,
        close=False
    )

    plt.title(
        f"DQN Route | Cost={env.path_length:.2f} | Nodes={len(env.path)}"
    )
    plt.show()


if __name__ == "__main__":
    evaluate()