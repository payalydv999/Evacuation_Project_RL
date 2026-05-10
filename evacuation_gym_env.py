import gymnasium as gym
from gymnasium import spaces
import numpy as np
import osmnx as ox
import random

from dynamic_environment import update_dynamic_conditions


class EvacuationEnv(gym.Env):
    def __init__(self, graph_path="cleaned_graph.graphml", max_neighbors=8):
        super().__init__()

        self.G = ox.load_graphml(graph_path)
        self.nodes = list(self.G.nodes())
        self.max_neighbors = max_neighbors
        self.max_steps = min(2000, max(200, len(self.nodes) // 10))

        self.action_space = spaces.Discrete(max_neighbors)
        self.observation_space = spaces.Box(
            low=-1e6,
            high=1e6,
            shape=(10,),
            dtype=np.float32
        )

    def _edge_cost(self, u, v):
        edge_dict = self.G.get_edge_data(u, v)
        if edge_dict is None:
            return 1000.0

        edge = list(edge_dict.values())[0]

        if edge.get("blocked", False):
            return 10000.0

        base = float(edge.get("travel_time", 1.0))
        factor = float(edge.get("traffic_factor", 1.0))
        return base * factor

    def _get_state(self):
        cx = float(self.G.nodes[self.current_node]["x"])
        cy = float(self.G.nodes[self.current_node]["y"])
        gx = float(self.G.nodes[self.goal_node]["x"])
        gy = float(self.G.nodes[self.goal_node]["y"])

        neighbors = list(self.G.neighbors(self.current_node))
        avg_cost = np.mean(
            [self._edge_cost(self.current_node, n) for n in neighbors]
        ) if neighbors else 1000.0

        return np.array([
            cx, cy, gx, gy,
            np.hypot(cx - gx, cy - gy),
            len(neighbors),
            self.max_steps - self.steps,
            self.path_length,
            avg_cost,
            random.random()
        ], dtype=np.float32)

    def reset(self):
        self.start_node = random.choice(self.nodes)
        self.goal_node = random.choice(self.nodes)

        while self.goal_node == self.start_node:
            self.goal_node = random.choice(self.nodes)

        self.current_node = self.start_node
        self.path = [self.current_node]
        self.path_length = 0.0
        self.steps = 0

        blocked, congested, avg = update_dynamic_conditions(self.G)

        print("\nNEW EPISODE")
        print(f"Start Node       : {self.start_node}")
        print(f"Goal Node        : {self.goal_node}")
        print(f"Blocked Roads    : {blocked}")
        print(f"Congested Roads  : {congested}")
        print(f"Avg Traffic      : {avg:.2f}")

        return self._get_state()

    def step(self, action):
        self.steps += 1
        update_dynamic_conditions(self.G)

        neighbors = list(self.G.neighbors(self.current_node))[:self.max_neighbors]

        if len(neighbors) == 0:
            return self._get_state(), -100.0, True, {}

        if action >= len(neighbors):
            return self._get_state(), -20.0, False, {}

        next_node = neighbors[action]
        move_cost = self._edge_cost(self.current_node, next_node)

        if move_cost >= 10000:
            return self._get_state(), -100.0, False, {}

        self.current_node = next_node
        self.path.append(next_node)
        self.path_length += move_cost

        done = self.steps >= self.max_steps or self.current_node == self.goal_node
        goal_x = self.G.nodes[self.goal_node]["x"]
        goal_y = self.G.nodes[self.goal_node]["y"]
        cur_x = self.G.nodes[self.current_node]["x"]
        cur_y = self.G.nodes[self.current_node]["y"]

        distance_to_goal = np.hypot(cur_x - goal_x, cur_y - goal_y)

        reward = (
            2000.0 if self.current_node == self.goal_node
            else -move_cost - 0.5 * distance_to_goal
        )

        if next_node in self.path:
            return self._get_state(), -100.0, False, {}

        return self._get_state(), reward, done, {}