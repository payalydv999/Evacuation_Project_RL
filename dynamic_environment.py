import random


def update_dynamic_conditions(G, disaster_prob=0.02, congestion_prob=0.15):
    blocked_count = 0
    congested_count = 0
    traffic_factors = []

    for u, v, k, data in G.edges(keys=True, data=True):
        data["blocked"] = False
        data["traffic_factor"] = 1.0

        if random.random() < disaster_prob:
            data["blocked"] = True
            data["traffic_factor"] = 9999.0
            blocked_count += 1
        elif random.random() < congestion_prob:
            factor = random.uniform(1.5, 4.0)
            data["traffic_factor"] = factor
            traffic_factors.append(factor)
            congested_count += 1

    avg_traffic = sum(traffic_factors) / len(traffic_factors) if traffic_factors else 1.0

    return blocked_count, congested_count, avg_traffic