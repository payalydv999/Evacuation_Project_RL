import osmnx as ox
import networkx as nx

RAW_GRAPH = "raw_jaipur.graphml"
CLEAN_GRAPH = "cleaned_graph.graphml"


def clean_graph():
    G = ox.load_graphml(RAW_GRAPH)

    raw_nodes = len(G.nodes)
    raw_edges = len(G.edges)

    largest_cc = max(nx.weakly_connected_components(G), key=len)
    G = G.subgraph(largest_cc).copy()

    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)

    clean_nodes = len(G.nodes)
    clean_edges = len(G.edges)

    print("BEFORE CLEANING")
    print(f"Nodes: {raw_nodes}")
    print(f"Edges: {raw_edges}")

    print("\nAFTER CLEANING")
    print(f"Nodes: {clean_nodes}")
    print(f"Edges: {clean_edges}")

    ox.save_graphml(G, CLEAN_GRAPH)
    print(f"\nSaved cleaned graph as {CLEAN_GRAPH}")


if __name__ == "__main__":
    clean_graph()