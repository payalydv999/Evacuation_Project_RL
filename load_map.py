import osmnx as ox
import networkx as nx
import matplotlib.pyplot as plt

RAW_GRAPH = "raw_jaipur.graphml"
PLACE_NAME = "Jawahar Circle, Jaipur, Rajasthan, India"
FALLBACK_POINT = (26.8545, 75.8058)


def download_map():
    print("=" * 60)
    print("DOWNLOADING SMALL ROAD NETWORK")
    print("=" * 60)

    try:
        print("Trying graph_from_place()...")
        G = ox.graph_from_place(
            PLACE_NAME,
            network_type="drive",
            simplify=True
        )
        area_name = PLACE_NAME

    except Exception as e:
        print(f"graph_from_place failed: {e}")
        print("Switching to graph_from_point fallback...")

        G = ox.graph_from_point(
            FALLBACK_POINT,
            dist=250,
            network_type="drive",
            simplify=True
        )
        area_name = "Jawahar Circle 250m radius"

    num_nodes = len(G.nodes)
    num_edges = len(G.edges)
    avg_degree = sum(dict(G.degree()).values()) / num_nodes
    num_components = nx.number_weakly_connected_components(G)

    print("\nGRAPH STATISTICS")
    print("-" * 60)
    print(f"Area                : {area_name}")
    print(f"Total Nodes         : {num_nodes}")
    print(f"Total Edges         : {num_edges}")
    print(f"Average Degree      : {avg_degree:.2f}")
    print(f"Connected Components: {num_components}")

    ox.save_graphml(G, RAW_GRAPH)
    print(f"\nGraph saved as: {RAW_GRAPH}")

    fig, ax = ox.plot_graph(
        G,
        node_size=10,
        edge_linewidth=1.0,
        show=False,
        close=False
    )

    plt.title(f"Road Network: {area_name}")
    plt.show()


if __name__ == "__main__":
    download_map()