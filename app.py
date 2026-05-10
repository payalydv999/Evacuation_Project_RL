import streamlit as st
import osmnx as ox
import networkx as nx
import random
import matplotlib.pyplot as plt
import torch

from dynamic_environment import update_dynamic_conditions

st.set_page_config(page_title="AI Evacuation Routing", layout="wide")
st.title(" Dynamic City Evacuation Demo")

@st.cache_resource
def load_graph():
    return ox.load_graphml("cleaned_graph.graphml")

G = load_graph()

nodes = list(G.nodes)

source = st.sidebar.selectbox("Source", nodes, index=0)
goal_candidates = [n for n in nodes if n != source]
goal = st.sidebar.selectbox("Goal", goal_candidates, index=min(10, len(goal_candidates)-1))

disaster_prob = st.sidebar.slider("Disaster Probability", 0.0, 1.0, 0.05)
congestion_prob = st.sidebar.slider("Congestion Probability", 0.0, 1.0, 0.15)

if st.button("Run Evacuation Simulation"):
    blocked_count, congested_count, avg_traffic = update_dynamic_conditions(
        G,
        disaster_prob=disaster_prob,
        congestion_prob=congestion_prob
    )

    def edge_weight(u, v, data):
        edge_data = list(data.values())[0]
        if edge_data.get("blocked", False):
            return 999999
        return edge_data.get("length", 1) * edge_data.get("traffic_factor", 1.0)

    try:
        route = nx.shortest_path(G, source, goal, weight=edge_weight)

        st.success("✅ Safe evacuation path found")
        st.write("### Route")
        st.write(route)

        col1, col2, col3 = st.columns(3)
        col1.metric("Blocked Roads", blocked_count)
        col2.metric("Congested Roads", congested_count)
        col3.metric("Avg Traffic", round(avg_traffic, 2))

        fig, ax = ox.plot_graph_route(
            G,
            route,
            route_linewidth=4,
            node_size=8,
            show=False,
            close=False
        )
        st.pyplot(fig)

    except:
        st.error("❌ No safe evacuation route found")