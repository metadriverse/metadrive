# pytest does not collect this file, because its name does not start with `test_`.
# It is a script, not a test. It reads the file cpii.osm.pbf from the working directory. This file is not in the
# repository.
import osmnx as ox
from pyrosm import OSM

# get real map in PBF fromat from https://extract.bbbike.org/
# install pyrosm and all dependencies via pip install pyrosm osmnx networkx

# Initialize the reader
osm = OSM("cpii.osm.pbf")

# Get the nodes and edges of the driving network
nodes, edges = osm.get_network(nodes=True, network_type="driving")
# Create NetworkX graph
G = osm.to_graph(nodes, edges, graph_type="networkx")

ccc = edges.head(40)
# print(ccc.geometry)
ox.plot_graph(G)
