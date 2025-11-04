import networkx as nx
class RPLBaseline:
    def __init__(self, env): self.env=env; self.G=env.G
    def next_hop(self, node):
        try:
            path = nx.shortest_path(self.G, node, self.env.sink)
            return path[1] if len(path)>=2 else node
        except Exception:
            neigh=list(self.G.neighbors(node)); return neigh[0] if neigh else node
