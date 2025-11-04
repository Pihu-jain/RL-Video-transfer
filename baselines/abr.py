class ABRHeuristic:
    def __init__(self, env): self.env=env
    def choose_bitrate(self, node):
        q = len(self.env.nodes[node].queue)/float(self.env.nodes[node].buffer_size)
        b = self.env.nodes[node].battery / self.env.cfg['battery_init']
        if q>0.6 or b<0.2: return 0
        if q>0.3 or b<0.5: return 1
        return 2
    def action_for(self, node):
        return (0, self.choose_bitrate(node), 1)
