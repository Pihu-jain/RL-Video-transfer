class FixedDutyBaseline:
    def __init__(self, env, duty=0.6, bitrate=1):
        self.env = env; self.duty=duty; self.bitrate=bitrate
    def action_for(self, node):
        nlevels=[0.3,0.6,1.0]; duty_idx = min(range(len(nlevels)), key=lambda i: abs(nlevels[i]-self.duty))
        neigh_idx = 0; return (neigh_idx, self.bitrate, duty_idx)
