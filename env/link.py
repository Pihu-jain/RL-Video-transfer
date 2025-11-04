import random, math
class Link:
    def __init__(self, a, b, distance):
        self.a=a; self.b=b; self.distance=distance
        self.base_prr = max(0.1, 1.0 - (distance/1.2))
    def sample_prr(self):
        return max(0.02, min(1.0, random.gauss(self.base_prr, 0.08)))
    def transmit(self, packet):
        prr=self.sample_prr()
        delivered = random.random() < prr
        delay = 0.01 + (1.0 - prr) * 0.5
        return delivered, delay, prr
