import collections
class Packet:
    def __init__(self, src, dst, size_bytes, creation_time, bitrate_idx):
        self.src = src; self.dst = dst; self.size = size_bytes; self.creation_time = creation_time; self.bitrate_idx = bitrate_idx

class Node:
    def __init__(self, node_id, buffer_size=50, battery_j=100.0):
        self.id = node_id
        self.queue = collections.deque()
        self.buffer_size = buffer_size
        self.battery = battery_j
        self.is_awake = True
        self.duty = 1.0
    def enqueue(self, pkt):
        if len(self.queue) >= self.buffer_size: return False
        self.queue.append(pkt); return True
    def dequeue(self):
        if self.queue: return self.queue.popleft()
        return None
