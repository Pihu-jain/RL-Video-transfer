import gymnasium as gym
from gymnasium import spaces
import numpy as np, networkx as nx, random, math
from .node import Node, Packet
from .link import Link
from .traffic import frame_size_bytes, expected_psnr, expected_ssim

class VideoMeshEnv(gym.Env):
    def __init__(self, config):
        super().__init__(); self.cfg=config; self.n_nodes=config['n_nodes']; self.sink=self.n_nodes-1 #Initialization: Network and Parameters
        self.G = nx.random_geometric_graph(self.n_nodes, radius=0.35, seed=42) #Creates a random geometric network of n_nodes. 
        if not nx.is_connected(self.G):  # Ensure the network is connected
            comps=list(nx.connected_components(self.G))
            for i in range(len(comps)-1):
                a=list(comps[i])[0]; b=list(comps[i+1])[0]; self.G.add_edge(a,b)
        self.nodes=[Node(i, buffer_size=config['buffer_size'], battery_j=config['battery_init']) for i in range(self.n_nodes)] #Initialize nodes with buffer size and battery capacity
        self.links={} 
        for u,v in self.G.edges():
            pu=self.G.nodes[u]['pos']; pv=self.G.nodes[v]['pos']
            dist=math.hypot(pu[0]-pv[0], pu[1]-pv[1]) # influences packet loss and transmission power.
            self.links[(u,v)]=Link(u,v,dist); self.links[(v,u)]=Link(v,u,dist)  # distance between each link calculated by random geometric graph positions 
        self.max_neigh = max(dict(self.G.degree()).values())
        self.obs_len = self.max_neigh*2 + 4
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.obs_len,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([self.max_neigh,3,3])
        self.reset()

    def reset(self, seed=None):
        for n in self.nodes:
            n.queue.clear(); n.battery=self.cfg['battery_init']; n.is_awake=True; n.duty=1.0
        self.time=0; self.delivered_latencies=[]; self.delivered_psnrs=[]; self.delivered_ssims=[]; self.energy_used=0.0; self.lifetime_recorded=None
        return self._build_obs(0), {}

    def _neighbors(self,node): return list(self.G.neighbors(node))

    def _build_obs(self,node): #So each observation contains: Buffer occupancy, Battery ratio,Recent PSNR,Recent latency.
        neigh=self._neighbors(node); obs=[]
        for i in range(self.max_neigh):
            if i < len(neigh):
                u=node; v=neigh[i]; l=self.links.get((u,v)); prr=l.sample_prr()
                obs.append(prr); obs.append(1.0/prr if prr>0 else 1.0)
            else:
                obs.append(0.0); obs.append(0.0)
        q=len(self.nodes[node].queue)/float(self.nodes[node].buffer_size)
        b=self.nodes[node].battery/self.cfg['battery_init']
        recent_psnr=(self.delivered_psnrs[-1] if self.delivered_psnrs else 0.0)/40.0
        recent_lat=(self.delivered_latencies[-1] if self.delivered_latencies else 0.0)
        obs.extend([q,b,recent_psnr,recent_lat])
        return np.array(obs, dtype=np.float32) #add these into observation array for the node

    def step(self, action):
        controlled_node = self.time % self.n_nodes
        neigh_idx, bitrate_idx, duty_idx = int(action[0]), int(action[1]), int(action[2]) #agent action unpacking
        neigh = self._neighbors(controlled_node)
        duty_levels=[0.3,0.6,1.0]; self.nodes[controlled_node].duty = duty_levels[duty_idx] # set duty cycle
        self.nodes[controlled_node].is_awake = (random.random() < self.nodes[controlled_node].duty)
        if len(neigh)==0: next_hop = controlled_node 
        else:
            next_hop = neigh[neigh_idx] if neigh_idx < len(neigh) else neigh[0]  # choose next hop 
        if random.random() < self.cfg['frame_rate'] * self.cfg['step_time']:
            size = frame_size_bytes(bitrate_idx, self.cfg['step_time'])
            pkt = Packet(controlled_node, self.sink, size, self.time, bitrate_idx)
            _ = self.nodes[controlled_node].enqueue(pkt)

        delivered_packets=0
        total_psnr=0.0
        total_ssim=0.0
        total_latency=0.0
        energy_used=0.0
        overflows=0

        # Process transmissions for all nodes (one attempt per node per step)
        for node in range(self.n_nodes):
            if self.nodes[node].is_awake:
                pkt = self.nodes[node].dequeue()
                if pkt is None: continue
                tx_energy = pkt.size * 1e-6 * (0.5 + 0.5*(pkt.bitrate_idx/2.0))
                energy_used += tx_energy
                self.energy_used += tx_energy

                # routing decision: controlled node uses agent-chosen next_hop; others use simple RPL-like hop
                if node == controlled_node:
                    nh = next_hop
                else:
                    nbrs = self._neighbors(node)
                    if not nbrs:
                        nh = node
                    else:
                        dists = [(n, nx.shortest_path_length(self.G, n, self.sink)) for n in nbrs]
                        nh = min(dists, key=lambda x:x[1])[0]

                if (node, nh) in self.links:
                    delivered, delay, prr = self.links[(node, nh)].transmit(pkt)
                    if delivered:
                        if nh == self.sink:
                            ps = expected_psnr(pkt.bitrate_idx)
                            ss = expected_ssim(pkt.bitrate_idx)
                            total_psnr += ps
                            total_ssim += ss
                            total_latency += delay
                            delivered_packets += 1
                            self.delivered_psnrs.append(ps)
                            self.delivered_ssims.append(ss)
                            self.delivered_latencies.append(delay)
                        else:
                            enq = self.nodes[nh].enqueue(pkt)
                            if not enq:
                                overflows += 1
                    else:
                        # packet lost
                        pass
                else:
                    # no link -> drop
                    pass

                # deduct energy from node battery
                self.nodes[node].battery -= tx_energy

        # update lifetime if a node died
        if self.lifetime_recorded is None:
            for n in self.nodes:
                if n.battery <= 0:
                    self.lifetime_recorded = self.time
                    break

        # aggregated metrics
        avg_psnr = (total_psnr/delivered_packets) if delivered_packets else 0.0
        avg_ssim = (total_ssim/delivered_packets) if delivered_packets else 0.0
        # 95th percentile latency of recorded deliveries (if none, set 0)
        p95_latency = float(np.percentile(self.delivered_latencies, 95)) if len(self.delivered_latencies)>0 else 0.0

        # ---------------------------
        # Energy-Aware Reward Function
        # ---------------------------
        # Normalizations (adjust denominators as needed)
        norm_psnr = avg_psnr / 40.0           # PSNR roughly up to ~40 dB
        norm_ssim = avg_ssim                  # SSIM already 0..1
        norm_latency = min(total_latency, 1.0)  # clamp per-step latency
        # scale energy relative to expected per-step range (tune if needed)
        norm_energy = energy_used / 500.0

        # QoS score: weight PSNR vs SSIM
        qos_score = 0.6 * norm_psnr + 0.4 * norm_ssim

        # energy + latency penalty
        energy_penalty = 0.4 * norm_energy + 0.6 * norm_latency

        # dynamic battery weighting: stronger penalty as avg battery depletes
        avg_battery = float(np.mean([n.battery for n in self.nodes]))
        dynamic_weight = (1.0 - np.clip(avg_battery / self.cfg['battery_init'], 0.0, 1.0))

        # combine into final reward (higher is better)
        reward = qos_score - (energy_penalty * (1.0 + dynamic_weight))

        # small stability bonus / penalty to encourage keeping batteries healthy
        if avg_battery > 80.0:
            reward += 0.02
        elif avg_battery < 30.0:
            reward -= 0.02

        # convert reward to float and maybe scale up for better learning signal
        reward = float(reward)

        # advance time and done flag
        self.time += 1
        done = self.time >= self.cfg['max_steps']

        # information dict (consistent keys for evaluation)
        info = {
            'avg_psnr': float(avg_psnr),
            'avg_ssim': float(avg_ssim),
            '95p_latency': float(p95_latency),
            'energy_j': float(energy_used),
            'overflows': int(overflows),
            'lifetime': self.lifetime_recorded
        }

        obs = self._build_obs(self.time % self.n_nodes)
        return obs, reward, bool(done), False, info
