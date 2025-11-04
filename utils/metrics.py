import numpy as np
def compute_95p(latencies):
    if len(latencies)==0: return 0.0
    return float(np.percentile(latencies,95))
def total_energy(env): return float(env.energy_used)
def network_lifetime(env):
    if env.lifetime_recorded is None: return float(env.time)
    return float(env.lifetime_recorded)
def summary(env):
    return {
        'avg_psnr': float(np.mean(env.delivered_psnrs)) if env.delivered_psnrs else 0.0,
        'avg_ssim': float(np.mean(env.delivered_ssims)) if env.delivered_ssims else 0.0,
        '95p_latency': compute_95p(env.delivered_latencies),
        'energy_j': total_energy(env),
        'lifetime': network_lifetime(env)
    }
