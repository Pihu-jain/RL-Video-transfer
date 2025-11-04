from env.network_env import VideoMeshEnv
from rl.ppo import PPOAgent
from baselines.rpl import RPLBaseline
from baselines.fixed_duty import FixedDutyBaseline
from baselines.abr import ABRHeuristic
from utils.config import CFG
from utils.visualize import evaluate_and_plot, pareto_sweep

def run_baselines():
    cfg = CFG
    env = VideoMeshEnv(cfg)

    # --- RPL baseline ---
    rpl = RPLBaseline(env)
    obs, _ = env.reset()
    done = False
    while not done:
        node = env.time % env.n_nodes
        nh = rpl.next_hop(node)
        neighs = list(env.G.neighbors(node))
        neigh_idx = neighs.index(nh) if nh in neighs else 0
        action = (neigh_idx, 1, 1)
        obs, r, done, _, info = env.step(action)
    print('RPL run done.')

    # --- Fixed Duty baseline ---
    obs, _ = env.reset()
    done = False
    fixed = FixedDutyBaseline(env)
    while not done:
        node = env.time % env.n_nodes
        action = fixed.action_for(node)
        obs, r, done, _, info = env.step(action)
    print('Fixed duty run done.')

    # --- ABR baseline ---
    obs, _ = env.reset()
    done = False
    abr = ABRHeuristic(env)
    while not done:
        node = env.time % env.n_nodes
        action = abr.action_for(node)
        obs, r, done, _, info = env.step(action)
    print('ABR run done.')


def main():
    cfg = CFG
    env = VideoMeshEnv(cfg)
    agent = PPOAgent(env.observation_space.shape[0], env.action_space, device=cfg.get('device', 'cpu'))

    try:
        agent.load('results/models/ppo_final.pt')
        print('Loaded PPO model.')
    except Exception as e:
        print('No model loaded (run train.py first)', e)

    # Evaluate PPO agent
    evaluate_and_plot(agent, env, 'results/plots/eval_')

    # Pareto sweep across frame_rate
    def env_factory():
        return VideoMeshEnv(cfg)

    def agent_factory():
        a = PPOAgent(env.observation_space.shape[0], env.action_space, device=cfg.get('device', 'cpu'))
        try:
            a.load('results/models/ppo_final.pt')
        except Exception:
            pass
        return a

    values = [0.2, 0.5, 1.0, 2.0]
    pareto_sweep(agent_factory, env_factory, 'frame_rate', values, 'results/plots/pareto_')

    # Run traditional baselines for comparison
    run_baselines()


if __name__ == '__main__':
    main()
