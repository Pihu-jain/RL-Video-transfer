import matplotlib.pyplot as plt, os
from utils.metrics import summary
def plot_training(reward_log, path):
    plt.figure(figsize=(6,4)); plt.plot(reward_log); plt.xlabel('Episode'); plt.ylabel('Total Reward'); plt.title('Training Reward'); plt.savefig(path); plt.close()
def evaluate_and_plot(agent, env, prefix, episodes=5):
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    results=[]; rnd=[]
    for ep in range(episodes):
        obs,_=env.reset(); done=False
        while not done:
            a,_=agent.select_action(obs); obs,r,done,_,info=env.step(a)
        results.append(summary(env))
    for ep in range(episodes):
        obs,_=env.reset(); done=False
        while not done:
            a=env.action_space.sample(); obs,r,done,_,info=env.step(a)
        rnd.append(summary(env))
    mean = {k: sum(res[k] for res in results)/len(results) for k in results[0]}
    mean_rnd = {k: sum(res[k] for res in rnd)/len(rnd) for k in rnd[0]}
    plt.figure(figsize=(6,4)); plt.scatter([mean['energy_j']],[mean['avg_psnr']], label='Agent'); plt.scatter([mean_rnd['energy_j']],[mean_rnd['avg_psnr']], label='Random'); plt.xlabel('Energy (J)'); plt.ylabel('Avg PSNR'); plt.legend(); plt.title('Energy vs PSNR'); plt.savefig(prefix+'pareto.png'); plt.close()
    print('Agent:', mean); print('Random:', mean_rnd)
def pareto_sweep(agent_factory, env_factory, param_name, values, out_prefix):
    points=[]
    for v in values:
        env = env_factory(); env.cfg[param_name]=v
        agent = agent_factory()
        obs,_=env.reset(); done=False
        while not done:
            a,_=agent.select_action(obs); obs,r,done,_,info=env.step(a)
        s=summary(env); points.append((s['energy_j'], s['avg_psnr'], v))
    xs=[p[0] for p in points]; ys=[p[1] for p in points]; lbls=[p[2] for p in points]
    plt.figure(figsize=(6,4)); plt.scatter(xs, ys)
    for i,txt in enumerate(lbls): plt.annotate(str(txt),(xs[i],ys[i]))
    plt.xlabel('Energy'); plt.ylabel('Avg PSNR'); plt.title('Pareto sweep'); plt.savefig(out_prefix+'pareto_sweep.png'); plt.close()
    print('saved', out_prefix+'pareto_sweep.png')
