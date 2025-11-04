from env.network_env import VideoMeshEnv
from rl.ppo import PPOAgent
from utils.config import CFG
from utils.visualize import plot_training
import os, numpy as np
os.makedirs('results/models', exist_ok=True); os.makedirs('results/logs', exist_ok=True); os.makedirs('results/plots', exist_ok=True)
def main():
    cfg=CFG; env=VideoMeshEnv(cfg); agent=PPOAgent(env.observation_space.shape[0], env.action_space, device=cfg.get('device','cpu'))
    reward_log=[]
    for ep in range(cfg['train_episodes']):
        obs,_=env.reset(); ep_reward=0.0; done=False; step=0
        while not done:
            action, logp = agent.select_action(obs) # next action based on current observation - (neighbour, bitrate, dutycycle)
            next_obs, reward, done, truncated, info = env.step(action) # take step/action in environment 
            agent.store_transition(obs, action, reward, logp, done) # store transition in buffer
            obs=next_obs; ep_reward+=reward; step+=1 # update observation and episode reward 
            if step>=cfg['steps_per_episode']: break
        agent.update(); reward_log.append(ep_reward)
        if (ep+1)%cfg['print_every']==0: print(f"Ep {ep+1}/{cfg['train_episodes']} Reward {ep_reward:.2f} Avg10 {np.mean(reward_log[-10:]):.2f}")
        if (ep+1)%cfg['save_every']==0: agent.save(f"results/models/ppo_ep{ep+1}.pt")
    agent.save('results/models/ppo_final.pt'); plot_training(reward_log, 'results/plots/training_reward.png')
if __name__=='__main__':
    main()
