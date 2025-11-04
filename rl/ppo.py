import torch, torch.nn as nn, torch.optim as optim
import numpy as np
class ActorCritic(nn.Module):
    def __init__(self, obs_dim, max_neigh, n_bit=3, n_duty=3):
        super().__init__(); self.shared=nn.Sequential(nn.Linear(obs_dim,256), nn.ReLU(), nn.Linear(256,128), nn.ReLU())
        self.neigh_head=nn.Linear(128,max_neigh); self.bit_head=nn.Linear(128,n_bit); self.duty_head=nn.Linear(128,n_duty); self.value_head=nn.Linear(128,1)
    def forward(self,x):
        x=self.shared(x); return self.neigh_head(x), self.bit_head(x), self.duty_head(x), self.value_head(x)
class PPOAgent:
    def __init__(self, obs_dim, action_space, lr=3e-4, gamma=0.99, clip=0.2, epochs=4, batch_size=64, device='cpu'):
        self.obs_dim=obs_dim; self.max_neigh=action_space.nvec[0]; self.device=torch.device(device)
        self.net=ActorCritic(obs_dim,self.max_neigh).to(self.device); self.opt=optim.Adam(self.net.parameters(), lr=lr)
        self.gamma=gamma; self.clip=clip; self.epochs=epochs; self.batch_size=batch_size; self.clear_buffer()
    def select_action(self, state):
        s=torch.tensor(state,dtype=torch.float32).unsqueeze(0).to(self.device)
        neigh_logits, bit_logits, duty_logits, val = self.net(s)
        neigh_p=torch.softmax(neigh_logits,dim=-1); bit_p=torch.softmax(bit_logits,dim=-1); duty_p=torch.softmax(duty_logits,dim=-1)
        neigh=torch.multinomial(neigh_p,1).item(); bit=torch.multinomial(bit_p,1).item(); duty=torch.multinomial(duty_p,1).item()
        logp=(torch.log(neigh_p[0,neigh])+torch.log(bit_p[0,bit])+torch.log(duty_p[0,duty])).item()
        return (neigh,bit,duty), logp
    def store_transition(self, state, action, reward, logp, done):
        self.states.append(state); self.actions.append(action); self.rewards.append(reward); self.logps.append(logp); self.dones.append(done)
    def update(self):
        R=0; returns=[]
        for r in reversed(self.rewards): R=r+self.gamma*R; returns.insert(0,R)
        S=torch.tensor(self.states,dtype=torch.float32); A=torch.tensor(self.actions,dtype=torch.long); OLD=torch.tensor(self.logps,dtype=torch.float32); R=torch.tensor(returns,dtype=torch.float32)
        R=(R-R.mean())/(R.std()+1e-8)
        dataset=torch.utils.data.TensorDataset(S,A,OLD,R); loader=torch.utils.data.DataLoader(dataset,batch_size=min(self.batch_size,len(dataset)),shuffle=True)
        for _ in range(self.epochs):
            for s,a,old_lp,rb in loader:
                neigh_logits,bit_logits,duty_logits,vals=self.net(s)
                neigh_p=torch.softmax(neigh_logits,dim=-1); bit_p=torch.softmax(bit_logits,dim=-1); duty_p=torch.softmax(duty_logits,dim=-1)
                idx_neigh=a[:,0].unsqueeze(-1); idx_bit=a[:,1].unsqueeze(-1); idx_duty=a[:,2].unsqueeze(-1)
                new_lp=(torch.log(torch.gather(neigh_p,1,idx_neigh).squeeze()+1e-8)+torch.log(torch.gather(bit_p,1,idx_bit).squeeze()+1e-8)+torch.log(torch.gather(duty_p,1,idx_duty).squeeze()+1e-8))
                ratio=torch.exp(new_lp-old_lp)
                advantage=rb-vals.squeeze()
                surr1=ratio*advantage; surr2=torch.clamp(ratio,1-self.clip,1+self.clip)*advantage
                policy_loss=-torch.mean(torch.min(surr1,surr2))
                value_loss=torch.mean((vals.squeeze()-rb)**2)
                loss=policy_loss+0.5*value_loss
                self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.clear_buffer()
    def clear_buffer(self):
        self.states=[]; self.actions=[]; self.rewards=[]; self.logps=[]; self.dones=[]
    def save(self,path): torch.save(self.net.state_dict(), path)
    def load(self,path): self.net.load_state_dict(torch.load(path))
