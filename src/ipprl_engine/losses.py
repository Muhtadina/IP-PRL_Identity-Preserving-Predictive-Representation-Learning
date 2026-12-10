import torch
import torch.nn.functional as F

def sigreg(z, projections=128):
    # Sliced characteristic-function Gaussian discrepancy; numerical approximation.
    z=z.float(); dirs=F.normalize(torch.randn(z.shape[1],projections,device=z.device),dim=0)
    t=torch.linspace(0,5,17,device=z.device); u=(z@dirs).unsqueeze(-1)*t
    target=torch.exp(-t.square()/2)
    err=(u.cos().mean(0)-target).square()+u.sin().mean(0).square()
    return torch.trapezoid(err*target,t,dim=-1).mean()*z.shape[0]

def objective(out,y,app,kind,weights):
    z=F.normalize(out['z'].float(),dim=1); d=torch.cdist(z,z)
    same=y[:,None]==y[None,:]; pos=same & ~torch.eye(len(y),device=y.device,dtype=torch.bool)
    losses={'id':F.cross_entropy(out['logits'].float(),y),'triplet':F.relu(d.masked_fill(~pos,-1).max(1).values-d.masked_fill(same,10).min(1).values+.3).mean()}
    if kind in 'BCD':
        pair=pos.float().argmax(1); losses['pred']=(F.normalize(out['pred'].float(),dim=1)-z[pair].detach()).square().sum(1).mean()
    if kind in 'CD': losses['sigreg']=sigreg(out['z'])
    if kind=='D':
        a=out['app'].float(); ac=a-a.mean(0); zc=z-z.mean(0)
        losses['orth']=(zc.T@F.normalize(ac,dim=1)/len(y)).square().sum()
        valid=app>=0
        losses['app']=F.cross_entropy(out['app_logits'][valid].float(),app[valid]) if valid.any() else a.sum()*0
        losses['variance']=F.relu(.5-(a.var(0,unbiased=False)+1e-4).sqrt()).mean()
    return sum(weights[k]*v for k,v in losses.items()), losses
