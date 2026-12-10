import random
from torch.utils.data import Sampler, DataLoader
from .data import Images
class CalibratedSampler(Sampler):
    def __init__(self,frame,steps,seed=42,batch_size=32):
        assert batch_size%8==0
        self.frame=frame.reset_index(drop=True); self.steps=steps; self.seed=seed; self.p=batch_size//2
        self.groups={d:{p:list(g.index) for p,g in f.groupby('global_identity') if len(g)>=2} for d,f in self.frame.groupby('dataset')}
        self.sources=sorted(self.groups); assert len(self.sources)==4
    def __len__(self): return self.steps
    def __iter__(self):
        rng=random.Random(self.seed)
        for s in range(self.steps):
            ds=self.sources if s%2==0 else [self.sources[(s//2)%4]]
            batch=[]
            for d in ds:
                for p in rng.sample(list(self.groups[d]),self.p//len(ds)):
                    ix=self.groups[d][p]; a=rng.choice(ix); f=self.frame
                    other=[i for i in ix if i!=a]; cross=[i for i in other if f.at[i,'global_camera']!=f.at[a,'global_camera']]
                    cloth=[i for i in cross if (str(f.at[i,'camera'])=='C')!=(str(f.at[a,'camera'])=='C')] if d=='PRCC' else []
                    batch.extend([a,rng.choice(cloth or cross or other)])
            yield batch
def calibrated_loader(frame,steps,seed,batch_size):
    return DataLoader(Images(frame,True),batch_sampler=CalibratedSampler(frame,steps,seed,batch_size),num_workers=0,pin_memory=True)
