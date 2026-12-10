import random
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms as T

def transform(training=False):
    ops=[T.Resize((256,128))]
    if training: ops += [T.RandomHorizontalFlip(), T.ColorJitter(.15,.15,.15,.05)]
    return T.Compose(ops+[T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])

class Images(Dataset):
    def __init__(self, frame, training=False):
        self.frame=frame.reset_index(drop=True); self.tf=transform(training)
    def __len__(self): return len(self.frame)
    def __getitem__(self,i):
        r=self.frame.iloc[i]
        with Image.open(r.absolute_path) as im: x=self.tf(im.convert('RGB'))
        app= int(str(r.camera)=='C') if r.dataset=='PRCC' and str(r.camera) in ('A','B','C') else -1
        return x, int(r.get('label',-1)), app, i

class Balanced(Sampler):
    def __init__(self, frame, steps, seed=42):
        self.frame=frame.reset_index(drop=True); self.steps=steps; self.seed=seed
        self.groups={d:{p:list(g.index) for p,g in f.groupby('global_identity')} for d,f in self.frame.groupby('dataset')}
        self.sources=sorted(self.groups)
    def __len__(self): return self.steps
    def __iter__(self):
        rng=random.Random(self.seed)
        for step in range(self.steps):
            ds=self.sources if step%2==0 else [self.sources[(step//2)%4]]*4
            used=set(); batch=[]
            for d in ds:
                p=rng.choice([p for p in self.groups[d] if p not in used]); used.add(p)
                ix=self.groups[d][p]; a=rng.choice(ix)
                candidates=[b for b in ix if b!=a]
                cam=self.frame.at[a,'global_camera']
                cross=[b for b in candidates if self.frame.at[b,'global_camera']!=cam]
                if d=='PRCC':
                    cloth=[b for b in cross if (str(self.frame.at[b,'camera'])=='C') != (str(self.frame.at[a,'camera'])=='C')]
                else: cloth=[]
                batch.extend([a,rng.choice(cloth or cross or candidates)])
            yield batch
