import numpy as np
import torch
@torch.no_grad()
def retrieval(emb, frame):
    # All valid cross-camera queries, within each source only.
    emb=torch.nn.functional.normalize(emb.float(),dim=1).cpu(); results={}
    for source,g in frame.reset_index(drop=True).groupby('dataset'):
        ix = g.index.to_numpy(copy=True); z=emb[ix]; ids=g.global_identity.to_numpy(); cams=g.global_camera.to_numpy(); ranks=[]; aps=[]
        for i in range(len(g)):
            valid=~((ids==ids[i]) & (cams==cams[i])); order=torch.argsort(z[i]@z.T,descending=True).numpy(); hits=(ids[order[valid[order]]]==ids[i]); p=np.flatnonzero(hits)
            if len(p): ranks.append(p[0]+1); aps.append(np.mean(np.arange(1,len(p)+1)/(p+1)))
        if ranks: results[source]={**{f'rank{k}':float(np.mean(np.array(ranks)<=k)) for k in (1,5,10)},'map':float(np.mean(aps)),'queries':len(ranks)}
    return results
