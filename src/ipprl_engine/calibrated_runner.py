import json,time,random,os
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from .models import ReID
from .data import Images
from .calibrated_data import calibrated_loader
from .trainer import step,seed_all,profile

@torch.no_grad()
def validate(model,frame):
    model.eval(); zs=[]
    for x,*_ in DataLoader(Images(frame),batch_size=64,num_workers=0,pin_memory=True):
        with torch.autocast('cuda',dtype=torch.float16): zs.append(model.embed(x.cuda(non_blocking=True)).float().cpu())
    z=torch.nn.functional.normalize(torch.cat(zs),dim=1); results={}
    for source,g in frame.reset_index(drop=True).groupby('dataset'):
        v=z[torch.tensor(g.index.to_numpy(copy=True))]; ids=g.global_identity.to_numpy(); cams=g.global_camera.to_numpy(); ranks=[]; aps=[]
        orders=(v@v.T).argsort(dim=1,descending=True).numpy()
        for i,order in enumerate(orders):
            valid=~((ids==ids[i])&(cams==cams[i])); hits=ids[order[valid[order]]]==ids[i]; p=np.flatnonzero(hits)
            if len(p): ranks.append(p[0]+1); aps.append(np.mean(np.arange(1,len(p)+1)/(p+1)))
        if ranks: results[source]={**{f'rank{k}':float(np.mean(np.array(ranks)<=k)) for k in (1,5,10)},'map':float(np.mean(aps)),'queries':len(ranks)}
    assert len(results)==4
    return results

def save_atomic(obj,path):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); os.replace(tmp,path)

def run(kind,train,val,cfg,out,steps,manifest_hash,initial=None,chunk=500,val_interval=1550):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); seed_all(cfg['seed']); classes=train.label.nunique()
    latest=out/'latest.pt'; initial=Path(initial) if initial else None
    import hashlib
    initial_hash=hashlib.sha256(initial.read_bytes()).hexdigest() if initial else None
    signature={'kind':kind,'steps':steps,'chunk':chunk,'val_interval':val_interval,'config':cfg,'manifest_hash':manifest_hash,'initial_hash':initial_hash}
    model=ReID(kind,classes,pretrained=not latest.exists() and initial is None).cuda()
    if initial and not latest.exists():
        missing,unexpected=model.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True)['model'],strict=False)
        assert not unexpected and all(k.startswith(('predictor.','appearance.','app_classifier.')) for k in missing)
    frozen=(model.encoder.conv1,model.encoder.bn1,model.encoder.layer1,model.encoder.layer2) if cfg['freeze_early'] else ()
    for m in frozen: m.requires_grad_(False)
    opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=cfg['lr']); scaler=torch.amp.GradScaler('cuda')
    done=0; rows=[]; vals=[]; best=-1.; elapsed=0.; peak=0.; reserved=0.
    if latest.exists():
        p=torch.load(latest,map_location='cpu',weights_only=True); assert p['signature']==signature,'Configuration changed; use a new output folder.'
        model.load_state_dict(p['model']); opt.load_state_dict(p['optimizer']); scaler.load_state_dict(p['scaler']); done=p['step']; rows=p['rows']; vals=p['vals']; best=p['best']; elapsed=p['elapsed']; peak=p['peak']; reserved=p['reserved']; del p
    while done<steps:
        end=min(done+chunk,steps,((done//val_interval)+1)*val_interval) if val_interval else min(done+chunk,steps)
        seed=cfg['seed']+10000+done; seed_all(seed); model.train()
        for m in frozen: m.eval()
        torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        bar=tqdm(calibrated_loader(train,end-done,seed,cfg['batch_size']),total=end-done,desc=f'{kind} {done}/{steps}')
        for batch in bar:
            stats=step(model,batch,opt,scaler,cfg['weights']); done+=1; rows.append({'step':done,'lr':cfg['lr'],**stats}); bar.set_postfix(loss=f"{stats['total']:.3f}")
        torch.cuda.synchronize(); elapsed+=time.perf_counter()-start; peak=max(peak,torch.cuda.max_memory_allocated()/1e6); reserved=max(reserved,torch.cuda.max_memory_reserved()/1e6)
        improved=False
        if val_interval and (done%val_interval==0 or done==steps):
            scores=validate(model,val); macro={k:float(np.mean([v[k] for v in scores.values()])) for k in ('map','rank1','rank5','rank10')}; vals.extend([{'step':done,'dataset':d,**v} for d,v in scores.items()]+[{'step':done,'dataset':'macro',**macro}]); improved=macro['map']>best; best=max(best,macro['map']); print('Validation',done,macro,flush=True)
        payload={'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'signature':signature,'step':done,'rows':rows,'vals':vals,'best':best,'elapsed':elapsed,'peak':peak,'reserved':reserved,'kind':kind,'classes':classes}
        if improved: save_atomic({'model':model.state_dict(),'kind':kind,'classes':classes,'step':done,'signature':signature},out/'best.pt')
        save_atomic(payload,latest); pd.DataFrame(rows).to_csv(out/'training.csv',index=False); pd.DataFrame(vals).to_csv(out/'validation.csv',index=False); print('Saved',done,'optimization seconds',round(elapsed,1),flush=True)
    pd.DataFrame(rows).to_csv(out/'training.csv',index=False); pd.DataFrame(vals).to_csv(out/'validation.csv',index=False)
    save_atomic({'model':model.state_dict(),'kind':kind,'classes':classes,'step':done,'signature':signature},out/'final.pt')
    if val_interval: model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True)['model'])
    stats={**profile(model),'optimization_seconds':elapsed,'peak_gpu_mb':peak,'reserved_gpu_mb':reserved,'best_validation_map':best if val_interval else None,'steps':done,'checkpoint_mb':(out/'final.pt').stat().st_size/1e6}
    (out/'profile.json').write_text(json.dumps(stats,indent=2)); (out/'config.json').write_text(json.dumps(signature,indent=2)); return stats
