import time,json,random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from .data import Images,Balanced
from .models import ReID
from .losses import objective
from .metrics import retrieval

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def loader(frame,steps,seed): return DataLoader(Images(frame,True),batch_sampler=Balanced(frame,steps,seed),num_workers=0,pin_memory=True)

def step(model,batch,opt,scaler,weights):
    x,y,a,_=[v.cuda(non_blocking=True) for v in batch]; opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.float16): out=model(x)
    loss,parts=objective(out,y,a,model.kind,weights)
    if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    return {'total':loss.item(),'accuracy':(out['logits'].argmax(1)==y).float().mean().item(),**{k:v.item() for k,v in parts.items()},**{'weighted_'+k:weights[k]*v.item() for k,v in parts.items()}}

@torch.no_grad()
def validate(model,frame):
    model.eval(); zs=[]
    for x,*_ in DataLoader(Images(frame),batch_size=32,num_workers=0):
        with torch.autocast('cuda',dtype=torch.float16): zs.append(model.embed(x.cuda()).float().cpu())
    return retrieval(torch.cat(zs),frame)

def profile(model):
    model.eval(); x=torch.randn(8,3,256,128,device='cuda')
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        for _ in range(3): model.embed(x)
        torch.cuda.synchronize(); start=time.perf_counter()
        for _ in range(10): model.embed(x)
        torch.cuda.synchronize(); sec=time.perf_counter()-start
    p=sum(v.numel() for v in model.parameters()); inf=sum(v.numel() for m in (model.encoder,model.identity) for v in m.parameters())
    return {'parameters':p,'trainable_parameters':sum(v.numel() for v in model.parameters() if v.requires_grad),'fp32_mb':p*4/1e6,'inference_fp32_mb':inf*4/1e6,'batch8_ms':sec*100,'images_per_second':80/sec}

def train_model(kind,train,val,config,output,initial=None):
    seed_all(config['seed']); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    model=ReID(kind,train.label.nunique(),pretrained=initial is None).cuda()
    if initial:
        state=torch.load(initial,map_location='cpu',weights_only=True)['model']; missing,unexpected=model.load_state_dict(state,strict=False)
        assert not unexpected and all(k.startswith(('predictor.','appearance.','app_classifier.')) for k in missing)
    if config.get('freeze_early'):
        for m in (model.encoder.conv1,model.encoder.bn1,model.encoder.layer1,model.encoder.layer2): m.requires_grad_(False)
    opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=config['lr']); scaler=torch.amp.GradScaler('cuda'); rows=[]; best=-1; start=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    for epoch in range(config['epochs']):
        model.train()
        if config.get('freeze_early'):
            for m in (model.encoder.bn1,model.encoder.layer1,model.encoder.layer2): m.eval()
        for batch in loader(train,config['steps_per_epoch'],config['seed']+epoch):
            rows.append({'epoch':epoch+1,'step':len(rows)+1,'lr':opt.param_groups[0]['lr'],**step(model,batch,opt,scaler,config['weights'])})
        scores=validate(model,val); score=float(np.mean([v['map'] for v in scores.values()])); payload={'model':model.state_dict(),'kind':kind,'classes':train.label.nunique(),'epoch':epoch+1,'optimizer':opt.state_dict(),'scaler':scaler.state_dict()}
        torch.save(payload,output/'latest.pt')
        if score>best: best=score; torch.save(payload,output/'best.pt')
        pd.DataFrame(rows).to_csv(output/'training.csv',index=False)
        (output/f'validation_{epoch+1}.json').write_text(json.dumps(scores,indent=2)); print(epoch+1,score,flush=True)
    model.load_state_dict(torch.load(output/'best.pt',weights_only=True)['model']); stats={**profile(model),'training_seconds':time.perf_counter()-start,'peak_gpu_mb':torch.cuda.max_memory_allocated()/1e6,'checkpoint_mb':(output/'best.pt').stat().st_size/1e6,'best_validation_map':best}
    (output/'profile.json').write_text(json.dumps(stats,indent=2)); (output/'config.json').write_text(json.dumps(config,indent=2))
    from .visualization import curves
    curves(output); return model
