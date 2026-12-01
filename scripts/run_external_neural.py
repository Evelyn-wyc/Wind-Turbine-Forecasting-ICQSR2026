"""Single-seed CPU comparisons, with chronological training-only validation.

Published neural architectures are independently reimplemented. Both historical
sequence methods output the full 288-step horizon, with lookback 96. All configured
inputs, preprocessing choices, validation results, model files and test predictions
are saved. Test labels are read only after forecasts have been saved.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from src.external_neural import (SCINetRevIN,TianTeacher,TianStudent,SharedMLP,SharedGRU,
                                 masked_mean,bounded_loss,time_frequency_loss)
from src.study.features import engineer_features,TIME_COL,TURBINE_COL,TARGET_COL,STATUS_COL
from src.competition_data import read_and_verify_test_truth

H,L = 288,96
EXECUTION_DEADLINE=float('inf')


class CheckpointYield(Exception):
    pass


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()


def save_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2))


def panel(frame,features,times,turbines):
    index=pd.MultiIndex.from_product([times,turbines],names=[TIME_COL,TURBINE_COL])
    a=features.copy()
    a.index=pd.MultiIndex.from_frame(frame[[TIME_COL,TURBINE_COL]])
    assert not a.index.duplicated().any()
    return a.reindex(index).to_numpy('float32').reshape(len(times),len(turbines),-1)


def rrelieff(x,y,seed=42):
    """Regression Relief with 80 reference points and 8 nearest neighbors."""
    rng=np.random.default_rng(seed)
    ids=rng.choice(len(x),min(80,len(x)),replace=False)
    low=np.min(x,0); span=np.maximum(np.max(x,0)-low,1e-6)
    z=(x-low)/span
    yr=(y-y.min())/max(float(np.ptp(y)),1e-6)
    nearest=NearestNeighbors(n_neighbors=9,n_jobs=1,algorithm='brute').fit(z)
    neighbors=nearest.kneighbors(z[ids],return_distance=False)[:,1:]
    rank=np.arange(1,9); w=np.exp(-(rank/4.)**2); w/=w.sum()
    dc=abs(yr[neighbors]-yr[ids,None])
    da=abs(z[neighbors]-z[ids,None,:])
    nc=float((dc*w).sum()); na=(da*w[None,:,None]).sum((0,1))
    nca=(da*dc[:,:,None]*w[None,:,None]).sum((0,1))
    return nca/max(nc,1e-6)-(na-nca)/max(len(ids)-nc,1e-6)


def prepare(farm,folder):
    cache=folder/'data.npz'
    if cache.exists():
        z=np.load(cache)
        return {k:z[k] for k in z.files},json.loads((folder/'data.json').read_text())
    raw=ROOT/'data/raw/competition'
    tr=pd.read_csv(raw/f'{farm}_train.csv',parse_dates=[TIME_COL])
    te=pd.read_csv(raw/f'{farm}_test.csv',parse_dates=[TIME_COL])
    tr=tr.sort_values([TIME_COL,TURBINE_COL]).reset_index(drop=True)
    turbines=sorted(tr[TURBINE_COL].unique().tolist())
    times=pd.date_range(tr[TIME_COL].min(),te[TIME_COL].min()-pd.Timedelta(minutes=10),freq='10min')
    test_times=pd.DatetimeIndex(sorted(te[TIME_COL].unique()))
    assert len(test_times)==H and (test_times.to_series().diff().dropna()==pd.Timedelta(minutes=10)).all()
    cut=len(times)-H
    fit=tr[TIME_COL]<times[cut]
    shared=[c for c in te if c not in [TIME_COL,TURBINE_COL,TARGET_COL]]
    sx,names=engineer_features(tr,shared)
    st,_=engineer_features(te,shared,expected_cols=names)
    for c in [TURBINE_COL,STATUS_COL]:
        for k,v in enumerate(sorted(tr[c].unique())):
            sx[f'{c}_{k}']=(tr[c].to_numpy()==v).astype('float32')
            st[f'{c}_{k}']=(te[c].to_numpy()==v).astype('float32')
    mu=sx.loc[fit].mean().to_numpy('float32'); sd=np.maximum(sx.loc[fit].std().to_numpy('float32'),1e-4)
    sx=(sx-mu)/sd; st=(st-mu)/sd
    x=np.nan_to_num(panel(tr,sx,times,turbines))
    xt=np.nan_to_num(panel(te,st,test_times,turbines))
    y=panel(tr,tr[[TARGET_COL]],times,turbines)[...,0]
    mask=np.isfinite(y)
    scale=float(np.nanmax(abs(y[:cut])))
    y=np.nan_to_num(y)/scale
    # Historical SCINet predictors are selected by positive train-only correlation >= .7.
    numeric=[c for c in tr if c not in [TIME_COL,TURBINE_COL,TARGET_COL]]
    rx=tr[numeric].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    med=rx.loc[fit].median().fillna(0)
    rx=rx.fillna(med)
    corr=rx.loc[fit].corrwith(tr.loc[fit,TARGET_COL])
    selected=corr.index[corr>=.7].tolist()
    hx=rx[selected].copy(); hx[TARGET_COL]=tr[TARGET_COL]/scale
    hm=hx.loc[fit].mean(); hs=hx.loc[fit].std().clip(lower=1e-4)
    # Keep power in the same units as the output for reversible instance normalization.
    hm[TARGET_COL]=0; hs[TARGET_COL]=1
    hp=np.nan_to_num(panel(tr,(hx-hm)/hs,times,turbines))
    # The Tian teacher uses rich historical predictors; the deployed student uses power alone.
    print(f'PREPROCESS {farm} IsolationForest and regression Relief',flush=True)
    iso=IsolationForest(n_estimators=100,random_state=42,n_jobs=2)
    iso.fit(rx.loc[fit].to_numpy('float32'))
    outlier=iso.predict(rx.to_numpy('float32'))<0
    cleaned=rx.copy()
    cleaned.loc[outlier,:]=np.nan
    # Interpolation is confined to each turbine in the training archive.
    for partition in [fit,~fit]:
        cleaned.loc[partition]=cleaned.loc[partition].groupby(tr.loc[partition,TURBINE_COL],sort=False).transform(
            lambda a:a.interpolate(limit_direction='both')).fillna(med)
    weights=rrelieff(cleaned.loc[fit].to_numpy('float32'),tr.loc[fit,TARGET_COL].to_numpy('float32'))
    tian_cols=[c for c,w in zip(numeric,weights) if w>=0]
    # Historical power is retained in the teacher as well as in the univariate student.
    tx=cleaned[tian_cols].copy(); tx[TARGET_COL]=tr[TARGET_COL]/scale
    tm=tx.loc[fit].mean(); ts=tx.loc[fit].std().clip(lower=1e-4)
    tp=np.nan_to_num(panel(tr,(tx-tm)/ts,times,turbines))
    status=panel(te,te[[STATUS_COL]],test_times,turbines)[...,0]
    # Row order is kept explicitly for scoring against the challenge workbooks.
    ti=test_times.get_indexer(te[TIME_COL]); ni=pd.Index(turbines).get_indexer(te[TURBINE_COL])
    a=dict(x=x,xt=xt,y=y,mask=mask.astype('float32'),hp=hp,tp=tp,status=status,
           test_t=ti,test_n=ni)
    np.savez_compressed(cache,**a)
    meta=dict(farm=farm,cut=cut,lookback=L,horizon=H,scale_kw=scale,turbines=turbines,
        shared_features=list(sx.columns),gong_features=selected+[TARGET_COL],
        tian_features=tian_cols+[TARGET_COL],relief_weights=dict(zip(numeric,map(float,weights))),
        isolation_forest_outliers=int(outlier.sum()),
        tian_preprocessing='IsolationForest(100); per-turbine interpolation; regression Relief M=80 K=8 threshold=0',
        training_rows=len(tr),validation_start=str(times[cut]),validation_end=str(times[-1]),
        input_sha256={p.name:sha(p) for p in [raw/f'{farm}_train.csv',raw/f'{farm}_test.csv']},
        scalers=dict(shared_mean=mu.tolist(),shared_sd=sd.tolist(),gong_mean=hm.tolist(),gong_sd=hs.tolist(),
                     tian_mean=tm.tolist(),tian_sd=ts.tolist()))
    save_json(folder/'data.json',meta)
    return a,meta


def fill_history(a):
    # Forward fill only historical inputs. Missing target records remain masked in every loss.
    missing=~a['mask'].astype(bool)
    for key in ['x','hp','tp']:
        z=a[key].copy(); z[missing]=np.nan
        shape=z.shape
        a[key]=pd.DataFrame(z.reshape(shape[0],-1)).ffill().fillna(0).to_numpy('float32').reshape(shape)
    z=a['y'].copy(); z[missing]=np.nan
    a['y_history']=pd.DataFrame(z).ffill().fillna(0).to_numpy('float32')
    return a


class Windows(Dataset):
    def __init__(self,a,kind,validation=False):
        self.a=a; self.kind=kind
        t,n=a['y'].shape; cut=t-H
        starts=[cut] if validation else list(range(L,cut-H+1,H))
        self.index=[]
        for o in starts:
            for j in range(n):
                if a['mask'][o:o+H,j].mean()>=.5 and a['mask'][o-L:o,j].mean()>=.5:
                    self.index.append((o,j))

    def __len__(self): return len(self.index)

    def __getitem__(self,i):
        o,j=self.index[i]; a=self.a
        if self.kind=='gong': z=a['hp'][o-L:o,j]
        elif self.kind=='tian': z=a['tp'][o-L:o,j]
        else: z=a['x'][o:o+H,j]
        return (torch.from_numpy(z.copy()),torch.from_numpy(a['y_history'][o-L:o,j,None].copy()),
                torch.from_numpy(a['y'][o:o+H,j].copy()),torch.from_numpy(a['mask'][o:o+H,j].copy()))


def validation(model,loader,power_only=False):
    model.eval(); se=0.; n=0.
    with torch.no_grad():
        for x,p,y,m in loader:
            out=model(p if power_only else x)
            se+=float(((out-y).square()*m).sum()); n+=float(m.sum())
    return (se/n)**.5


def train_model(model,train,val,folder,name,epochs,batch,kind,teacher=None,power_only=False):
    folder.mkdir(exist_ok=True)
    best_path=folder/'model.pt'
    if (folder/'fit_complete.json').exists():
        model.load_state_dict(torch.load(best_path,weights_only=True))
        if (folder/'training_state.pt').exists():
            state=torch.load(folder/'training_state.pt',weights_only=False)
            torch.set_rng_state(state['torch_rng'])
        return model
    if time.monotonic()>=EXECUTION_DEADLINE: raise CheckpointYield(name)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4) if kind.startswith('tian') else torch.optim.Adam(model.parameters(),lr=1e-4 if kind.startswith('gong') else 1e-3)
    generator=torch.Generator().manual_seed(42)
    loader=DataLoader(train,batch_size=batch,shuffle=True,num_workers=0,generator=generator)
    vl=DataLoader(val,batch_size=batch,num_workers=0)
    best=float('inf'); stale=0; history=[]; completed_epoch=0; previous_seconds=0.;best_epoch=0
    if (folder/'training_state.pt').exists():
        state=torch.load(folder/'training_state.pt',weights_only=False)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng']);generator.set_state(state['shuffle_rng'])
        best=state['best'];stale=state['stale'];history=state['history'];completed_epoch=state['epoch']
        previous_seconds=state['fit_seconds'];best_epoch=state['best_epoch']
    began=time.monotonic()
    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters(): p.requires_grad_(False)
    epoch=completed_epoch
    for epoch in ([] if stale>=5 else range(completed_epoch+1,epochs+1)):
        model.train(); loss_sum=0.; batches=0
        for x,p,y,m in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction=model(p if power_only else x)
            if teacher is not None:
                with torch.no_grad(): target=teacher(x)
                loss=bounded_loss(prediction,target,y,m) if kind=='gong_student' else time_frequency_loss(prediction,target,y,m)
            else:
                loss=masked_mean(abs(prediction-y),m) if kind=='tian_teacher' else masked_mean((prediction-y).square(),m)
            if not torch.isfinite(loss): raise FloatingPointError(f'{name} nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
            optimizer.step(); loss_sum+=float(loss.detach()); batches+=1
        rmse=validation(model,vl,power_only)
        history.append(dict(epoch=epoch,training_loss=loss_sum/max(batches,1),validation_rmse_normalized=rmse,
                            seconds=previous_seconds+time.monotonic()-began))
        pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        if rmse<best-1e-6:
            best=rmse; stale=0;best_epoch=epoch;torch.save(model.state_dict(),best_path)
        else: stale+=1
        state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),
            shuffle_rng=generator.get_state(),best=best,best_epoch=best_epoch,stale=stale,
            history=history,epoch=epoch,fit_seconds=previous_seconds+time.monotonic()-began)
        temporary=folder/'training_state.tmp'
        torch.save(state,temporary);temporary.replace(folder/'training_state.pt')
        print(f'EPOCH {name} {epoch}/{epochs} loss={history[-1]["training_loss"]:.6f} val={rmse:.6f} seconds={state["fit_seconds"]:.1f}',flush=True)
        if stale>=5: break
        if epoch<epochs and time.monotonic()>=EXECUTION_DEADLINE: raise CheckpointYield(name)
    save_json(folder/'fit_complete.json',dict(name=name,epochs_run=epoch,best_epoch=best_epoch,
        validation_rmse_normalized=best,fit_seconds=previous_seconds+time.monotonic()-began,parameters=sum(p.numel() for p in model.parameters()),
        training_windows=len(train),validation_windows=len(val),batch_size=batch,learning_rate=optimizer.param_groups[0]['lr'],
        optimizer=type(optimizer).__name__,patience=5))
    model.load_state_dict(torch.load(best_path,weights_only=True))
    return model


def evaluate(model,a,meta,kind,power_only=False):
    if power_only: z=a['y_history'][-L:,:,None].transpose(1,0,2)
    elif kind=='gong': z=a['hp'][-L:].transpose(1,0,2)
    elif kind=='tian': z=a['tp'][-L:].transpose(1,0,2)
    else: z=a['xt'].transpose(1,0,2)
    x=torch.from_numpy(z.copy()); model.eval()
    with torch.inference_mode():
        model(x)
        start=time.monotonic(); prediction=model(x).numpy().T*meta['scale_kw']; seconds=time.monotonic()-start
    prediction[a['status']!=8]=0.
    return prediction[a['test_t'],a['test_n']],seconds


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='outputs/external_benchmarks_cpu_20261115/neural')
    p.add_argument('--farms',nargs='+',default=['WF1','WF2'])
    p.add_argument('--methods',nargs='+',default=['shared_mlp','shared_gru'])
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--time-budget-seconds',type=float,default=0.,help='Yield after a completed epoch; resume with identical arguments')
    args=p.parse_args()
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    out=ROOT/args.out; out.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),ROOT/'src/external_neural.py']
    protocol=dict(seed=42,device='cpu',threads=args.threads,torch=torch.__version__,horizon=H,lookback=L,
        source_sha256={p.name:sha(p) for p in sources},validation='final 288 training timestamps; no overlapping fitting targets',
        gong='five-level teacher, one-level student, RevIN, positive correlation >=.7, bounded regression margin0 coefficient1',
        tian='128-unit four-branch gated teacher; 16-unit univariate student; weights .7/.2/.1; unnormalized rFFT across horizon',
        adaptations='per-farm pooled turbine training; 288-step direct output; training-only regression Relief; common supplied-status gate',
        missing='forward-filled historical inputs; masked power losses; windows retain at least 50% observed history and targets',
        selection='validation RMSE early stopping patience5, seed42 once; no test-based parameter search')
    protocol['checkpointing']='model, Adam state, epoch, validation history, dropout RNG, shuffle RNG; saved every epoch'
    protocol['execution_time_budget_seconds']=args.time_budget_seconds
    if (out/'protocol.json').exists():
        previous=json.loads((out/'protocol.json').read_text())
        if previous!=protocol:
            assert not list(out.glob('**/fit_complete.json')), 'Completed fits require their original source'
            save_json(out/'protocol_before_fitting.json',previous)
    save_json(out/'protocol.json',protocol)
    for source in sources: (out/source.name).write_bytes(source.read_bytes())
    results=[]
    for farm in args.farms:
        f=out/farm; f.mkdir(exist_ok=True)
        a,meta=prepare(farm,f)
        a=fill_history(a)
        global EXECUTION_DEADLINE
        EXECUTION_DEADLINE=time.monotonic()+args.time_budget_seconds if args.time_budget_seconds>0 else float('inf')
        for method in args.methods:
            kind=method if method in ['gong','tian'] else 'shared'
            tr=Windows(a,kind); va=Windows(a,kind,True)
            assert len(tr)>0 and len(va)>0
            torch.manual_seed(42); np.random.seed(42)
            print(f'START {farm} {method} train_windows={len(tr)} validation={len(va)}',flush=True)
            if method=='gong':
                teacher=train_model(SCINetRevIN(a['hp'].shape[-1],5),tr,va,f/'gong_teacher',f'{farm}_gong_teacher',100,32,'gong_teacher')
                model=train_model(SCINetRevIN(a['hp'].shape[-1],1),tr,va,f/'gong_student',f'{farm}_gong_student',100,32,'gong_student',teacher)
                model_name='gong_scinetevin'; model_folder=f/'gong_student'
            elif method=='tian':
                teacher=train_model(TianTeacher(a['tp'].shape[-1]),tr,va,f/'tian_teacher',f'{farm}_tian_teacher',200,128,'tian_teacher')
                model=train_model(TianStudent(),tr,va,f/'tian_student',f'{farm}_tian_student',1000,128,'tian_student',teacher,True)
                model_name='tian_time_frequency'; model_folder=f/'tian_student'
            else:
                model=SharedMLP(a['x'].shape[-1]) if method=='shared_mlp' else SharedGRU(a['x'].shape[-1])
                model_folder=f/method
                model=train_model(model,tr,va,model_folder,f'{farm}_{method}',100,128,method)
                model_name=method
            pred,seconds=evaluate(model,a,meta,kind,method=='tian')
            np.save(model_folder/'prediction.npy',pred)
            raw=ROOT/'data/raw/competition'
            test=pd.read_csv(raw/f'{farm}_test.csv',parse_dates=[TIME_COL])
            truth=read_and_verify_test_truth(raw/f'ICQSR2026_{farm}_test.xlsx',test)
            err=pred-truth
            fit=json.loads((model_folder/'fit_complete.json').read_text())
            result=dict(farm=farm,method=model_name,seed=42,rows=len(pred),rmse_kw=float(np.sqrt(np.mean(err**2))),
                mae_kw=float(abs(err).mean()),bias_kw=float(err.mean()),predict_seconds=seconds,
                parameters=fit['parameters'],fit_seconds=fit['fit_seconds'],best_epoch=fit['best_epoch'],
                model_bytes=(model_folder/'model.pt').stat().st_size,prediction_sha256=sha(model_folder/'prediction.npy'))
            save_json(model_folder/'result.json',result); results.append(result)
            pd.DataFrame(results).to_csv(out/'metrics.csv',index=False)
            print(f'RESULT {result}',flush=True)
            del model
            if method in ['gong','tian']: del teacher
    for method in sorted(set(r['method'] for r in results)):
        cells=[r for r in results if r['method']==method]; n=sum(r['rows'] for r in cells)
        if len(cells)!=2: continue
        results.append(dict(farm='pooled',method=method,seed=42,rows=n,
            rmse_kw=float(np.sqrt(sum(r['rows']*r['rmse_kw']**2 for r in cells)/n)),
            mae_kw=sum(r['rows']*r['mae_kw'] for r in cells)/n,
            fit_seconds=sum(r['fit_seconds'] for r in cells),predict_seconds=sum(r['predict_seconds'] for r in cells),
            parameters=sum(r['parameters'] for r in cells),model_bytes=sum(r['model_bytes'] for r in cells)))
    pd.DataFrame(results).to_csv(out/'metrics.csv',index=False)
    save_json(out/'complete.json',dict(success=True,fits=len(args.farms)*len(args.methods)))


if __name__=='__main__':
    try: main()
    except CheckpointYield as exc:
        print(f'CHECKPOINTED {exc}; resume with the same command',flush=True)
        sys.exit(75)
