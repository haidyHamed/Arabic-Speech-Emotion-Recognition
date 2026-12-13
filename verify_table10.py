"""Generate Table 10 from saved LOSO predictions; no model training."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest
import sklearn
from sklearn.metrics import precision_recall_fscore_support


def analyse(dataset, results, external, bootstrap, seed):
    speaker = 'speaker' if dataset == 'EYASE' else 'participant_id'
    n,k,ns = (579,4,6) if dataset == 'EYASE' else (1432,5,67)
    paths = {'Proposed late fusion': results/dataset/'late_fusion'/'outer_predictions.csv',
             'Abd': external/dataset/'abd2026_adapted'/'outer_predictions.csv',
             'Alfarag': external/dataset/'alfarag2026'/'outer_predictions.csv'}
    frames = {}
    for name,path in paths.items():
        df = pd.read_csv(path,dtype={'utterance_id':str,speaker:str})
        cols=['utterance_id',speaker,'true_label','predicted_label']
        if not set(cols).issubset(df) or df[cols].isna().any().any() or df.utterance_id.duplicated().any():
            raise ValueError(f'{path}: missing fields, nulls or duplicate IDs')
        frames[name]=df[cols].set_index('utterance_id').sort_index()
    ref=frames['Proposed late fusion']; y=ref.true_label.to_numpy(); groups=ref[speaker].to_numpy().astype(str)
    unique=np.unique(groups)
    if len(y)!=n or len(unique)!=ns: raise ValueError(f'{dataset}: incorrect corpus size')
    indices=[np.flatnonzero(groups==g) for g in unique]
    rng=np.random.default_rng(seed)
    # Identical speaker draws for every model and paired comparison.
    draws=rng.integers(0,ns,size=(bootstrap,ns))
    correct={}; samples={}; scores=[]; comparisons=[]
    for name,df in frames.items():
        if not df.index.equals(ref.index) or not df[speaker].equals(ref[speaker]) or not np.array_equal(df.true_label,y):
            raise ValueError(f'{dataset}/{name}: unaligned IDs, speakers or truth')
        pred=df.predicted_label.to_numpy()
        if not np.isin(y,range(k)).all() or not np.isin(pred,range(k)).all(): raise ValueError('Invalid labels')
        correct[name]=pred==y
        counts=np.array([correct[name][ix].sum() for ix in indices]); sizes=np.array([len(ix) for ix in indices])
        samples[name]=counts[draws].sum(axis=1)/sizes[draws].sum(axis=1)
        lo,hi=np.percentile(samples[name],[2.5,97.5]); p,r,f,_=precision_recall_fscore_support(y,pred,labels=list(range(k)),average='macro',zero_division=0)
        _,_,w,_=precision_recall_fscore_support(y,pred,labels=list(range(k)),average='weighted',zero_division=0)
        scores.append(dict(dataset=dataset,model=name,n=n,correct=int(correct[name].sum()),accuracy=correct[name].mean(),ci_low=lo,ci_high=hi,macro_precision=p,macro_recall=r,macro_f1=f,weighted_f1=w))
    a=correct['Proposed late fusion']
    for name in ['Abd','Alfarag']:
        b=correct[name]; x=int((a & ~b).sum()); z=int((~a & b).sum()); raw=binomtest(x,x+z,.5).pvalue if x+z else 1.
        # Compute paired differences directly from integer speaker counts, as in original bootstrap.
        diff=np.array([int(a[ix].sum())-int(b[ix].sum()) for ix in indices]); lo,hi=np.percentile(diff[draws].sum(axis=1)/sizes[draws].sum(axis=1),[2.5,97.5])
        comparisons.append(dict(dataset=dataset,comparison='Proposed vs '+name,b=x,c=z,difference=(x-z)/n,ci_low=lo,ci_high=hi,mcnemar_exact_p=raw))
    order=np.argsort([r['mcnemar_exact_p'] for r in comparisons]); maximum=0.
    for rank,i in enumerate(order):
        row=comparisons[i]; maximum=max(maximum,min(1.,(2-rank)*row['mcnemar_exact_p'])); row['holm_adjusted_p']=maximum; row['significant']=maximum<.05
    meta=dict(dataset=dataset,n=n,speakers=ns,bootstrap_iterations=bootstrap,seed=seed,holm_family='Two proposed-versus-baseline comparisons per dataset',input_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()})
    return scores,comparisons,meta


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--results-root',required=True,type=Path); p.add_argument('--external-root',required=True,type=Path); p.add_argument('--output',required=True,type=Path); p.add_argument('--bootstrap',type=int,default=20000); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    if a.bootstrap<1: p.error('bootstrap must be positive')
    scores=[]; comparisons=[]; meta=[]
    for d in ['EYASE','YSED']:
        s,c,m=analyse(d,a.results_root,a.external_root,a.bootstrap,a.seed); scores+=s; comparisons+=c; meta.append(m)
    a.output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(scores).to_csv(a.output/'Table_10a_full_precision.csv',index=False); pd.DataFrame(comparisons).to_csv(a.output/'Table_10b_full_precision.csv',index=False)
    pct=lambda x:f'{100*x:.2f}'
    ci=lambda r:f'[{pct(r["ci_low"])}, {pct(r["ci_high"])}]'
    pv=lambda x:'<0.001' if x<.001 else f'{x:.6f}'
    sa=[{'Dataset':r['dataset'],'Model':r['model'],'Accuracy (%)':pct(r['accuracy']),'95% CI (%)':ci(r),**{label:pct(r[key]) for label,key in [('Macro-P (%)','macro_precision'),('Macro-R (%)','macro_recall'),('Macro-F1 (%)','macro_f1'),('Weighted-F1 (%)','weighted_f1')]}} for r in scores]
    sb=[{'Dataset':r['dataset'],'Comparison':r['comparison'],'A only correct (b)':r['b'],'B only correct (c)':r['c'],'Exact McNemar p-value':pv(r['mcnemar_exact_p']),'Holm-adjusted p-value':pv(r['holm_adjusted_p']),'Delta Accuracy (pp)':f'{100*r["difference"]:+.2f}','95% CI (pp)':ci(r),'Significant (alpha=0.05)':'Yes' if r['significant'] else 'No'} for r in comparisons]
    for name,rows in [('Table_10a',sa),('Table_10b',sb)]:
        df=pd.DataFrame(rows); df.to_csv(a.output/(name+'.csv'),index=False); print(df.to_string(index=False))
    (a.output/'Table_10_metadata.json').write_text(json.dumps(dict(datasets=meta,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,rng='numpy.random.default_rng',ci='95% percentile speaker-cluster bootstrap',caveat='Exact McNemar does not adjust for speaker clustering'),indent=2),encoding='utf8')

if __name__=='__main__': main()
