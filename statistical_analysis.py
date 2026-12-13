"""Paired, speaker-aware statistical evidence from complete outer-LOSO predictions.
Does not fit models; never substitutes missing experiments with synthetic results.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest


def holm_adjust(p):
    p=np.asarray(p,dtype=float)
    order=np.argsort(p); out=np.empty(len(p)); maximum=0.
    for rank,idx in enumerate(order):
        maximum=max(maximum,min(1.,(len(p)-rank)*p[idx])); out[idx]=maximum
    return out


def exact_mcnemar(a_correct,b_correct):
    a=np.asarray(a_correct,dtype=bool); b=np.asarray(b_correct,dtype=bool)
    a_only=int(np.sum(a & ~b)); b_only=int(np.sum(~a & b))
    n=a_only+b_only
    return a_only,b_only,1. if not n else float(binomtest(min(a_only,b_only),n,0.5).pvalue)


def cluster_bootstrap(a_correct,b_correct,speakers,n_boot=5000,seed=42):
    a=np.asarray(a_correct,dtype=float); b=np.asarray(b_correct,dtype=float)
    groups=np.asarray(speakers).astype(str)
    unique=np.unique(groups)
    if len(unique)<2: raise ValueError('Cluster CI requires at least two speakers')
    indices=[np.flatnonzero(groups==g) for g in unique]
    rng=np.random.default_rng(seed)
    vals=np.empty((n_boot,3),dtype=float)
    for j in range(n_boot):
        sample=np.concatenate([indices[k] for k in rng.integers(0,len(indices),len(indices))])
        vals[j]=[a[sample].mean(),b[sample].mean(),(a[sample]-b[sample]).mean()]
    return np.percentile(vals,[2.5,97.5],axis=0)


def read_predictions(path, speaker):
    d=pd.read_csv(path,dtype={'utterance_id':str,speaker:str})
    required={'utterance_id',speaker,'true_label','predicted_label'}
    if not required.issubset(d.columns): raise ValueError(f'{path}: missing {required-set(d.columns)}')
    if d.utterance_id.isna().any() or d.utterance_id.duplicated().any(): raise ValueError(f'{path}: invalid/duplicate utterance_id')
    if d[speaker].isna().any(): raise ValueError(f'{path}: missing speaker')
    return d[['utterance_id',speaker,'true_label','predicted_label']].copy()


def manuscript_tables(dataset, frames, variants, y, groups, report, n_boot, seed):
    """Separate Holm family: all ten comparisons of the five principal models."""
    names = ['late_fusion', 'audio_only', 'spectrogram_only', 'early_fusion', 'text_only']
    if not all(name in frames for name in names):
        print('Skipping manuscript table: all five principal models are required.')
        return
    pairs = [(0,1),(0,4),(0,2),(0,3),(1,4),(1,2),(1,3),(2,4),(2,3),(3,4)]
    labels = ['Late', 'Audio', 'Spectrogram', 'Early', 'Text']
    rows = []
    for i,j in pairs:
        a,b = variants[names[i]] == y, variants[names[j]] == y
        bc,cc,p = exact_mcnemar(a,b)
        ci = cluster_bootstrap(a,b,groups,n_boot,seed)
        rows.append(dict(comparison=f'{labels[i]} vs. {labels[j]}', n=len(y),
                         a_only_correct=bc,b_only_correct=cc,mcnemar_exact_p=p,
                         difference_pp=100*(bc-cc)/len(y),
                         ci_low_pp=100*ci[0,2],ci_high_pp=100*ci[1,2]))
    df = pd.DataFrame(rows)
    df['holm_adjusted_p'] = holm_adjust(df.mcnemar_exact_p)
    df['significant'] = df.holm_adjusted_p < 0.05
    stem = 'Table_8_EYASE' if dataset == 'EYASE' else 'Table_9_YSED'
    df.to_csv(report/f'{stem}_full_precision.csv',index=False)
    def fmt(p): return '<0.001' if p < .001 else f'{p:.6f}'
    display = pd.DataFrame({
        'Comparison':df.comparison, 'A only correct (b)':df.a_only_correct,
        'B only correct (c)':df.b_only_correct,
        'Exact McNemar p-value':df.mcnemar_exact_p.map(fmt),
        'Holm-adjusted p-value':df.holm_adjusted_p.map(fmt),
        'Delta Accuracy (pp)':df.difference_pp.map(lambda x:f'{x:+.2f}'),
        '95% CI (pp)':[f'[{lo:.2f}, {hi:.2f}]' for lo,hi in zip(df.ci_low_pp,df.ci_high_pp)],
        'Significant (alpha=0.05)':df.significant.map({True:'Yes',False:'No'})})
    display.to_csv(report/f'{stem}.csv',index=False)
    (report/f'{stem}_metadata.json').write_text(json.dumps(dict(
        dataset=dataset,n=len(y),n_speakers=len(np.unique(groups)),
        bootstrap_iterations=n_boot,bootstrap_seed=seed,
        bootstrap_rng='numpy.random.default_rng',numpy_version=np.__version__,
        holm_family='All ten principal-model pairwise comparisons within dataset',
        alpha=0.05,ci_method='Paired speaker-cluster percentile bootstrap',
        caveat='Exact McNemar does not adjust for speaker clustering'),indent=2),encoding='utf8')
    print(display.to_string(index=False))


def analyse(dataset, output_root, n_boot=5000, seed=42, require_all=True):
    base=Path(output_root)/dataset; speaker='speaker' if dataset=='EYASE' else 'participant_id'
    names=['late_fusion','audio_only','text_only','spectrogram_only','early_fusion']
    available={name:base/name/'outer_predictions.csv' for name in names if (base/name/'outer_predictions.csv').exists()}
    if 'late_fusion' not in available: raise FileNotFoundError('Complete late_fusion outer_predictions.csv required')
    if require_all and len(available)!=5: raise FileNotFoundError(f'Missing model predictions: {sorted(set(names)-set(available))}')
    frames={name:read_predictions(path,speaker) for name,path in available.items()}
    main=frames['late_fusion'].sort_values('utterance_id').reset_index(drop=True)
    expected=579 if dataset=='EYASE' else 1432
    if len(main)!=expected: raise ValueError(f'Incomplete late_fusion: {len(main)} / {expected}')
    base_ids=set(main.utterance_id)
    for name,frame in frames.items():
        if len(frame)!=expected or set(frame.utterance_id)!=base_ids: raise ValueError(f'{name}: missing/extra utterance IDs; no unpaired comparisons permitted')
        aligned=main[['utterance_id',speaker,'true_label']].merge(frame,on='utterance_id',suffixes=('_base','_other'),validate='one_to_one')
        if not (aligned[speaker+'_base'].astype(str)==aligned[speaker+'_other'].astype(str)).all() or not (aligned.true_label_base==aligned.true_label_other).all():
            raise ValueError(f'{name}: speaker/ground-truth mismatch')
    variants={'late_fusion':main.predicted_label.to_numpy()}
    for name,frame in frames.items():
        if name!='late_fusion': variants[name]=main[['utterance_id']].merge(frame[['utterance_id','predicted_label']],on='utterance_id',validate='one_to_one').predicted_label.to_numpy()
    cmp_path=base/'late_fusion'/'fusion_comparisons.csv'
    if cmp_path.exists():
        cmp=pd.read_csv(cmp_path,dtype={'utterance_id':str,speaker:str})
        if cmp.duplicated(['utterance_id','variant']).any(): raise ValueError('Duplicate fusion comparisons')
        for variant,grp in cmp.groupby('variant'):
            if len(grp)!=expected or set(grp.utterance_id)!=base_ids: raise ValueError(f'Incomplete fusion variant {variant}')
            check=main[['utterance_id',speaker,'true_label']].merge(grp,on='utterance_id',suffixes=('_base','_other'),validate='one_to_one')
            if not (check.true_label_base==check.true_label_other).all() or not (check[speaker+'_base'].astype(str)==check[speaker+'_other'].astype(str)).all():
                raise ValueError(f'{variant}: inconsistent truth or speaker')
            variants[variant]=main[['utterance_id']].merge(grp[['utterance_id','predicted_label']],on='utterance_id',validate='one_to_one').predicted_label.to_numpy()
        if not np.array_equal(variants['late_fusion'],variants['optimized_three_stream']):
            raise ValueError('Optimized fusion predictions do not match late_fusion')
    y=main.true_label.to_numpy(); groups=main[speaker].to_numpy()
    report=base/'reviewer_statistics'; report.mkdir(parents=True,exist_ok=True)
    manuscript_tables(dataset, frames, variants, y, groups, report, n_boot, seed)
    scores=[]
    for name,pred in variants.items():
        correct=(pred==y).astype(float)
        lo,hi=np.percentile([correct[np.concatenate([np.flatnonzero(groups==g) for g in np.random.default_rng(seed+j).choice(np.unique(groups),size=len(np.unique(groups)),replace=True)])].mean() for j in range(n_boot)],[2.5,97.5])
        scores.append({'model':name,'n':len(y),'correct':int(correct.sum()),'accuracy':float(correct.mean()),'cluster_bootstrap_ci_low':float(lo),'cluster_bootstrap_ci_high':float(hi)})
    pd.DataFrame(scores).to_csv(report/'model_accuracy_95ci.csv',index=False)
    comparisons=[]
    primary=variants['late_fusion']==y
    for name,pred in variants.items():
        if name in ('late_fusion','optimized_three_stream'): continue
        other=pred==y; b,c,p=exact_mcnemar(primary,other)
        ci=cluster_bootstrap(primary,other,groups,n_boot,seed)
        comparisons.append({'comparison':'late_fusion vs '+name,'n':len(y),'late_accuracy':float(primary.mean()),'other_accuracy':float(other.mean()),'difference':float(primary.mean()-other.mean()),'difference_ci_low':float(ci[0,2]),'difference_ci_high':float(ci[1,2]),'late_only_correct':b,'other_only_correct':c,'discordant':b+c,'mcnemar_exact_p':p})
    table=pd.DataFrame(comparisons)
    if len(table):
        table['holm_adjusted_p']=holm_adjust(table.mcnemar_exact_p.to_numpy())
        table['holm_family']='All late-fusion comparisons in this table'
    table.to_csv(report/'paired_mcnemar_holm_cluster_ci.csv',index=False)
    (report/'statistics_metadata.json').write_text(json.dumps({'dataset':dataset,'n':expected,'n_speakers':int(len(np.unique(groups))),'bootstrap_iterations':n_boot,'bootstrap_seed':seed,'bootstrap_method':'resample held-out speakers with replacement; concatenate all utterances for sampled speakers; percentile 95%','mcnemar':'two-sided exact binomial on discordant predictions','holm_family':'all late-fusion pairwise comparisons within dataset','caveat':'speaker cluster CI quantifies uncertainty over speakers; McNemar assumes paired utterance outcomes and does not itself adjust for speaker clustering'},indent=2),encoding='utf8')
    return report


def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['EYASE','YSED','both'],required=True); p.add_argument('--output-root',required=True); p.add_argument('--bootstrap',type=int,default=5000); p.add_argument('--seed',type=int,default=42); p.add_argument('--allow-partial-models',action='store_true'); a=p.parse_args()
    if a.bootstrap < 1: p.error('--bootstrap must be positive')
    for dataset in (['EYASE','YSED'] if a.dataset=='both' else [a.dataset]):
        print('Saved statistical evidence:',analyse(dataset,a.output_root,a.bootstrap,a.seed,not a.allow_partial_models))
if __name__=='__main__':main()
