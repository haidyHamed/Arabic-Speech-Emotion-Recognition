"""Post-processing only: paired comparisons on complete saved LOSO predictions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from statistical_analysis import read_predictions, exact_mcnemar, holm_adjust, cluster_bootstrap


def analyse(dataset, paths, output, bootstrap=20000, seed=42, primary='late_fusion'):
    speaker = 'speaker' if dataset == 'EYASE' else 'participant_id'
    n, k, ns = (579, 4, 6) if dataset == 'EYASE' else (1432, 5, 67)
    if bootstrap < 1:
        raise ValueError('bootstrap must be positive')
    frames = {name: read_predictions(path, speaker).set_index('utterance_id').sort_index() for name, path in paths.items()}
    ref = frames[primary]
    if len(ref) != n or ref[speaker].nunique() != ns:
        raise ValueError('Incomplete corpus or incorrect speaker count')
    y = ref.true_label.to_numpy()
    scores, comparisons = [], []
    for name, frame in frames.items():
        if not frame.index.equals(ref.index) or not frame[speaker].equals(ref[speaker]) or not np.array_equal(frame.true_label, y):
            raise ValueError(f'{name}: unaligned IDs, speakers or labels')
        pred = frame.predicted_label.to_numpy()
        if not np.isin(y, range(k)).all() or not np.isin(pred, range(k)).all():
            raise ValueError(f'{name}: invalid labels')
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=list(range(k)), average='macro', zero_division=0)
        scores.append(dict(model=name, n=n, accuracy=accuracy_score(y,pred), macro_precision=p, macro_recall=r, macro_f1=f))
        if name != primary:
            a, b = ref.predicted_label.to_numpy()==y, pred==y
            x, z, raw = exact_mcnemar(a,b)
            ci = cluster_bootstrap(a,b,ref[speaker],bootstrap,seed)
            comparisons.append(dict(comparison=f'{primary} vs {name}', primary_only_correct=x, other_only_correct=z, difference=a.mean()-b.mean(), ci_low=ci[0,2], ci_high=ci[1,2], mcnemar_exact_p=raw))
    table = pd.DataFrame(comparisons)
    table['holm_adjusted_p'] = holm_adjust(table.mcnemar_exact_p)
    table['holm_family'] = '; '.join(table.comparison)
    table['bootstrap_iterations'] = bootstrap
    table['seed'] = seed
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scores).to_csv(output/'metrics.csv',index=False)
    table.to_csv(output/'paired_comparisons.csv',index=False)

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['EYASE','YSED'],required=True)
    p.add_argument('--primary',required=True,help='Primary prediction CSV')
    p.add_argument('--primary-name',default='late_fusion')
    p.add_argument('--compare',action='append',nargs=2,required=True,metavar=('NAME','CSV'))
    p.add_argument('--output',required=True)
    p.add_argument('--bootstrap',type=int,default=20000)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); paths={a.primary_name:a.primary}
    for name,path in a.compare:
        if name in paths: p.error('Duplicate model name')
        paths[name]=path
    analyse(a.dataset,paths,a.output,a.bootstrap,a.seed,a.primary_name)
