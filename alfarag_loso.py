"""Alfarag (2026) reimplementation baseline; fixed training settings, no test-driven selection."""
import argparse, hashlib, json, random
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from strict_loso import load_data, split, LABELS

SR=16000

def features(y):
    import librosa as l
    y=l.effects.preemphasis(y)
    x=l.feature.mfcc(y=y,sr=SR,n_mfcc=13,n_fft=512,win_length=400,hop_length=160,n_mels=40)
    x=l.util.fix_length(x,size=161,axis=1).astype('float32')
    assert x.shape==(13,161) and np.isfinite(x).all()
    return x[...,None]

def model(tf,n):
    L=tf.keras.layers
    inp=L.Input((13,161,1)); x=inp
    for filters in (32,64,128):
        x=L.Conv2D(filters,3,padding='same')(x); x=L.BatchNormalization()(x); x=L.ReLU()(x)
        if filters!=128:
            x=L.MaxPooling2D(2)(x); x=L.Dropout(.3)(x)
    # Exact adaptive average pooling bins: floor(start), ceil(end).
    import math
    w=int(x.shape[2])
    x=L.Lambda(lambda z:tf.stack([tf.reduce_mean(z[:,:,math.floor(j*w/8):math.ceil((j+1)*w/8),:],axis=[1,2]) for j in range(8)],axis=1))(x)
    spatial=L.Flatten()(L.Dropout(.3)(x))
    t=L.Permute((2,1))(L.Reshape((13,161))(inp))
    t=L.Bidirectional(L.LSTM(128,return_sequences=True))(t); t=L.Dropout(.3)(t)
    a=L.Softmax(axis=1)(L.Dense(1)(t))
    temporal=L.Lambda(lambda z:tf.reduce_sum(z[0]*z[1],axis=1))([t,a])
    x=L.Concatenate()([spatial,temporal]); x=L.Dense(256)(x); x=L.BatchNormalization()(x); x=L.ReLU()(x); x=L.Dropout(.5)(x)
    m=tf.keras.Model(inp,L.Dense(n,activation='softmax')(x)); m.compile(optimizer=tf.keras.optimizers.RMSprop(1e-3),loss='sparse_categorical_crossentropy',metrics=['accuracy']); return m

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['EYASE','YSED'],required=True); p.add_argument('--data-root',type=Path,required=True); p.add_argument('--wav-map',type=Path,required=True); p.add_argument('--output-root',type=Path,required=True); p.add_argument('--v3-predictions',type=Path,required=True); p.add_argument('--epochs',type=int,default=30); p.add_argument('--batch',type=int,default=32); p.add_argument('--augment',type=int,default=7); p.add_argument('--seed',type=int,default=42); p.add_argument('--audit-only',action='store_true'); p.add_argument('--v3-audit',type=Path,required=True); a=p.parse_args()
    if min(a.epochs,a.batch)<1 or a.augment<0: p.error('Invalid training settings')
    df,meta,_,_=load_data(a.data_root,a.dataset,['audio','text','spec']); df.utterance_id=df.utterance_id.astype(str)
    mapping=pd.read_csv(a.wav_map,dtype=str); assert not mapping.utterance_id.duplicated().any() and not mapping.wav_path.isna().any()
    paths={r.utterance_id:(a.wav_map.parent/Path(r.wav_path)).resolve() for r in mapping.itertuples()}; assert set(paths)==set(df.utterance_id) and len(set(paths.values()))==len(df)
    ref=pd.read_csv(a.v3_predictions,dtype={'utterance_id':str,meta:str}); assert not ref.utterance_id.duplicated().any() and set(ref.utterance_id)==set(df.utterance_id)
    check=df.merge(ref,on='utterance_id',suffixes=('_data','_v3'),validate='one_to_one'); assert (check[meta+'_data']==check[meta+'_v3']).all() and (check.y==check.true_label).all()
    assert all(path.is_file() for path in paths.values()), 'Missing WAV file'
    groups=df[meta].to_numpy(); speakers=sorted(set(groups)); assert len(speakers)==(6 if a.dataset=='EYASE' else 67)
    folds=[]
    for i,s in enumerate(speakers,1):
        tr,te,removed=split(df,meta,np.flatnonzero(groups!=s),np.flatnonzero(groups==s),True)
        assert set(ref.loc[ref.outer_fold==i,'utterance_id'])==set(df.iloc[te].utterance_id)
        folds.append((i,s,tr,te,removed))
    # Reconstruct every V3 inner partition and compare the recorded audit.
    from sklearn.model_selection import GroupKFold
    vaudit=pd.read_csv(a.v3_audit,dtype={'outer_speaker':str,'train_speakers':str,'validation_speakers':str})
    manifest=[]; inner_rows=[]
    for i,s,tr,te,removed in folds:
        for role,idx in [('development',tr),('test',te)]:
            manifest.extend(dict(outer_fold=i,outer_speaker=s,role=role,utterance_id=u) for u in df.iloc[idx].utterance_id)
        for j,(p,q) in enumerate(GroupKFold(n_splits=min(5,len(set(groups[tr])))).split(tr,groups=groups[tr]),1):
            it,iv,ir=split(df,meta,tr[p],tr[q],True)
            row=vaudit[(vaudit.outer_speaker==s)&(vaudit.inner_fold==j)]
            assert len(row)==1, (s,j,'missing V3 audit')
            row=row.iloc[0]
            for key,val in dict(train_n=len(it),validation_n=len(iv),removed_repeated_transcripts=ir,outer_removed_repeated_transcripts=removed,test_n=len(te),train_speakers=','.join(sorted(set(groups[it]))),validation_speakers=','.join(sorted(set(groups[iv])))).items():
                assert str(row[key])==str(val),(s,j,key,row[key],val)
            inner_rows.append(dict(outer_fold=i,inner_fold=j,train_n=len(it),validation_n=len(iv)))
    assert len(inner_rows)==len(vaudit)
    out=a.output_root/a.dataset/'alfarag2026'; out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(manifest).to_csv(out/'partition_manifest.csv',index=False)
    print('All V3 outer test IDs and inner audit counts/speaker sets match.',flush=True)
    if a.audit_only: return
    h=hashlib.sha256(); h.update(Path(__file__).read_bytes()); h.update(Path(__file__).with_name('strict_loso.py').read_bytes()); h.update(df[['utterance_id',meta,'emotion','transcript_group']].to_csv(index=False).encode()); h.update(a.v3_predictions.read_bytes()); h.update(a.v3_audit.read_bytes())
    for uid,path in sorted(paths.items()): h.update(uid.encode()); h.update(hashlib.sha256(path.read_bytes()).digest())
    cfg=dict(training_policy='fixed epochs; no early stopping',mfcc='13 static; 16kHz; FFT512; window400; hop160; 40 mel; preemphasis; right pad/truncate',augmentation='balanced target ceil(8x training size/classes) by default; pitch +/-2, stretch .95/1.05, pink/white noise 25dB',optimizer='RMSprop 0.001',dataset=a.dataset,epochs=a.epochs,batch=a.batch,augment=a.augment,seed=a.seed,signature=h.hexdigest()); cp=out/'experiment_configuration.json'
    if cp.exists() and json.loads(cp.read_text())!=cfg: raise RuntimeError('Settings or data changed: choose new output root')
    cp.write_text(json.dumps(cfg,indent=2))
    import tensorflow as tf
    import librosa as l
    for gpu in tf.config.list_physical_devices('GPU'):
        try: tf.config.experimental.set_memory_growth(gpu,True)
        except RuntimeError: pass
    print('GPU devices:',tf.config.list_physical_devices('GPU'),flush=True)
    n=4 if a.dataset=='EYASE' else 5; labels={v:k for k,v in LABELS.items()}; y=df.y.to_numpy()
    cache=out/'features'; cache.mkdir(exist_ok=True)
    def get(idx,variant):
        path=cache/f'{idx}_{variant}.npy'
        if path.exists(): return np.load(path)
        wave,_=l.load(paths[df.iloc[idx].utterance_id],sr=SR,mono=True)
        rng=np.random.default_rng(np.random.SeedSequence([a.seed,idx,variant]))
        if variant:
            kind=(variant-1)%6
            if variant>6:
                wave=l.effects.pitch_shift(wave,sr=SR,n_steps=2 if (variant//6)%2 else -2)
                wave=l.effects.time_stretch(wave,rate=.95 if variant%2 else 1.05)
            if kind in (0,1): wave=l.effects.pitch_shift(wave,sr=SR,n_steps=2 if kind==0 else -2)
            elif kind in (2,3): wave=l.effects.time_stretch(wave,rate=.95 if kind==2 else 1.05)
            else:
                noise=rng.normal(size=len(wave))
                if kind==4:
                    f=np.fft.rfftfreq(len(wave)); f[0]=1
                    noise=np.fft.irfft(np.fft.rfft(noise)/np.sqrt(f),n=len(wave))
                noise=noise/(np.sqrt(np.mean(noise**2))+1e-12)
                wave=wave+noise*np.sqrt(np.mean(wave**2))*10**(-25/20)
        x=features(wave.astype('float32'))
        tmp=path.with_suffix('.tmp.npy'); np.save(tmp,x); tmp.replace(path); return x
    class Batches(tf.keras.utils.Sequence):
        def __init__(self,idx,aug,seed):
            self.rng=np.random.default_rng(seed); self.shuffle=aug>0
            self.items=[(int(i),0) for i in idx]
            if aug:
                target=int(np.ceil(len(idx)*(aug+1)/n))
                target=max(target,max(np.bincount(y[idx],minlength=n)))
                for c in range(n):
                    members=np.array(idx)[y[idx]==c]; extra=target-len(members)
                    order=self.rng.permutation(members)
                    for j in range(extra): self.items.append((int(order[j%len(order)]),1+j//len(order)))
            self.on_epoch_end()
        def __len__(self): return (len(self.items)+a.batch-1)//a.batch
        def __getitem__(self,k):
            rows=self.items[k*a.batch:(k+1)*a.batch]; return np.stack([get(i,v) for i,v in rows]),np.array([y[i] for i,v in rows])
        def on_epoch_end(self):
            if self.shuffle: self.rng.shuffle(self.items)
    audits=[]; results=[]
    for i,s,tr,te,removed in folds:
        fp=out/f'fold_{i:03d}.csv'; print(f'Fold {i}/{len(folds)} speaker {s}: train={len(tr)}, test={len(te)}, removed={removed}',flush=True)
        audits.append(dict(outer_fold=i,outer_speaker=s,train_n=len(tr),test_n=len(te),outer_removed_repeated_transcripts=removed,speaker_overlap=0,transcript_overlap=0,augmented_train_n=len(Batches(tr,a.augment,a.seed+i).items)))
        if fp.exists():
            r=pd.read_csv(fp,dtype={'utterance_id':str,meta:str}); assert len(r)==len(te) and set(r.utterance_id)==set(df.iloc[te].utterance_id); results.append(r); continue
        tf.keras.backend.clear_session(); random.seed(a.seed+i); np.random.seed(a.seed+i); tf.random.set_seed(a.seed+i)
        m=model(tf,n); print('Model parameters:',m.count_params(),flush=True); m.fit(Batches(tr,a.augment,a.seed+i),epochs=a.epochs,verbose=2)
        probs=m.predict(Batches(te,0,a.seed),verbose=0); pred=probs.argmax(axis=1)
        r=df.iloc[te][['utterance_id',meta]].copy(); r['outer_fold']=i; r['true_label']=y[te]; r['predicted_label']=pred; r['true_emotion']=[labels[k] for k in y[te]]; r['predicted_emotion']=[labels[k] for k in pred]; r['correct']=(pred==y[te]).astype(int)
        for k in range(n): r[f'prob_{k}']=probs[:,k]
        tmp=fp.with_suffix('.tmp'); r.to_csv(tmp,index=False); tmp.replace(fp); results.append(r); pd.concat(results,ignore_index=True).to_csv(out/'outer_predictions_partial.csv',index=False); pd.DataFrame(audits).to_csv(out/'split_audit_partial.csv',index=False); del m
    r=pd.concat(results,ignore_index=True); assert len(r)==len(df) and not r.utterance_id.duplicated().any(); r.to_csv(out/'outer_predictions.csv',index=False); pd.DataFrame(audits).to_csv(out/'split_audit.csv',index=False)
    report=classification_report(r.true_label,r.predicted_label,labels=list(range(n)),target_names=[labels[k] for k in range(n)],zero_division=0,output_dict=True); (out/'classification_report.txt').write_text(classification_report(r.true_label,r.predicted_label,labels=list(range(n)),target_names=[labels[k] for k in range(n)],zero_division=0)); pd.DataFrame(confusion_matrix(r.true_label,r.predicted_label,labels=list(range(n))),index=[labels[k] for k in range(n)],columns=[labels[k] for k in range(n)]).to_csv(out/'confusion_matrix.csv'); r.groupby(meta).correct.agg(['size','mean']).to_csv(out/'speaker_fold_performance.csv'); (out/'summary.json').write_text(json.dumps(dict(accuracy=report['accuracy'],macro_f1=report['macro avg']['f1-score'],weighted_f1=report['weighted avg']['f1-score'],macro_precision=report['macro avg']['precision'],macro_recall=report['macro avg']['recall'],n_samples=len(r),n_speakers=len(speakers)),indent=2)); print(report['accuracy'])

if __name__=='__main__': main()
