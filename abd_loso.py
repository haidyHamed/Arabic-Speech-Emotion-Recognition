"""Adapted Abd (2026) baseline; fixed training settings, no test-driven selection."""
import argparse, hashlib, json, random
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from strict_loso import load_data, split, LABELS

SR=48000; N=144000

def features(y):
    import librosa as l
    y=l.util.fix_length(y,size=N)
    kw=dict(n_fft=1024,hop_length=256,window='hamming')
    power=np.abs(l.stft(y,**kw))**2
    mel=l.feature.melspectrogram(S=power,sr=SR,n_mels=128,fmax=24000)
    logmel=l.power_to_db(mel,ref=np.max)
    mfcc=l.feature.mfcc(S=logmel,n_mfcc=40)
    chroma=l.feature.chroma_stft(S=power,sr=SR,n_fft=1024,hop_length=256)
    x=np.concatenate([logmel,mfcc,chroma],axis=0).astype('float32')
    # Per-utterance normalization, no cross-sample statistics.
    x=(x-x.mean(axis=1,keepdims=True))/(x.std(axis=1,keepdims=True)+1e-6)
    assert x.shape==(180,563) and np.isfinite(x).all()
    return x[...,None]

def model(tf,n):
    L=tf.keras.layers
    inp=L.Input((180,563,1)); x=inp
    for filters in (32,64,128,256,256):
        x=L.Conv2D(filters,3,padding='same')(x); x=L.BatchNormalization()(x); x=L.ReLU()(x); x=L.MaxPooling2D(2)(x); x=L.Dropout(.3)(x)
    spatial=L.Flatten()(x) # 5*17*256 = 21760
    # Explicit adaptation: pool time by 16 to obtain reported 90 x 35.
    t=L.MaxPooling2D((2,16))(inp); t=L.Reshape((90,35))(t); t=L.Permute((2,1))(t)
    for _ in range(2):
        t=L.Bidirectional(L.LSTM(256,return_sequences=True,dropout=.2))(t)
    a=L.Dense(1)(t); a=L.Softmax(axis=1)(a)
    temporal=L.Lambda(lambda z:tf.reduce_sum(z[0]*z[1],axis=1))([t,a])
    x=L.Concatenate()([spatial,temporal]); x=L.Dense(512,activation='relu')(x); x=L.Dropout(.3)(x)
    m=tf.keras.Model(inp,L.Dense(n,activation='softmax')(x)); m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss='sparse_categorical_crossentropy',metrics=['accuracy']); return m

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['EYASE','YSED'],required=True); p.add_argument('--data-root',type=Path,required=True); p.add_argument('--wav-map',type=Path,required=True); p.add_argument('--output-root',type=Path,required=True); p.add_argument('--v3-predictions',type=Path,required=True); p.add_argument('--epochs',type=int,default=9); p.add_argument('--batch',type=int,default=8); p.add_argument('--augment',type=int,default=9); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    if min(a.epochs,a.batch)<1 or a.augment<0: p.error('Invalid training settings')
    df,meta,_,_=load_data(a.data_root,a.dataset,['audio','text','spec']); df.utterance_id=df.utterance_id.astype(str)
    mapping=pd.read_csv(a.wav_map,dtype=str); assert not mapping.utterance_id.duplicated().any() and not mapping.wav_path.isna().any()
    paths={r.utterance_id:(a.wav_map.parent/Path(r.wav_path)).resolve() for r in mapping.itertuples()}; assert set(paths)==set(df.utterance_id) and len(set(paths.values()))==len(df)
    ref=pd.read_csv(a.v3_predictions,dtype={'utterance_id':str,meta:str}); assert not ref.utterance_id.duplicated().any() and set(ref.utterance_id)==set(df.utterance_id)
    check=df.merge(ref,on='utterance_id',suffixes=('_data','_v3'),validate='one_to_one'); assert (check[meta+'_data']==check[meta+'_v3']).all() and (check.y==check.true_label).all()
    groups=df[meta].to_numpy(); speakers=sorted(set(groups)); assert len(speakers)==(6 if a.dataset=='EYASE' else 67)
    folds=[]
    for i,s in enumerate(speakers,1):
        tr,te,removed=split(df,meta,np.flatnonzero(groups!=s),np.flatnonzero(groups==s),True)
        assert set(ref.loc[ref.outer_fold==i,'utterance_id'])==set(df.iloc[te].utterance_id)
        folds.append((i,s,tr,te,removed))
    out=a.output_root/a.dataset/'abd2026_adapted'; out.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256(); h.update(Path(__file__).read_bytes()); h.update(Path(__file__).with_name('strict_loso.py').read_bytes()); h.update(df[['utterance_id',meta,'emotion','transcript_group']].to_csv(index=False).encode()); h.update(a.v3_predictions.read_bytes())
    for uid,path in sorted(paths.items()): h.update(uid.encode()); h.update(hashlib.sha256(path.read_bytes()).digest())
    cfg=dict(dataset=a.dataset,epochs=a.epochs,batch=a.batch,augment=a.augment,seed=a.seed,signature=h.hexdigest()); cp=out/'experiment_configuration.json'
    if cp.exists() and json.loads(cp.read_text())!=cfg: raise RuntimeError('Settings or data changed: choose new output root')
    cp.write_text(json.dumps(cfg,indent=2))
    import tensorflow as tf
    import librosa as l
    for gpu in tf.config.list_physical_devices('GPU'): tf.config.experimental.set_memory_growth(gpu,True)
    n=4 if a.dataset=='EYASE' else 5; labels={v:k for k,v in LABELS.items()}; y=df.y.to_numpy()
    cache=out/'features'; cache.mkdir(exist_ok=True)
    def get(idx,variant):
        path=cache/f'{idx}_{variant}.npy'
        if path.exists(): return np.load(path)
        wave,_=l.load(paths[df.iloc[idx].utterance_id],sr=SR,mono=True)
        rng=np.random.default_rng(np.random.SeedSequence([a.seed,idx,variant]))
        if variant:
            wave=l.effects.pitch_shift(wave,sr=SR,n_steps=float(rng.uniform(-2,2)))
            wave=l.effects.time_stretch(wave,rate=float(rng.uniform(.85,1.15)))
        x=features(wave)
        if variant:
            f=int(rng.integers(0,161)); t=int(rng.integers(0,524)); x[f:f+20,:,:]=0; x[:,t:t+40,:]=0
        tmp=path.with_suffix('.tmp.npy'); np.save(tmp,x); tmp.replace(path); return x
    class Batches(tf.keras.utils.Sequence):
        def __init__(self,idx,aug,seed):
            self.items=[(int(i),v) for i in idx for v in range(aug+1)]; self.rng=np.random.default_rng(seed); self.shuffle=aug>0; self.on_epoch_end()
        def __len__(self): return (len(self.items)+a.batch-1)//a.batch
        def __getitem__(self,k):
            rows=self.items[k*a.batch:(k+1)*a.batch]; return np.stack([get(i,v) for i,v in rows]),np.array([y[i] for i,v in rows])
        def on_epoch_end(self):
            if self.shuffle: self.rng.shuffle(self.items)
    audits=[]; results=[]
    for i,s,tr,te,removed in folds:
        fp=out/f'fold_{i:03d}.csv'; print(f'Fold {i}/{len(folds)} speaker {s}: train={len(tr)}, test={len(te)}, removed={removed}',flush=True)
        audits.append(dict(outer_fold=i,outer_speaker=s,train_n=len(tr),test_n=len(te),outer_removed_repeated_transcripts=removed,speaker_overlap=0,transcript_overlap=0,augmented_train_n=len(tr)*(1+a.augment)))
        if fp.exists():
            r=pd.read_csv(fp,dtype={'utterance_id':str,meta:str}); assert len(r)==len(te) and set(r.utterance_id)==set(df.iloc[te].utterance_id); results.append(r); continue
        tf.keras.backend.clear_session(); random.seed(a.seed+i); np.random.seed(a.seed+i); tf.random.set_seed(a.seed+i)
        m=model(tf,n); m.fit(Batches(tr,a.augment,a.seed+i),epochs=a.epochs,verbose=2)
        probs=m.predict(Batches(te,0,a.seed),verbose=0); pred=probs.argmax(axis=1)
        r=df.iloc[te][['utterance_id',meta]].copy(); r['outer_fold']=i; r['true_label']=y[te]; r['predicted_label']=pred; r['true_emotion']=[labels[k] for k in y[te]]; r['predicted_emotion']=[labels[k] for k in pred]; r['correct']=(pred==y[te]).astype(int)
        for k in range(n): r[f'prob_{k}']=probs[:,k]
        tmp=fp.with_suffix('.tmp'); r.to_csv(tmp,index=False); tmp.replace(fp); results.append(r); del m
    r=pd.concat(results,ignore_index=True); assert len(r)==len(df) and not r.utterance_id.duplicated().any(); r.to_csv(out/'outer_predictions.csv',index=False); pd.DataFrame(audits).to_csv(out/'split_audit.csv',index=False)
    report=classification_report(r.true_label,r.predicted_label,labels=list(range(n)),target_names=[labels[k] for k in range(n)],zero_division=0,output_dict=True); (out/'classification_report.txt').write_text(classification_report(r.true_label,r.predicted_label,labels=list(range(n)),target_names=[labels[k] for k in range(n)],zero_division=0)); pd.DataFrame(confusion_matrix(r.true_label,r.predicted_label,labels=list(range(n))),index=[labels[k] for k in range(n)],columns=[labels[k] for k in range(n)]).to_csv(out/'confusion_matrix.csv'); r.groupby(meta).correct.agg(['size','mean']).to_csv(out/'speaker_fold_performance.csv'); (out/'summary.json').write_text(json.dumps(dict(accuracy=report['accuracy'],macro_f1=report['macro avg']['f1-score'],weighted_f1=report['weighted avg']['f1-score'],macro_precision=report['macro avg']['precision'],macro_recall=report['macro avg']['recall'],n_samples=len(r),n_speakers=len(speakers)),indent=2)); print(report['accuracy'])

if __name__=='__main__': main()
