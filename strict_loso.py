"""Strict speaker-independent outer LOSO + speaker-disjoint inner validation.
For text-containing models, normalized transcripts in evaluation speakers are
removed from training speakers at BOTH outer and inner levels.
No outer test data is used to fit any preprocessing/model or select hyperparameters.
"""
import argparse, os, re, unicodedata, random, json, gc, hashlib, sys, platform, inspect
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

LABELS = {'hap':0,'ang':1,'neu':2,'sad':3,'fear':4}
MODELS = ('audio_only','text_only','spectrogram_only','early_fusion','late_fusion')

def norm(s):
    s=unicodedata.normalize('NFKC',str(s)).casefold().strip()
    return re.sub(r'\s+',' ',re.sub(r'[^\w\s]',' ',s,flags=re.UNICODE)).strip()

def load_data(root, dataset, need):
    names = ({'audio':'audio_features.csv','text':'text_transcripts.csv','spec':'spectrograms.csv'} if dataset=='EYASE' else {'audio':'YSED_audio_features.csv','text':'YSED_transcripts.csv','spec':'YSED_spectrograms.csv'})
    meta='speaker' if dataset=='EYASE' else 'participant_id'
    frames={}
    for key in need:
        df=pd.read_csv(root/names[key]); df.columns=df.columns.str.strip().str.lower()
        required={'utterance_id',meta,'emotion'} if key=='audio' else {'utterance_id'}
        if key=='text': required|={'transcript'}
        if key=='spec': required|={'spectrogram_path'}
        if not required.issubset(df.columns):
            raise ValueError(f'{key} missing columns: {required-set(df.columns)}')
        if df.utterance_id.isna().any() or df.utterance_id.duplicated().any(): raise ValueError(f'{key} invalid utterance IDs')
        frames[key]=df
    anchor=frames['audio'] if 'audio' in frames else frames['text'] if 'text' in frames else frames['spec']
    if meta not in anchor or 'emotion' not in anchor: raise ValueError('Anchor requires speaker and emotion metadata')
    df=anchor[['utterance_id',meta,'emotion']].copy()
    for key,frame in frames.items():
        if key=='audio':
            excluded={'utterance_id','emotion','speaker','participant_id','utterance_number','sentence','repetition'}
            cols=[c for c in frame if c not in excluded and pd.api.types.is_numeric_dtype(frame[c])]
            if not cols: raise ValueError('No acoustic feature columns')
            df=df.merge(frame[['utterance_id']+cols],on='utterance_id',validate='one_to_one',how='inner')
        if key=='text': df=df.merge(frame[['utterance_id','transcript']],on='utterance_id',validate='one_to_one',how='inner')
        if key=='spec': df=df.merge(frame[['utterance_id','spectrogram_path']],on='utterance_id',validate='one_to_one',how='inner')
        for field in (meta,'emotion'):
            if field in frame and not df[['utterance_id',field]].merge(frame[['utterance_id',field]],on='utterance_id',suffixes=('_base','_other')).pipe(lambda z:(z[field+'_base'].astype(str).str.lower()==z[field+'_other'].astype(str).str.lower()).all()):
                raise ValueError(f'{key} {field} mismatch')
    df=df.sort_values('utterance_id').reset_index(drop=True)
    expected=579 if dataset=='EYASE' else 1432
    if len(df)!=expected: raise ValueError(f'Expected {expected} matched rows, found {len(df)}')
    df[meta]=df[meta].astype(str)
    df['emotion']=df['emotion'].astype(str).str.lower()
    if not set(df.emotion).issubset(LABELS): raise ValueError('Unknown emotion')
    df['y']=df.emotion.map(LABELS).astype(int)
    if 'text' in need:
        if df.transcript.isna().any(): raise ValueError('Null transcripts')
        df['transcript_group']=df.transcript.map(norm)
        if df.transcript_group.eq('').any(): raise ValueError('Empty normalized transcripts')
    if 'audio' in need:
        x=df[cols].to_numpy(dtype=np.float32)
        if not np.isfinite(x).all(): raise ValueError('Nonfinite audio features')
    else: x=None
    if 'spec' in need:
        from tensorflow.keras.utils import load_img,img_to_array
        folder=root/('spectrograms' if dataset=='EYASE' else 'YSED_spectrograms')
        ims=[]
        for p in df.spectrogram_path:
            path=folder/str(p).replace('\\','/').split('/')[-1]
            if not path.is_file(): raise FileNotFoundError(path)
            ims.append(img_to_array(load_img(path,target_size=(64,64),color_mode='rgb'))/255.)
        imgs=np.asarray(ims,dtype=np.float32)
    else: imgs=None
    return df,meta,x,imgs

def split(df,meta,train,val,with_text):
    train=np.asarray(train,dtype=int); val=np.asarray(val,dtype=int)
    assert not (set(df.iloc[train][meta]) & set(df.iloc[val][meta])), 'SPEAKER LEAKAGE'
    removed=0
    if with_text:
        seen=set(df.iloc[val].transcript_group)
        keep=~df.iloc[train].transcript_group.isin(seen).to_numpy()
        removed=int((~keep).sum()); train=train[keep]
        assert not (set(df.iloc[train].transcript_group)&seen), 'TRANSCRIPT LEAKAGE'
    if not len(train) or not len(val): raise ValueError('Empty split after filtering')
    if len(np.unique(df.iloc[train].y))<len(np.unique(df.y)):
        raise ValueError('Training partition missing an emotion class; cannot fit all-class model')
    return train,val,removed

def text_cnn(n_classes, vocab, args):
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Embedding,Conv1D,Bidirectional,LSTM,Dense,Dropout
    m=Sequential([Embedding(vocab,128,input_length=100),Conv1D(128,3,activation='relu'),Bidirectional(LSTM(64)),Dropout(.3),Dense(64,activation='relu'),Dropout(.3),Dense(n_classes,activation='softmax')])
    m.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    return m

def spec_cnn(n_classes):
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Conv2D,MaxPooling2D,Flatten,Dense,Dropout
    m=Sequential([Conv2D(32,3,activation='relu',input_shape=(64,64,3)),MaxPooling2D(2),Conv2D(64,3,activation='relu'),MaxPooling2D(2),Conv2D(128,3,activation='relu'),MaxPooling2D(2),Flatten(),Dense(128,activation='relu'),Dropout(.3),Dense(n_classes,activation='softmax')])
    m.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    return m

def keras_fit_predict(kind,df,train,val,imgs,n_classes,epochs,batch,seed):
    import tensorflow as tf
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    tf.keras.backend.clear_session(); tf.random.set_seed(seed)
    if kind=='text':
        tok=Tokenizer(num_words=10000,oov_token='<OOV>'); tok.fit_on_texts(df.iloc[train].transcript.astype(str))
        vocab=min(10000,len(tok.word_index)+1)
        xt=pad_sequences(tok.texts_to_sequences(df.iloc[train].transcript.astype(str)),maxlen=100,padding='post',truncating='post')
        xv=pad_sequences(tok.texts_to_sequences(df.iloc[val].transcript.astype(str)),maxlen=100,padding='post',truncating='post')
        model=text_cnn(n_classes,vocab,None)
    else:
        xt,xv=imgs[train],imgs[val]; model=spec_cnn(n_classes)
    model.fit(xt,df.iloc[train].y.to_numpy(),epochs=epochs,batch_size=batch,verbose=0,shuffle=True)
    prob=model.predict(xv,verbose=0)
    del model; tf.keras.backend.clear_session(); gc.collect()
    return prob

def audio_probs(df,train,val,audio,n_classes):
    scaler=StandardScaler(); xt=scaler.fit_transform(audio[train]); xv=scaler.transform(audio[val])
    model=SVC(kernel='rbf',C=10,gamma='scale',probability=True,random_state=42).fit(xt,df.iloc[train].y)
    p=np.zeros((len(val),n_classes)); p[:,model.classes_.astype(int)]=model.predict_proba(xv)
    return p

def early_probs(df,train,val,audio,imgs,n_classes,diagnostics=None):
    # Original early-fusion approach: acoustic + TF-IDF + flattened spectrogram; training-only transforms.
    a=SimpleImputer(strategy='median'); aa=a.fit_transform(audio[train]); av=a.transform(audio[val]); sc=StandardScaler(); aa=sc.fit_transform(aa); av=sc.transform(av)
    vec=TfidfVectorizer(max_features=300); tt=vec.fit_transform(df.iloc[train].transcript.astype(str)).toarray(); tv=vec.transform(df.iloc[val].transcript.astype(str)).toarray()
    si=imgs.reshape(len(imgs),-1); imp=SimpleImputer(strategy='median'); st=imp.fit_transform(si[train]); sv=imp.transform(si[val]); var=VarianceThreshold(); st=var.fit_transform(st); sv=var.transform(sv)
    pca=PCA(n_components=min(300,st.shape[0]-1,st.shape[1]),random_state=42); st=pca.fit_transform(st); sv=pca.transform(sv)
    if diagnostics is not None:
        diagnostics.update({'training_n':len(train),'audio_features':int(aa.shape[1]),
            'tfidf_features':int(tt.shape[1]),'spectrogram_raw_features':int(si.shape[1]),
            'spectrogram_after_variance_filter':int(var.get_support().sum()),
            'pca_components':int(st.shape[1]),'pca_explained_variance_ratio_sum':float(pca.explained_variance_ratio_.sum()),
            'concatenated_features':int(aa.shape[1]+tt.shape[1]+st.shape[1]),
            'pca_fit_on':'outer training only','tfidf_fit_on':'outer training only'})
    xs=np.hstack([aa,tt,st]); vs=np.hstack([av,tv,sv]); fs=StandardScaler(); xs=fs.fit_transform(xs); vs=fs.transform(vs)
    model=SVC(kernel='rbf',C=10,gamma='scale',probability=True,random_state=42).fit(xs,df.iloc[train].y)
    p=np.zeros((len(val),n_classes)); p[:,model.classes_.astype(int)]=model.predict_proba(vs)
    return p

def weights():
    return [(a/10,s/10,(10-a-s)/10) for a in range(11) for s in range(11-a)]

def atomic_csv(frame, path):
    path=Path(path)
    tmp=path.with_name(path.name+'.tmp')
    frame.to_csv(tmp,index=False)
    os.replace(tmp,path)

def checkpoint_append(frame,path):
    path=Path(path)
    if path.exists():
        previous=pd.read_csv(path,dtype={'utterance_id':str})
        frame=pd.concat([previous,frame],ignore_index=True)
    atomic_csv(frame,path)

def config_signature(args, df, meta):
    # Includes input CSV bytes: changed data must not reuse prior checkpoints.
    root=Path(args.data_root)
    inputs=({'EYASE':['audio_features.csv','text_transcripts.csv','spectrograms.csv'],
             'YSED':['YSED_audio_features.csv','YSED_transcripts.csv','YSED_spectrograms.csv']}[args.dataset])
    required={'audio_only':[0],'text_only':[1],'spectrogram_only':[2],
              'early_fusion':[0,1,2],'late_fusion':[0,1,2]}[args.model]
    h=hashlib.sha256()
    params={k:v for k,v in vars(args).items() if k not in ('restart','output_root','data_root')}
    h.update(json.dumps(params,sort_keys=True).encode())
    for i in required:
        with (root/inputs[i]).open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):
                h.update(chunk)
    # Hash code and all referenced spectrogram images to prevent unsafe checkpoint reuse.
    for source in (Path(__file__),):
        h.update(source.read_bytes())
    if args.model in ('spectrogram_only','early_fusion','late_fusion'):
        folder=root/('spectrograms' if args.dataset=='EYASE' else 'YSED_spectrograms')
        for image_name in sorted(df.spectrogram_path.astype(str).tolist()):
            image_path=folder/image_name.replace('\\','/').split('/')[-1]
            with image_path.open('rb') as f:
                for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def probability_rows(df,meta,indices,fold,pp):
    result=[]
    for j,idx in enumerate(indices):
        base={'utterance_id':str(df.iloc[idx].utterance_id),meta:str(df.iloc[idx][meta]),
              'outer_fold':fold,'true_label':int(df.iloc[idx].y)}
        for m,name in enumerate(('audio','spectrogram','text')):
            for c in range(pp.shape[1]): base[f'{name}_prob_{c}']=float(pp[j,c,m])
        result.append(base)
    return result

def run(args):
    random.seed(args.seed); np.random.seed(args.seed)
    if args.model in ('text_only','spectrogram_only','late_fusion'):
        import tensorflow as tf
        tf.random.set_seed(args.seed)
    need={'audio_only':['audio'],'text_only':['text'],'spectrogram_only':['spec'],'early_fusion':['audio','text','spec'],'late_fusion':['audio','text','spec']}[args.model]
    root=Path(args.data_root); output=Path(args.output_root)/args.dataset/args.model; output.mkdir(parents=True,exist_ok=True)
    df,meta,audio,imgs=load_data(root,args.dataset,need)
    with_text='text' in need
    n_classes=4 if args.dataset=='EYASE' else 5
    groups=df[meta].to_numpy(); speakers=sorted(set(groups))
    df.groupby([meta,'emotion']).size().unstack(fill_value=0).to_csv(output/'speaker_distribution.csv')
    pred_path=output/'outer_predictions.csv'; audit_path=output/'split_audit.csv'
    signature=config_signature(args,df,meta)
    config_path=output/'experiment_configuration.json'
    if args.restart:
        for file in output.glob('*.csv'): file.unlink()
        if config_path.exists(): config_path.unlink()
    if config_path.exists():
        old_config=json.loads(config_path.read_text(encoding='utf8'))
        if old_config['signature']!=signature:
            raise RuntimeError('Configuration or dataset changed. Use a NEW output directory or --restart.')
    else:
        if pred_path.exists():
            raise RuntimeError('Predictions exist without configuration fingerprint. Use --restart or a new output directory.')
        config={'signature':signature,'arguments':{k:str(v) for k,v in vars(args).items()},
                'python':sys.version,'platform':platform.platform(),
                'numpy':np.__version__,'pandas':pd.__version__,
                'speaker_column':meta,'n_rows':len(df),
                'transcript_normalization':'NFKC+casefold+punctuation-to-space+whitespace collapse',
                'fingerprint_scope':'CLI settings, required CSV bytes, model source, and referenced spectrogram image bytes'}
        config_path.write_text(json.dumps(config,indent=2),encoding='utf8')
    if pred_path.exists():
        old=pd.read_csv(pred_path,dtype={'utterance_id':str,meta:str})
        if old.utterance_id.duplicated().any(): raise ValueError('Duplicate saved predictions')
        completed=set()
        for speaker in speakers:
            expected_ids=set(df.loc[df[meta]==speaker,'utterance_id'].astype(str))
            actual_ids=set(old.loc[old[meta].astype(str)==speaker,'utterance_id'].astype(str))
            if actual_ids and actual_ids!=expected_ids:
                raise RuntimeError(f'Incomplete checkpoint for speaker {speaker}; use --restart or repair checkpoint')
            if actual_ids: completed.add(speaker)
        if not set(old[meta].astype(str)).issubset(set(speakers)):
            raise RuntimeError('Checkpoint contains unknown speakers')
    else: completed=set()
    # Reconcile any ancillary rows written before an interrupted fold completed.
    if args.model=='late_fusion':
        for name in ('inner_oof_probabilities.csv','outer_test_probabilities.csv','fusion_comparisons.csv','fusion_weights_by_fold.csv'):
            path=output/name
            if path.exists():
                previous=pd.read_csv(path,dtype={'utterance_id':str})
                col='outer_speaker' if name=='fusion_weights_by_fold.csv' else meta
                previous=previous[previous[col].astype(str).isin(completed)]
                if len(previous): atomic_csv(previous,path)
                else: path.unlink()
    if completed and audit_path.exists():
        audit_df=pd.read_csv(audit_path,dtype={'outer_speaker':str})
        if not completed.issubset(set(audit_df.outer_speaker.astype(str))):
            raise RuntimeError('Completed outer predictions missing split audit; cannot safely resume')
    elif completed: raise RuntimeError('Completed predictions exist without split audit; cannot safely resume')
    for fold,speaker in enumerate(speakers,1):
        if speaker in completed:
            print('Skipping completed speaker',speaker,flush=True); continue
        test=np.flatnonzero(groups==speaker); dev=np.flatnonzero(groups!=speaker)
        dev,test,removed_outer=split(df,meta,dev,test,with_text)
        dev_groups=groups[dev]; unique_dev=np.unique(dev_groups)
        if len(unique_dev)<2: raise ValueError('Need at least 2 development speakers')
        n_splits=min(args.inner_folds,len(unique_dev))
        gkf=GroupKFold(n_splits=n_splits)
        oof=np.full((len(dev),n_classes,3),np.nan,dtype=np.float32)
        used=np.zeros(len(dev),dtype=bool); audit=[]
        for inner,(tr_pos,va_pos) in enumerate(gkf.split(dev,groups=dev_groups),1):
            tr,va,removed=split(df,meta,dev[tr_pos],dev[va_pos],with_text)
            audit.append({'outer_speaker':speaker,'inner_fold':inner,'train_n':len(tr),'validation_n':len(va),'removed_repeated_transcripts':removed,'outer_removed_repeated_transcripts':removed_outer,'train_speakers':','.join(sorted(set(groups[tr]))),'validation_speakers':','.join(sorted(set(groups[va]))),'test_n':len(test),'train_validation_speaker_overlap':len(set(groups[tr]) & set(groups[va])),'train_test_speaker_overlap':len(set(groups[tr]) & set(groups[test])),'validation_test_speaker_overlap':len(set(groups[va]) & set(groups[test])),'train_validation_transcript_overlap':len(set(df.iloc[tr].transcript_group)&set(df.iloc[va].transcript_group)) if with_text else 0,'train_test_transcript_overlap':len(set(df.iloc[tr].transcript_group)&set(df.iloc[test].transcript_group)) if with_text else 0})
            if args.model=='late_fusion':
                p1=audio_probs(df,tr,va,audio,n_classes)
                p2=keras_fit_predict('spec',df,tr,va,imgs,n_classes,args.spec_epochs,args.batch,args.seed)
                p3=keras_fit_predict('text',df,tr,va,imgs,n_classes,args.text_epochs,args.batch,args.seed)
                oof[va_pos,:,0]=p1; oof[va_pos,:,1]=p2; oof[va_pos,:,2]=p3
            elif args.model in ('text_only','spectrogram_only'):
                # Fixed epochs and hyperparameters: inner folds audited but no redundant CNN fits.
                # These folds are not used for CNN model selection.
                pass
            # Fixed-hyperparameter SVMs do not require inner model fitting.
            used[va_pos]=True
        if not used.all(): raise AssertionError('Missing inner validation speaker')
        if args.model=='late_fusion':
            if not np.isfinite(oof).all(): raise RuntimeError('Missing inner OOF probabilities')
            y_dev=df.iloc[dev].y.to_numpy()
            best=max(weights(),key=lambda w:accuracy_score(y_dev,np.argmax(np.einsum('ncm,m->nc',oof,np.asarray(w)),axis=1)))
            print('Outer',speaker,'selected fusion weights',best,flush=True)
            # Inner OOF scores are for weight selection only, never test performance.
            oof_records=probability_rows(df,meta,dev,fold,oof)
            checkpoint_append(pd.DataFrame(oof_records),output/'inner_oof_probabilities.csv')
            pp=np.stack([audio_probs(df,dev,test,audio,n_classes),keras_fit_predict('spec',df,dev,test,imgs,n_classes,args.spec_epochs,args.batch,args.seed),keras_fit_predict('text',df,dev,test,imgs,n_classes,args.text_epochs,args.batch,args.seed)],axis=2)
            p=np.einsum('ncm,m->nc',pp,np.asarray(best))
            checkpoint_append(pd.DataFrame(probability_rows(df,meta,test,fold,pp)),output/'outer_test_probabilities.csv')
            equal=pp.mean(axis=2)
            fusion_rows=[]
            combinations={
                'optimized_three_stream':p,
                'equal_three_stream':equal,
                'audio_text_equal':(pp[:,:,0]+pp[:,:,2])/2,
                'audio_spectrogram_equal':(pp[:,:,0]+pp[:,:,1])/2,
                'text_spectrogram_equal':(pp[:,:,2]+pp[:,:,1])/2,
                'audio_only_shared':pp[:,:,0],
                'spectrogram_only_shared':pp[:,:,1],
                'text_only_shared':pp[:,:,2]}
            for variant,probs in combinations.items():
                for j,idx in enumerate(test):
                    fusion_rows.append({'utterance_id':str(df.iloc[idx].utterance_id),meta:str(speaker),
                        'outer_fold':fold,'variant':variant,'true_label':int(df.iloc[idx].y),
                        'predicted_label':int(np.argmax(probs[j])),'correct':int(np.argmax(probs[j])==df.iloc[idx].y)})
            checkpoint_append(pd.DataFrame(fusion_rows),output/'fusion_comparisons.csv')
            wr={'outer_speaker':speaker,'outer_fold':fold,'test_n':len(test),
                'audio_weight':best[0],'spectrogram_weight':best[1],'text_weight':best[2],
                'inner_oof_optimized_accuracy':float(accuracy_score(y_dev,np.argmax(np.einsum('ncm,m->nc',oof,np.asarray(best)),axis=1))),
                'inner_oof_equal_accuracy':float(accuracy_score(y_dev,np.argmax(oof.mean(axis=2),axis=1))),
                'outer_optimized_accuracy':float(accuracy_score(df.iloc[test].y,np.argmax(p,axis=1))),
                'outer_equal_accuracy':float(accuracy_score(df.iloc[test].y,np.argmax(equal,axis=1)))}
            checkpoint_append(pd.DataFrame([wr]),output/'fusion_weights_by_fold.csv')
        elif args.model=='audio_only': p=audio_probs(df,dev,test,audio,n_classes)
        elif args.model=='text_only': p=keras_fit_predict('text',df,dev,test,imgs,n_classes,args.text_epochs,args.batch,args.seed)
        elif args.model=='spectrogram_only': p=keras_fit_predict('spec',df,dev,test,imgs,n_classes,args.spec_epochs,args.batch,args.seed)
        else:
            diagnostics={'outer_speaker':speaker,'outer_fold':fold,'test_n':len(test)}
            p=early_probs(df,dev,test,audio,imgs,n_classes,diagnostics)
            checkpoint_append(pd.DataFrame([diagnostics]),output/'early_fusion_diagnostics.csv')
        predicted=p.argmax(axis=1)
        rows=[]
        for k,i in enumerate(test):
            row={'utterance_id':str(df.iloc[i].utterance_id),meta:str(speaker),'outer_fold':fold,'true_label':int(df.iloc[i].y),'predicted_label':int(predicted[k]),'true_emotion':str(df.iloc[i].emotion),'predicted_emotion': next(
    emotion_name
    for emotion_name, label_value in LABELS.items()
    if label_value == int(predicted[k])),
                'correct':int(predicted[k]==df.iloc[i].y)}
            for c in range(n_classes): row[f'prob_{c}']=float(p[k,c])
            rows.append(row)
        checkpoint_append(pd.DataFrame(rows),pred_path)
        checkpoint_append(pd.DataFrame(audit),audit_path)
        print(f'Completed {fold}/{len(speakers)} speaker={speaker}, test_n={len(test)}, outer_transcript_rows_removed={removed_outer}',flush=True)
    pred=pd.read_csv(pred_path,dtype={'utterance_id':str,meta:str})
    if len(pred)!=len(df) or pred.utterance_id.duplicated().any() or set(pred.utterance_id)!=set(df.utterance_id.astype(str)):
        raise RuntimeError('Incomplete or duplicated LOSO predictions')
    true=pred.true_label.to_numpy(); guess=pred.predicted_label.to_numpy()
    (output/'classification_report.txt').write_text(classification_report(true,guess,labels=list(range(n_classes)),zero_division=0),encoding='utf8')
    pd.DataFrame(confusion_matrix(true,guess,labels=list(range(n_classes)))).to_csv(output/'confusion_matrix.csv',index=False)
    per_speaker=pd.DataFrame([{meta:str(speaker),'n':len(g),
        'accuracy':accuracy_score(g.true_label,g.predicted_label),
        'macro_f1':f1_score(g.true_label,g.predicted_label,labels=list(range(n_classes)),average='macro',zero_division=0)}
        for speaker,g in pred.groupby(meta)])
    atomic_csv(per_speaker,output/'speaker_fold_performance.csv')
    if args.model=='late_fusion':
        cmp=pd.read_csv(output/'fusion_comparisons.csv')
        summary=cmp.groupby('variant').agg(n=('correct','size'),correct=('correct','sum'),accuracy=('correct','mean')).reset_index()
        atomic_csv(summary,output/'fusion_comparison_summary.csv')
        weight_df=pd.read_csv(output/'fusion_weights_by_fold.csv')
        weight_stats=weight_df[['audio_weight','spectrogram_weight','text_weight']].agg(['mean','std','min','max']).reset_index().rename(columns={'index':'statistic'})
        atomic_csv(weight_stats,output/'fusion_weight_stability.csv')
    # Statistics are generated separately once all five experiments have completed,
    # because cross-model paired comparisons require complete aligned predictions.
    (output/'summary.json').write_text(json.dumps({'dataset':args.dataset,'model':args.model,'n_samples':len(pred),'n_speakers':len(speakers),'accuracy':float(accuracy_score(true,guess)),'protocol':'outer speaker LOSO; speaker-grouped inner validation; transcript-filtered training for text-containing models'},indent=2),encoding='utf8')
    print('DONE',output,'accuracy',accuracy_score(true,guess))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['EYASE','YSED'],required=True)
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--data-root',required=True); p.add_argument('--output-root',required=True)
    p.add_argument('--inner-folds',type=int,default=5); p.add_argument('--text-epochs',type=int,default=15); p.add_argument('--spec-epochs',type=int,default=20); p.add_argument('--batch',type=int,default=32); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--restart',action='store_true',help='Discard existing fold predictions and restart')
    run(p.parse_args())
