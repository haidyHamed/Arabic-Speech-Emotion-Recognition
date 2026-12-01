"""Evaluate ASR against available HUMAN reference transcripts, never invent references.
CSV columns: utterance_id, reference_transcript, asr_transcript.
"""
import argparse, re, unicodedata
from pathlib import Path
import pandas as pd

def normalize(s):
    s=unicodedata.normalize('NFKC',str(s)).casefold()
    return re.sub(r'\s+',' ',re.sub(r'[^\w\s]',' ',s,flags=re.UNICODE)).strip()

def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        curr=[i]+[0]*len(b)
        for j,y in enumerate(b,1):curr[j]=min(prev[j]+1,curr[j-1]+1,prev[j-1]+(x!=y))
        prev=curr
    return prev[-1]

def evaluate(path,out):
    d=pd.read_csv(path,dtype={'utterance_id':str})
    required={'utterance_id','reference_transcript','asr_transcript'}
    if not required.issubset(d):raise ValueError(f'Missing {required-set(d)}')
    if d.utterance_id.duplicated().any() or d[list(required)].isna().any().any():raise ValueError('Duplicate IDs or null transcripts')
    rows=[]
    for r in d.itertuples(index=False):
        ref=normalize(r.reference_transcript); hyp=normalize(r.asr_transcript)
        if not ref:raise ValueError('Empty normalized reference transcript')
        rw=ref.split(); hw=hyp.split()
        rows.append({'utterance_id':str(r.utterance_id),'reference_words':len(rw),'word_edits':edit_distance(rw,hw),'reference_characters':len(ref),'character_edits':edit_distance(ref,hyp)})
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'asr_per_utterance.csv',index=False)
    nword=sum(x['reference_words'] for x in rows);nchar=sum(x['reference_characters'] for x in rows)
    result={'n':len(rows),'wer':sum(x['word_edits'] for x in rows)/nword,'cer':sum(x['character_edits'] for x in rows)/nchar,'normalization':'NFKC casefold punctuation-to-space whitespace collapse'}
    pd.Series(result).to_json(out/'asr_summary.json',indent=2)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--references',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(evaluate(a.references,a.output))
