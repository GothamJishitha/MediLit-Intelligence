"""
Weakly-supervised task-specific transformer fine-tuning for MediLit.

Tasks:
  ner        token classification over medical/model/method/metric lexicon labels
  similarity sentence-pair regression (same-paper vs cross-paper weak labels)
  nli        sentence-pair classification (synthetic entailment/neutral/contradiction)

IMPORTANT: Labels are weak/synthetic. This is a reproducible engineering pipeline,
not a substitute for a manually annotated gold dataset. The script downloads
DistilBERT and trains one task-specific model per invocation.
"""
import argparse, json, random, re, sqlite3
from pathlib import Path
from collections import Counter

import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification,
    AutoModelForSequenceClassification, Trainer, TrainingArguments,
    DataCollatorForTokenClassification, DataCollatorWithPadding
)

ROOT=Path(__file__).resolve().parent
DB=ROOT/'database'/'medilit.db'
OUT=ROOT/'models'
BASE_MODEL='distilbert-base-uncased'
SEED=42
random.seed(SEED); np.random.seed(SEED)

LEXICON={
    'DISEASE':['brain tumor','breast cancer','covid-19','osteoporosis','pancreatitis','skin disease'],
    'MODEL':['vgg16','vgg19','resnet50','densenet121','efficientnetb1','inceptionv3','unet','u-net','cnn','gan','hrnet','yolov5','alexnet','googlenet'],
    'METHOD':['transfer learning','image segmentation','classification','super-resolution','fine-tuning'],
    'METRIC':['accuracy','precision','recall','f1 score','auroc','dice coefficient','miou','sensitivity','specificity'],
    'DATASET':['brats 2020','brats 2021','chestx-ray14','rsna-miccai','kaggle']
}
LABELS=['O']+[f'B-{x}' for x in LEXICON]+[f'I-{x}' for x in LEXICON]
L2I={x:i for i,x in enumerate(LABELS)}

def load_sentences():
    con=sqlite3.connect(DB)
    rows=con.execute('SELECT paper_id,title,extracted_text FROM research_papers').fetchall()
    con.close()
    records=[]
    for pid,title,text in rows:
        sentences=re.split(r'(?<=[.!?])\s+',text or '')
        for sent in sentences:
            sent=re.sub(r'\s+',' ',sent).strip()
            if 35 <= len(sent) <= 500:
                records.append({'paper_id':pid,'title':title,'text':sent})
    return records

def ner_examples(records):
    out=[]
    for row in records:
        words=re.findall(r"\w+|[^\w\s]",row['text'])
        labels=['O']*len(words)
        joined=' '.join(words).lower()
        # Align lexicon phrase token spans against the original word list.
        for typ,terms in LEXICON.items():
            for term in terms:
                toks=re.findall(r'\w+',term.lower())
                if not toks: continue
                low=[w.lower() for w in words]
                for i in range(len(low)-len(toks)+1):
                    if low[i:i+len(toks)]==toks:
                        labels[i]=f'B-{typ}'
                        for j in range(1,len(toks)): labels[i+j]=f'I-{typ}'
        if any(x!='O' for x in labels):
            out.append({'tokens':words,'ner_tags':[L2I[x] for x in labels]})
    return out

def pair_examples(records):
    by= {}
    for r in records: by.setdefault(r['paper_id'],[]).append(r['text'])
    groups=list(by.values())
    out=[]
    for group in groups:
        for i in range(min(len(group)-1,80)):
            out.append({'text1':group[i],'text2':group[i+1],'label':1.0})
    for i,a in enumerate(groups):
        for b in groups[i+1:]:
            if a and b:
                out.append({'text1':a[0],'text2':b[0],'label':0.0})
    random.shuffle(out)
    return out[:2500]

def nli_examples(records):
    out=[]
    for r in records:
        sent=r['text']
        # Entailment: hypothesis is a direct extractive clause from the premise.
        words=sent.split()
        hyp=' '.join(words[:min(14,len(words))])
        out.append({'premise':sent,'hypothesis':hyp,'label':0})
        # Neutral: unrelated sentences from other papers.
    random.shuffle(records)
    for i,r in enumerate(records):
        other=records[(i+max(1,len(records)//3))%len(records)]
        out.append({'premise':r['text'],'hypothesis':other['text'][:180],'label':1})
    # Synthetic contradiction pairs: negate a numeric value; keep label provenance explicit.
    for r in records:
        m=re.search(r'\b(\d+(?:\.\d+)?)\s*%',r['text'])
        if m:
            changed=str(float(m.group(1))+1.0)
            hyp=r['text'][:m.start(1)]+changed+r['text'][m.end(1):]
            out.append({'premise':r['text'],'hypothesis':hyp,'label':2})
    return out[:3000]

def train(task, epochs=1, max_examples=500):
    records=load_sentences()
    if len(records)<20: raise RuntimeError('Not enough document sentences for weak-label training.')
    tokenizer=AutoTokenizer.from_pretrained(BASE_MODEL)
    if task=='ner':
        rows=ner_examples(records)[:max_examples]
        if len(rows)<10: raise RuntimeError('Not enough lexicon-labelled entity sentences for NER.')
        ds=Dataset.from_list(rows).train_test_split(test_size=0.2,seed=SEED)
        def tok(batch):
            enc=tokenizer(batch['tokens'],is_split_into_words=True,truncation=True,max_length=256)
            aligned=[]
            for i, tags in enumerate(batch['ner_tags']):
                wids=enc.word_ids(batch_index=i); prev=None; lab=[]
                for wid in wids:
                    if wid is None: lab.append(-100)
                    elif wid!=prev: lab.append(tags[wid])
                    else:
                        tag=LABELS[tags[wid]]
                        lab.append(L2I[tag.replace('B-','I-')] if tag.startswith('B-') else tags[wid])
                    prev=wid
                aligned.append(lab)
            enc['labels']=aligned
            return enc
        ds=ds.map(tok,batched=True)
        model=AutoModelForTokenClassification.from_pretrained(BASE_MODEL,num_labels=len(LABELS),id2label={i:x for i,x in enumerate(LABELS)},label2id=L2I)
        collator=DataCollatorForTokenClassification(tokenizer)
    elif task=='similarity':
        rows=pair_examples(records)[:max_examples]
        ds=Dataset.from_list(rows).train_test_split(test_size=0.2,seed=SEED)
        def tok(batch): return tokenizer(batch['text1'],batch['text2'],truncation=True,max_length=256)
        ds=ds.map(tok,batched=True)
        ds=ds.rename_column('label','labels')
        model=AutoModelForSequenceClassification.from_pretrained(BASE_MODEL,num_labels=1,problem_type='regression')
        collator=DataCollatorWithPadding(tokenizer)
    else:
        rows=nli_examples(records)[:max_examples]
        ds=Dataset.from_list(rows).train_test_split(test_size=0.2,seed=SEED)
        def tok(batch): return tokenizer(batch['premise'],batch['hypothesis'],truncation=True,max_length=256)
        ds=ds.map(tok,batched=True)
        ds=ds.rename_column('label','labels')
        model=AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL,num_labels=3,
            id2label={0:'ENTAILMENT',1:'NEUTRAL',2:'CONTRADICTION'},
            label2id={'ENTAILMENT':0,'NEUTRAL':1,'CONTRADICTION':2}
        )
        collator=DataCollatorWithPadding(tokenizer)
    keep={'input_ids','attention_mask','token_type_ids','labels'}
    for split in ds:
        remove=[c for c in ds[split].column_names if c not in keep]
        if remove: ds[split]=ds[split].remove_columns(remove)
    out=OUT/task
    args=TrainingArguments(
        output_dir=str(out/'checkpoints'),num_train_epochs=epochs,
        per_device_train_batch_size=4,per_device_eval_batch_size=4,
        learning_rate=2e-5,weight_decay=0.01,eval_strategy='epoch',
        save_strategy='epoch',logging_steps=20,report_to='none',
        seed=SEED,load_best_model_at_end=False
    )
    trainer=Trainer(model=model,args=args,train_dataset=ds['train'],
                eval_dataset=ds['test'],processing_class=tokenizer,
                data_collator=collator)
    trainer.train()
    metrics=trainer.evaluate()
    out.mkdir(parents=True,exist_ok=True)
    trainer.save_model(str(out/'final'))
    tokenizer.save_pretrained(str(out/'final'))
    with open(out/'training_metadata.json','w',encoding='utf-8') as f:
        json.dump({'task':task,'base_model':BASE_MODEL,'epochs':epochs,
                   'train_examples':len(ds['train']),'test_examples':len(ds['test']),
                   'label_provenance':'weak/synthetic labels; not human annotated',
                   'metrics':metrics},f,indent=2,default=str)
    print(json.dumps(metrics,indent=2,default=str))
    print('Saved:',out/'final')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--task',choices=['ner','similarity','nli'],required=True)
    parser.add_argument('--epochs',type=int,default=1)
    parser.add_argument('--max_examples',type=int,default=500)
    args=parser.parse_args()
    train(args.task,args.epochs,args.max_examples)
