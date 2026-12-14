"""Controlled retrieval ablation over the existing 50-question evaluation set.

Varies retrieval strategy and top-k while keeping corpus, embeddings and questions fixed.
Writes JSON/CSV results. Does not rebuild the index.
"""
import json, csv, time, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from paper_search import hybrid_search, semantic_search, calculate_bm25_scores, build_search_index

QFILE=ROOT/'data'/'evaluation'/'evaluation_questions.json'
OUT=ROOT/'data'/'evaluation'/'resource_ablation_results.json'

def load_questions():
    obj=json.loads(QFILE.read_text(encoding='utf-8'))
    return obj.get('evaluation_questions',obj) if isinstance(obj,dict) else obj

def bm25(query,k):
    chunks,embeddings=build_search_index()
    scores=calculate_bm25_scores(query,chunks)
    ranked=sorted(range(len(chunks)),key=lambda i:scores[i],reverse=True)[:k]
    return [dict(chunks[i],score=float(scores[i])) for i in ranked if scores[i]>0]

def main():
    questions=load_questions()
    all_rows=[]
    for k in (3,5,8):
        for method in ('BM25','Semantic','Hybrid'):
            hits=page_hits=0; reciprocal=[]; elapsed=0.0
            for q in questions:
                start=time.perf_counter()
                if method=='BM25': results=bm25(q['question'],k)
                elif method=='Semantic': results=semantic_search(q['question'],k)
                else: results=hybrid_search(q['question'],k)
                elapsed += time.perf_counter()-start
                expected_title=q.get('expected_database_title') or q.get('expected_title')
                expected_page=q.get('source_page',q.get('expected_page'))
                found=False; rank=None
                for pos,r in enumerate(results,1):
                    title=(r.get('title') or '').lower()
                    source_match=(expected_title and expected_title.lower() in title) or (
                        q.get('source_file') and q['source_file'].lower() in (r.get('file_path') or '').lower()
                    )
                    if source_match:
                        found=True; rank=pos; break
                hits += int(found)
                reciprocal.append(1/rank if rank else 0)
                page_hits += int(found and any(
                    ((expected_title and expected_title.lower() in (r.get('title') or '').lower()) or
                     (q.get('source_file') and q['source_file'].lower() in (r.get('file_path') or '').lower()))
                    and str(r.get('page_number',r.get('page'))) == str(expected_page)
                    for r in results
                ))
            n=max(1,len(questions))
            all_rows.append({
                'method':method,'top_k':k,'questions':len(questions),
                'source_hit_rate':round(hits/n,4),
                'source_page_hit_rate':round(page_hits/n,4),
                'mrr':round(sum(reciprocal)/n,4),
                'average_latency_seconds':round(elapsed/n,4)
            })
            print(all_rows[-1])
    OUT.write_text(json.dumps({'experiment':'retrieval method x top-k ablation',
                               'fixed_corpus':True,'fixed_embedding_index':True,
                               'results':all_rows},indent=2),encoding='utf-8')
    with (ROOT/'data'/'evaluation'/'resource_ablation_results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=all_rows[0].keys()); writer.writeheader(); writer.writerows(all_rows)
    print('Saved',OUT)

if __name__=='__main__': main()
