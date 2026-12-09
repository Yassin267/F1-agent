import argparse, getpass, hashlib, json, os, time
from pathlib import Path
from llm import _complete, GENERATION_SETTINGS, MODELS

SOURCE=Path('llm_evaluation.json')
OUTPUT=Path('llm_controlled_results.json')
SETTINGS={'temperature':0,'max_completion_tokens':900,'reasoning_effort':'low','include_reasoning':False,'tool_choice':'none'}
OLD='Explain SHAP contributions in their actual supplied units, not causes; distinguish model output from historical facts.'
NEW=('SHAP contributions are on the probability scale, not log-odds. A contribution of +0.05 adds 5 percentage points relative to the baseline. Explain model associations, not causes; distinguish model output from historical facts. Do not interpret encoded driver or constructor identifiers as rankings or skill. Preserve the supplied probability, feature names, values and directions.')
OLD_EX='quali_pos SHAP=+0.18 in log-odds units.'
NEW_EX='quali_pos SHAP=+0.18 on the probability scale.'
OLD_ANS='positively by 0.18 log-odds units.'
NEW_ANS='positively by 18 percentage points.'
LIMIT=' Answer concisely in no more than 100 words. For predictions, explain only the three largest SHAP contributions and their directions.'

def plan():
    data=json.loads(SOURCE.read_text())
    assert len(data)==300
    tasks=[]
    for case in sorted({r['case_id'] for r in data}):
        rows=[r for r in data if r['case_id']==case and r['answer_source']=='llm']
        if not rows: continue
        assert len(rows)==6 and all(r['success'] for r in rows),case
        payloads={r['prompt'].split('\nContext: ',1)[1] for r in rows}
        assert len(payloads)==1, f'Context mismatch {case}'
        payload=payloads.pop()
        prediction=rows[0]['case_type']=='prediction'
        for few in (False,True):
            candidates=[r['prompt'].split('\nContext: ',1)[0] for r in rows if r['few_shot']==few]
            # Strip the length instruction before reapplying uniformly.
            prompts={p.removesuffix(LIMIT) for p in candidates}
            assert len(prompts)==1,(case,few,prompts)
            base=prompts.pop()+LIMIT
            versions=['corrected'] if not (prediction and few) else ['baseline','corrected']
            for version in versions:
                prompt=base
                if version=='corrected':
                    if prediction:
                        assert OLD in prompt,case
                        prompt=prompt.replace(OLD,NEW)
                    if few:
                        assert OLD_EX in prompt and OLD_ANS in prompt,case
                        prompt=prompt.replace(OLD_EX,NEW_EX).replace(OLD_ANS,NEW_ANS)
                for model in MODELS:
                    tasks.append(dict(case_id=case,case_type=rows[0]['case_type'],question=rows[0]['question'],gold_intent=rows[0]['gold_intent'],few_shot=few,version=version,model=model,instructions=prompt,payload=payload,generation_settings=SETTINGS.copy(),evaluation_only=rows[0]['evaluation_only']))
    assert len(tasks)==285,len(tasks)
    return tasks

def ident(t):
    return (t['case_id'],t['few_shot'],t['version'],t['model'])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--dry-run',action='store_true'); ap.add_argument('--predictions-only',action='store_true'); ap.add_argument('--delay',type=float,default=25); args=ap.parse_args()
    assert GENERATION_SETTINGS==SETTINGS,'llm.py generation settings differ'
    tasks=plan(); fingerprint=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()
    if args.predictions_only: tasks=[t for t in tasks if t['case_type']=='prediction']
    print(f'Validated {len(tasks)} planned API calls; original contexts frozen.',flush=True)
    if args.dry_run: return
    state=json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {'plan_sha256':fingerprint,'records':[]}
    assert state['plan_sha256']==fingerprint,'Existing checkpoint belongs to another plan'
    done={ident(r) for r in state['records'] if r['success']}
    key=os.getenv('GROQ_API_KEY') or getpass.getpass('Groq API key: ')
    for t in tasks:
        if ident(t) in done: continue
        answer,usage,error,status,latency=_complete(key,t['model'],t['instructions'],t['payload'])
        r=dict(t,answer=answer,success=error is None,error=error,http_status=status,latency=latency,input_tokens=usage.get('prompt_tokens'),output_tokens=usage.get('completion_tokens'),tokens=usage,correctness=None,faithfulness=None,shap_fidelity=None)
        state['records']=[x for x in state['records'] if ident(x)!=ident(t)]+[r]
        tmp=OUTPUT.with_suffix('.tmp'); tmp.write_text(json.dumps(state,indent=2,ensure_ascii=False)); tmp.replace(OUTPUT)
        print(ident(t), 'OK' if not error else error,flush=True)
        if error:
            print('Stopped safely. Resolve error and rerun the same command.'); return
        time.sleep(max(25,args.delay))
    print('Selected run complete:',OUTPUT)

if __name__=='__main__': main()
