from pathlib import Path
import json,re,html
import pandas as pd
R=Path(__file__).resolve().parent;O=R/'outputs/XLMR_Qualitative_Analysis';O.mkdir(exist_ok=True)
d=pd.read_csv(R/'outputs/XLMR_12pair_Baseline_Results/test_predictions.csv.gz')
refs={r['id']:r for r in map(json.loads,(R/'outputs/Shared_Phase1_Common12_v4/labels/test_labels.jsonl').open(encoding='utf-8'))}
assert not d.duplicated(['id','word_idx']).any()
stats=[]
for typ,g in d.groupby('cs_type'):
    tp=int(((g.sw_true==1)&(g.sw_pred==1)).sum());fp=int(((g.sw_true==0)&(g.sw_pred==1)).sum());fn=int(((g.sw_true==1)&(g.sw_pred==0)).sum())
    sw=g[g.sw_true==1]
    stats.append(dict(record_type=typ,positions=len(g),true_switches=len(sw),TP=tp,FP=fp,FN=fn,precision=tp/(tp+fp),recall=tp/(tp+fn),F1=2*tp/(2*tp+fp+fn),duration_accuracy=float((sw.dur_true==sw.dur_pred).mean())))
pd.DataFrame(stats).to_csv(O/'record_type_metrics.csv',index=False)
spec=[('Successful sentence-boundary switch','zh:4014:s0',5,'The visible prefix ends at a sentence boundary. The next word is English. This is consistent with a strong boundary cue, but does not establish which feature caused the prediction.'),('False alarm at a sentence boundary','zh:7061:s0',17,'The prefix ends with a Chinese sentence, but the next sentence also starts in Chinese. A sentence boundary is not sufficient evidence of a language switch.'),('Missed switch after an English conjunction','zh:274:s3',21,'The model predicts continuation after but, but the actual next word is Chinese. This local boundary is inside a sentence even though the record is labeled Intersentential.'),('Missed short insertion after an English determiner','zh:1590:s3',13,'The next word is the Chinese insertion 利弊, followed by English carefully. The short insertion is a clean one-word burst under the shared segmentation. The record is labeled Tag switching, while this local event is within a sentence.')]
cases=[];bins=['1–2 words','3–6 words','7+ words']
for title,id,i,comment in spec:
    s=refs[id];r=d[(d.id==id)&(d.word_idx==i)].iloc[0];end=s['word_spans'][i][1]
    assert s['sw'][i]==r.sw_true and s['dur'][i]==r.dur_true
    assert s['lang'][i] in ['zh','en'] and s['lang'][i+1] in ['zh','en']
    n=0
    if r.sw_true:
        for lang in s['lang'][i+1:]:
            if lang!=s['lang'][i+1]:break
            n+=1
        assert (0 if n<=2 else 1 if n<=6 else 2)==r.dur_true
    cases.append(dict(title=title,id=id,word_idx=i,record_type=s['cs_type'],visible_prefix=s['text'][:end],unseen_continuation=s['text'][end:],current_word=s['words'][i],next_word=s['words'][i+1],current_language=s['lang'][i],next_language=s['lang'][i+1],switch_probability=float(r.sw_prob),true_switch=int(r.sw_true),predicted_switch=int(r.sw_pred),true_duration=bins[int(r.dur_true)] if r.sw_true else 'N/A',predicted_duration=bins[int(r.dur_pred)] if r.sw_true else 'N/A (no true switch)',actual_burst_words=n if r.sw_true else None,analysis=comment))
(O/'selected_cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf-8');pd.DataFrame(cases).to_csv(O/'selected_cases.csv',index=False,encoding='utf-8-sig')
intro='''Qualitative analysis of the frozen XLM-R multitask baseline on the common 12-pair v4 test set. Threshold is 0.5; no training or new inference was performed. The original jointly selected baseline is used consistently, not a mixture of improved models. Aggregate metrics cover every test prediction; the four explanatory cases were deliberately selected and are not a random audit. Chinese-English cases were chosen so their visible script changes and local boundaries could be directly inspected. They do not represent all twelve pairs. Reference labels remain automatic silver labels; this local review is not a dataset-wide human annotation audit.'''
findings='''The model performs much better on records labeled intersentential than on records labeled intrasentential. Compare F1, recall, and conditional duration accuracy in the table, rather than accuracy alone. Sentence-final punctuation can coincide with a successful prediction, but the false-alarm example shows that another sentence may continue in the same language. Short insertions and switches inside a grammatically plausible English continuation can be missed with high confidence. These examples are consistent with reliance on boundary and continuation cues; they do not prove an internal model mechanism. Importantly, original cs_type describes the source record, not every individual prediction boundary: an Intersentential record can contain an intra-sentence switch. Thus the aggregate comparison is by record type and must not be presented as independently verified event-level sentence-boundary performance. Duration is scored at all true switches, including missed switches, and is conditional on a switch existing; it is not end-to-end joint success.'''
parts=['<html lang="en"><meta charset="utf-8"><title>XLM-R Qualitative Analysis</title><style>body{max-width:1100px;margin:40px auto;font:16px/1.7 Arial;padding:20px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:7px}pre{white-space:pre-wrap;background:#f0f3f7;padding:15px}h2{margin-top:35px}</style><h1>XLM-R Qualitative Analysis</h1><p>'+intro+'</p>',pd.DataFrame(stats).to_html(index=False,float_format=lambda x:f'{x:.4f}'),'<h2>Interpretation and limitations</h2><p>'+findings+'</p>']
for c in cases:
    parts+=['<h2>'+html.escape(c['title'])+'</h2>','<p>'+html.escape(c['id'])+'; word index '+str(c['word_idx'])+'; record type '+html.escape(c['record_type'])+'</p>','<b>Visible prefix only</b><pre>'+html.escape(c['visible_prefix'])+'</pre><b>Unseen continuation shown for analysis only</b><pre>'+html.escape(c['unseen_continuation'])+'</pre>',pd.DataFrame([{k:c[k] for k in ['switch_probability','true_switch','predicted_switch','true_duration','predicted_duration','actual_burst_words']}]).to_html(index=False),'<p>'+html.escape(c['analysis'])+'</p>']
parts.append('</html>');(O/'Case_Analysis.html').write_text('\n'.join(parts),encoding='utf-8')
(O/'PPT_notes.txt').write_text('XLM-R qualitative analysis\n\n'+intro+'\n\n'+findings+'\n\n'+'\n\n'.join(c['title']+': '+c['analysis'] for c in cases),encoding='utf-8')
print(pd.DataFrame(stats).to_string(index=False));print(pd.DataFrame(cases)[['title','switch_probability','true_duration','predicted_duration']].to_string(index=False))
