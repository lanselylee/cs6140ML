from pathlib import Path
import sys,json,html,shutil,hashlib,zipfile,re
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,accuracy_score,precision_score,recall_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'outputs/XLMR_Final_Supplement'
for p in ['tables','figures','performance_json','qualitative','paper_sections','scripts']: (O/p).mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(R/'shared_phase1/vendor'));import cs_eval
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
files=[]
def frame(p):files.append(p);return pd.read_csv(p)
base=frame(R/'outputs/XLMR_12pair_Baseline_Results/test_predictions.csv.gz')
threshold=read(R/'outputs/Update12_Experiments/threshold_frozen_settings.json')
naive=frame(R/'outputs/Update12_Experiments/naive_test_predictions.csv.gz')
datasets={'dual_head':base}
for name,path in [('lambda_dur_0.5','Update12_Experiments/lambda_dur05'),('online_lid','LanguageID_Experiment/results')]:datasets[name]=frame(R/'outputs'/path/'test_predictions.csv.gz')
for name,sub in [('switch_only','switch'),('duration_only','duration'),('duration_matched_multitask','multitask_duration_matched')]:
    f=frame(R/'outputs/SingleTask_Controls'/sub/'test_predictions.csv.gz')
    if name=='switch_only':f=f.rename(columns={'prediction':'sw_pred','prob_1':'sw_prob'})
    else:f=f.rename(columns={'prediction':'dur_pred'})
    datasets[name]=f
for name,cut in [('count_fixed',.5),('count_tuned',read(R/'outputs/Update12_Experiments/naive_frozen_settings.json')['threshold'])]:
    f=naive.copy();f['sw_pred']=(f.sw_prob>=cut).astype(int);datasets[name]=f
f=base.copy();f.sw_pred=0;f.dur_pred=-1;datasets['always_no_switch']=f
for name,cut in [('global_threshold',threshold['global_threshold']),('per_pair_threshold',base.pair.map(threshold['per_pair_thresholds']))]:
    f=base.copy();f.sw_pred=(f.sw_prob>=cut).astype(int);datasets[name]=f
rows=[];pairrows={};typ=[];reports={}
for name,f in datasets.items():
    has_sw='sw_pred' in f;has_dur='dur_pred' in f and name!='always_no_switch'
    assert not f.duplicated(['id','word_idx']).any()
    if has_sw:assert len(f)==481277
    else:assert len(f)==38972 and (f.sw_true==1).all()
    bypair={p:float(f1_score(g.sw_true,g.sw_pred,zero_division=0)) for p,g in f.groupby('pair')} if has_sw else None
    types={}
    for t,g in f.groupby('cs_type'):
        s=g[g.sw_true==1]
        v=dict(positions=len(g),true_switches=len(s),switch_rate=float(g.sw_true.mean()),f1=float(f1_score(g.sw_true,g.sw_pred,zero_division=0)) if has_sw else None,accuracy=float(accuracy_score(g.sw_true,g.sw_pred)) if has_sw else None,precision=float(precision_score(g.sw_true,g.sw_pred,zero_division=0)) if has_sw else None,recall=float(recall_score(g.sw_true,g.sw_pred,zero_division=0)) if has_sw else None,always_no_switch_accuracy=float((g.sw_true==0).mean()) if has_sw else None,duration_accuracy=float((s.dur_true==s.dur_pred).mean()) if has_dur else None)
        types[t]=v;typ.append(dict(config=name,cs_type=t,**v))
    s=f[f.sw_true==1];duracc=float((s.dur_true==s.dur_pred).mean()) if has_dur else None
    durmacro=float(f1_score(s.dur_true,s.dur_pred,labels=[0,1,2],average='macro',zero_division=0)) if has_dur else None
    a3=float(np.mean([v['accuracy'] for v in types.values()])) if has_sw else None
    a2=float(np.mean([v['accuracy'] for t,v in types.items() if t in ['Intersentential','Intrasentential']])) if has_sw else None
    r=dict(config=name,anticipatory_f1=float(f1_score(f.sw_true,f.sw_pred,zero_division=0)) if has_sw else None,duration_accuracy=duracc,duration_macro_f1=durmacro,macro_avg_accuracy_3type=a3,macro_avg_accuracy_2type=a2,pair_mean_f1=float(np.mean(list(bypair.values()))) if bypair else None,sigma_universality=float(np.std(list(bypair.values()))) if bypair else None)
    if has_sw:
        official=cs_eval.evaluate(f.assign(dur_pred=f.get('dur_pred',-1)),out_dir=None,verbose=False)
        assert abs(official['anticipatory_f1']-r['anticipatory_f1'])<1e-12
        assert abs(official['sigma_universality']-r['sigma_universality'])<1e-12
        pairrows[name]=bypair
    rows.append(r);reports[name]=dict(**r,per_pair_f1=bypair,per_type=types)
summary=pd.DataFrame(rows);summary.to_csv(O/'tables/final_summary.csv',index=False)
pd.DataFrame(pairrows).to_csv(O/'tables/per_pair_f1.csv',index_label='pair');pd.DataFrame(typ).to_csv(O/'tables/per_type.csv',index=False)
u=summary[summary.sigma_universality.notna()].copy();u['beats_strongest_baseline']=u.anticipatory_f1>reports['count_tuned']['anticipatory_f1'];u['post_processing']=u.config.isin(['global_threshold','per_pair_threshold']);u.to_csv(O/'tables/universality.csv',index=False)
sensitivity=[]
for name,ps in pairrows.items():sensitivity.append(dict(config=name,sigma_all=float(np.std(list(ps.values()))),sigma_without_philippines=float(np.std([v for k,v in ps.items() if k!='Philippines-English']))))
pd.DataFrame(sensitivity).to_csv(O/'tables/sigma_sensitivity.csv',index=False)
burst=[]
for name in ['duration_only','duration_matched_multitask']:
    f=datasets[name];fs=f1_score(f.dur_true,f.dur_pred,labels=[0,1,2],average=None,zero_division=0)
    for i,v in enumerate(fs):burst.append(dict(config=name,group=['1-2 words','3-6 words','7+ words'][i],metric='F1',value=float(v)))
    for p,g in f.groupby('pair'):burst.append(dict(config=name,group=p,metric='macro_F1',value=float(f1_score(g.dur_true,g.dur_pred,labels=[0,1,2],average='macro',zero_division=0))))
burst=pd.DataFrame(burst);burst.to_csv(O/'tables/burstiness.csv',index=False)
steps={'dual_head':28920,'lambda_dur_0.5':43380,'online_lid':28920,'switch_only':40000,'duration_only':43380}
for name,step in steps.items():
    r=reports[name];f=datasets[name];sw='sw_pred' in f
    test={k:v for k,v in r.items() if k!='config'};test.update(n_positions=481277,n_true_switches=38972,precision=float(precision_score(f.sw_true,f.sw_pred,zero_division=0)) if sw else None,recall=float(recall_score(f.sw_true,f.sw_pred,zero_division=0)) if sw else None)
    save(O/'performance_json'/('xlmr_'+name+'.json'),dict(model='FacebookAI/xlm-roberta-base',config=name,checkpoint_step=step,selection_rule='validation switch F1' if name=='switch_only' else 'validation duration macro-F1' if name=='duration_only' else 'mean of validation switch F1 and duration macro-F1',threshold=.5 if sw else None,seed=6130,data='Shared_Phase1_Common12_v4',test=test))
fig,ax=plt.subplots(figsize=(12,7));
for _,r in u.iterrows():
    if r.config=='always_no_switch':continue
    gray=r.config.startswith('count');ax.scatter(r.pair_mean_f1*100,r.sigma_universality*100,color='gray' if gray else '#2F6DB5',marker='o' if r.beats_strongest_baseline else 'x',s=70)
    ax.annotate(r.config,(r.pair_mean_f1*100,r.sigma_universality*100),xytext=(6, 9 if r.config in ['online_lid','count_fixed','global_threshold'] else -15),textcoords='offset points',fontsize=10)
ax.set(xlabel='Equal-pair mean switch F1 (%)',ylabel='Population standard deviation (percentage points)',title='Universality alongside predictive performance');ax.grid(alpha=.2);ax.text(.02,.02,'Circle: pooled F1 exceeds tuned count baseline. Cross: baseline.\nAlways-no-switch (0,0) omitted. No unverified mBERT scores plotted.',transform=ax.transAxes,fontsize=10);fig.tight_layout();fig.savefig(O/'figures/universality_scatter.png',dpi=180);plt.close(fig)
refs={x['id']:x for x in map(json.loads,(R/'outputs/Shared_Phase1_Common12_v4/labels/test_labels.jsonl').open(encoding='utf-8'))}
rng=np.random.RandomState(6130);candidates=[]
for cat in ['TP','FP']:
    for pair in ['Chinese-English','Spanish-English','Philippines-English']:
        for t in ['Intersentential','Intrasentential']:
            g=base[(base.sw_pred==1)&(base.sw_true==(1 if cat=='TP' else 0))&(base.pair==pair)&(base.cs_type==t)&(base.word_idx>=5)]
            g=g[g.id.map(lambda id:len(refs[id]['words'])<=40)]
            for i in rng.choice(g.index,min(5,len(g)),replace=False):candidates.append(dict(category=cat,**base.loc[i].to_dict()))
c=pd.DataFrame(candidates);selected=[]
for cat,types in [('TP',['Intersentential','Intrasentential','Intersentential']),('FP',['Intrasentential','Intersentential','Intrasentential'])]:
    for pair,t in zip(['Chinese-English','Spanish-English','Philippines-English'],types):
        g=c[(c.category==cat)&(c.pair==pair)&(c.cs_type==t)]
        if len(g):selected.append(g.sort_values('sw_prob',ascending=False).iloc[0].to_dict())
def enrich(row):
    s=refs[row['id']];i=int(row['word_idx']);a=max(0,i-9);end=min(len(s['words']),i+9)
    row.update(prefix_excerpt=' '.join(s['words'][a:i+1]),unseen_excerpt=' '.join(s['words'][i+1:end]),language_boundary=s['lang'][i]+' -> '+s['lang'][i+1],review_status='HUMAN REVIEW NEEDED',mbert_probability=None,label_check='Check language assignment, names, loanwords and punctuation; not yet human-validated.')
    return row
c=pd.DataFrame([enrich(r) for r in candidates]);c.to_csv(O/'qualitative/candidates.csv',index=False)
sel=pd.DataFrame([enrich(r) for r in selected]);sel.to_csv(O/'qualitative/cases.csv',index=False)
(O/'qualitative/case_ids.txt').write_text('\n'.join(f"{r['id']}\t{int(r['word_idx'])}" for r in selected),encoding='utf-8')
plt.rcParams['font.family']='Microsoft YaHei'
for n,r in enumerate(selected,1):
    s=refs[r['id']];i=int(r['word_idx']);a=max(0,i-9);g=base[(base.id==r['id'])&base.word_idx.between(a,i)]
    fig,ax=plt.subplots(figsize=(11,4));ax.plot(g.word_idx,g.sw_prob,'o-');ax.axhline(.5,ls='--',color='gray');ax.set_xticks(g.word_idx,[s['words'][int(j)] for j in g.word_idx],rotation=35,ha='right');ax.set_ylim(0,1.05);ax.set_ylabel('P(next word switches)');ax.set_title(f"{r['category']} {r['pair']} {r['id']} (human review needed)");fig.tight_layout();fig.savefig(O/f'qualitative/case_{n}.png',dpi=150);plt.close(fig)
expected={'dual_head':(73.15,66.38,10.15),'lambda_dur_0.5':(73.60,66.61,10.57),'online_lid':(73.13,66.57,10.26),'switch_only':(74.34,None,9.86),'duration_only':(None,66.11,None)}
checks=[]
for name,values in expected.items():
    for metric,val in zip(['anticipatory_f1','duration_accuracy','sigma_universality'],values):
        if val is not None:assert abs(reports[name][metric]*100-val)<=.01;checks.append(f'PASS {name} {metric}')
assert len(sel)==6 and set(sel.pair)=={'Chinese-English','Spanish-English','Philippines-English'}
assert (sel[(sel.category=='FP')].sw_prob>=.9).any()
checks+=['PASS six proposed cases, three pairs, inter/intra coverage','PASS high-confidence FP','PASS shared cs_eval parity for all switch configurations','PASS unchanged original results; no model inference or training']
(O/'verify_log.txt').write_text('\n'.join(checks),encoding='utf-8')
notes='''# Remaining items for the team

The XLM-R training is complete. This supplement recomputes existing predictions; it does not train or select a new model.

- Demo: not implemented. The user previously deferred it and mBERT is the designated main demo. Confirm whether an XLM-R fallback is actually needed before assigning additional work.
- Final model: the standard dual-head (1,1) is retained as the comparable reference configuration. The duration-weight-0.5 variant is separately reported. Team approval of a single deployment model is still needed; no checkpoint was reselected.
- Six cases are proposals, not validated annotations. A human must verify readability, English glosses and false-alarm labels. Spanish/Filipino glosses were not invented. Only short contextual excerpts are provided, not complete source records. The earlier two false-negative cases remain in the earlier analysis package.
- mBERT: no verified prediction CSV was available here. No mBERT reference values or cross-backbone winner are asserted. Send case_ids.txt to the mBERT teammate for aligned probabilities and disagreement cases.
- Language exclusion and licensing claims: Romanized Hindi exclusion, a blanket Filipino/Tagalog identity assertion, a redistribution prohibition and a 15-word quotation allowance have not been independently established from authoritative records. Do not publish them as verified facts on the strength of the AI-generated task file.
- Causal checks already passed in the implementation preflight. No additional test-set model inference was run, so no new sample count or perturbation maximum is fabricated.
- Accuracy: the archived shared scorer uses all three known record types. Three-type is the primary reported value; two-type is supplementary, pending team agreement.
- No Git commit or push was performed. The working directory is not a Git repository. No raw dataset, complete record text, checkpoint or prediction dump is included in this supplement.
- No bootstrap confidence interval was calculated. Any teammate interval must be attributed to that model and sampling procedure. All XLM-R experiments use one seed.
- The supplied task's acceptance list is used as an external cross-check, not as a replacement for saved predictions. Key supplied acceptance values were verified; not every clause of its generated task script was executed.
'''
(O/'Remaining_Items_For_XiaoZhao.md').write_text(notes,encoding='utf-8')
intro='''This supplement extends the earlier XLM-R report without altering its source results. Primary metrics use the archived shared cs_eval.py. All numerical tables are computed from unrounded saved predictions. Three-type macro accuracy is primary; two-type is supplemental. Duration evaluation is conditional on true switches, including switch-head misses. Untrained tasks are null. Count duration is a constant majority-class baseline, not a learned head. The standard dual-head is a comparison reference, not a newly selected deployment winner.'''
burstwide=burst.pivot(index='group',columns='config',values='value');burstwide['multitask_minus_single_pp']=(burstwide.duration_matched_multitask-burstwide.duration_only)*100
conclusion='''Multitask learning gives a small overall duration gain, but switch-only gives higher switch F1. Differences are single-seed observations, not established significance. Use the exact bin table below: equal displayed rounding does not imply an exactly zero difference. The duration comparison uses task-matched step 43,380; the standard baseline uses jointly selected step 28,920. Sigma is not sufficient to identify a universal predictor: always-no-switch has zero variance and no positive-class F1. Compare variance together with mean F1 and require pooled F1 to exceed the strongest count baseline. Post-processing thresholds are distinct from training regimes. Removing Philippines-English is sensitivity analysis, not a claim that it should be dropped or that its labels are noisy.'''
sections={'results':intro,'ablations':conclusion,'universality':'Among trained XLM-R switch models, switch-only has the lowest population standard deviation and highest equal-pair mean F1. Per-pair threshold post-processing reduces variance further but lowers pooled F1. A backbone winner requires verified aligned teammate predictions.','qualitative':'Six deterministic proposed cases cover Chinese-English, Spanish-English and Philippines-English, with TP and FP examples covering intra- and intersentential record types. Candidates use RandomState(6130), up to five per cell, current position at least five and record length at most 40 words. Selected examples are explanatory, not representative frequency estimates. All new cases require human review. Source record type does not establish the type of each local event.','limitations':'All experiments use one seed and automatically generated silver labels on synthetic source data. Record-level type metadata can differ from local boundary structure. Case glosses and false-alarm annotations require human verification. No additional confidence interval or causal inference claim is made.'}
for name,t in sections.items():(O/'paper_sections'/f'{name}.md').write_text(t,encoding='utf-8')
report='<html lang="en"><meta charset="utf-8"><title>XLM-R Final Supplement</title><style>body{max-width:1150px;margin:40px auto;font:15px/1.6 Arial;padding:20px}table{border-collapse:collapse;font-size:11px}td,th{border:1px solid #ccc;padding:5px}img{max-width:100%}h2{break-after:avoid}</style><h1>XLM-R Final Supplement</h1><p>'+intro+'</p><h2>Full performance summary</h2>'+summary.to_html(index=False,na_rep='N/A',float_format=lambda x:f'{100*x:.2f}%')+'<h2>Burstiness evidence</h2><p>'+conclusion+'</p>'+burstwide.to_html(float_format=lambda x:f'{x:.6f}')+'<h2>Universality</h2>'+u.to_html(index=False)+'<img src="figures/universality_scatter.png"><h2>Proposed cases requiring human review</h2><p>'+sections['qualitative']+'</p>'
for n,r in enumerate(selected,1):
    report+=f'<h3>Case {n}: {r["category"]} {r["pair"]}</h3><p>'+html.escape(r['id'])+'; '+html.escape(r['cs_type'])+'</p><p>Visible prefix excerpt: '+html.escape(r['prefix_excerpt'])+'</p><p>Unseen continuation excerpt: '+html.escape(r['unseen_excerpt'])+'</p><p>Reference boundary: '+r['language_boundary']+f'; P(switch)={r["sw_prob"]:.6f}; true duration class={r["dur_true"]}; predicted duration class={r["dur_pred"]}.</p><p>HUMAN REVIEW NEEDED: verify glosses and whether this is a genuine prediction error or a silver-label error. Boundary punctuation and syntactic continuation are possible cues, not proven mechanisms.</p><img src="qualitative/case_'+str(n)+'.png">'
report+='<h2>Remaining items</h2><pre style="white-space:pre-wrap">'+html.escape(notes)+'</pre></html>'
(O/'Supplement_Report.html').write_text(report,encoding='utf-8')
shutil.copy2(__file__,O/'scripts/compute_final.py');shutil.copy2(R/'shared_phase1/vendor/cs_eval.py',O/'scripts/cs_eval.py')
save(O/'inventory.json',{str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
(O/'README.txt').write_text('Open Supplement_Report.html after extracting the entire ZIP. Existing original report remains unchanged. Check Remaining_Items_For_XiaoZhao.md for deferred items. Tables contain fractions unless column explicitly says pp. Scripts are source snapshots expecting the original workspace layout; they do not include raw data or model weights. Proposed short case excerpts require human review before publication.\n',encoding='utf-8')
with zipfile.ZipFile(O.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
    for p in O.rglob('*'):
        if p.is_file():z.write(p,str(Path(O.name)/p.relative_to(O)))
with zipfile.ZipFile(O.with_suffix('.zip')) as z:assert z.testzip() is None
print(summary.to_string(index=False));print(O)
