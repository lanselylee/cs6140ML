from pathlib import Path
import json,html,zipfile
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'outputs/XLMR_CJK_Case_Review';O.mkdir(exist_ok=True)
d=pd.read_csv(R/'outputs/XLMR_12pair_Baseline_Results/test_predictions.csv.gz')
refs={r['id']:r for r in map(json.loads,(R/'outputs/Shared_Phase1_Common12_v4/labels/test_labels.jsonl').open(encoding='utf-8'))}
spec=[('zh:7899:s2',13,'她很清楚制作一部成功的动画需要大量资金和努力。后文：Arcane的预算非常高。','She knows that producing a successful animation requires substantial funding and effort.','Sentence-final punctuation coincides with a genuine Chinese-to-English switch.'),('ja:7524:s1',19,'虽然知道持续预防很重要，但忙起来就容易忘记，对吧；所以也许我们应该设计更好的提醒系统。','Even knowing that continued prevention matters, we tend to forget when busy.','ね means a conversational agreement cue; so starts the actual English continuation. This is an intra-sentence record.'),('ko:1051:s1',6,'听说米欧奇没有肋骨骨折，真是太好了；说实话，我之前非常担心他。','It is a relief that Miocic did not break his ribs.','다행이야 means it is a relief; honestly is English, so the local switch is clear.'),('zh:1845:s3',7,'如果天气好的话，我会拍些照片，然后与朋友分享。当前预测点后先出现中文“然后”，之后才出现英文share。','If the weather is good, I will take some photos, then share them with my friends.','The predicted switch is premature: the immediate next word 然后 is still Chinese. A later switch does not make this exact-position prediction correct.'),('ja:6526:s2',12,'许多听众倾听了那个意见。当天的演讲中，政治策略和个人信念似乎完美融合。当前预测点后的“その”仍是日语。','Many listeners paid attention to that opinion. The speech that day blended political strategy and personal conviction.','その means that/the; the next word is Japanese despite a sentence boundary. English begins later, after a Japanese lead-in.'),('ko:6520:s0',8,'女运动员将调整训练计划以提升表现。尤其在团队会议上，会强调伤病预防策略。当前预测点后的“특히”仍是韩语。','The female athletes will adjust their training plans to improve performance.','특히 means especially in Korean. It is not the English word especially. The model fires before the later English injury prevention phrase.')]
rows=[];plt.rcParams['font.family']=['Microsoft YaHei','Malgun Gothic','Yu Gothic','DejaVu Sans']
for n,(id,i,zh,gloss,note) in enumerate(spec,1):
    s=refs[id]
    # For Chinese examples resolve the intended boundary explicitly from the word string.
    if n==1:i=s['words'].index('努力。')
    if n==4:i=s['words'].index('照片，')
    r=d[(d.id==id)&(d.word_idx==i)].iloc[0];end=s['word_spans'][i][1];actual=int(s['lang'][i]!=s['lang'][i+1])
    assert actual==int(r.sw_true) and r.sw_pred==1
    assert actual==(1 if n<=3 else 0)
    run=0
    if actual:
        for lang in s['lang'][i+1:]:
            if lang!=s['lang'][i+1]:break
            run+=1
        assert (0 if run<=2 else 1 if run<=6 else 2)==r.dur_true
    row=dict(case=n,category='TP' if actual else 'FP',id=id,word_idx=i,pair=r.pair,record_type=r.cs_type,current_word=s['words'][i],next_word=s['words'][i+1],current_language=s['lang'][i],next_language=s['lang'][i+1],sw_prob=float(r.sw_prob),sw_true=int(r.sw_true),sw_pred=int(r.sw_pred),dur_true=int(r.dur_true),dur_pred=int(r.dur_pred) if actual else None,actual_run_words=run if actual else None,visible_prefix=s['text'][:end],unseen_continuation=s['text'][end:],chinese_explanation=zh,english_gloss_draft=gloss,interpretation=note,label_check='Local script and lexical boundary inspected by assistant; not an independent human annotation.',human_review='Pending user confirmation of translations and suitability')
    rows.append(row)
    g=d[(d.id==id)&d.word_idx.between(max(0,i-9),i)]
    fig,ax=plt.subplots(figsize=(10,3.6));ax.plot(g.word_idx,g.sw_prob,'o-');ax.axhline(.5,color='gray',ls='--');ax.set_xticks(g.word_idx,[s['words'][int(j)] for j in g.word_idx],rotation=35,ha='right');ax.set_ylim(0,1.05);ax.set_ylabel('P(next word switches)');ax.set_title(f"Case {n}: {row['category']} {r.pair}");fig.tight_layout();fig.savefig(O/f'case_{n}.png',dpi=170);plt.close(fig)
pd.DataFrame(rows).to_csv(O/'cases.csv',index=False,encoding='utf-8-sig');(O/'cases.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8');(O/'case_ids.txt').write_text('\n'.join(f"{r['id']}\t{r['word_idx']}" for r in rows),encoding='utf-8')
p=['<html><meta charset="utf-8"><title>XLM-R CJK Case Review</title><style>body{max-width:1050px;margin:30px auto;font:16px/1.65 Arial,"Microsoft YaHei"}img{max-width:100%}pre{white-space:pre-wrap;background:#f1f4f8;padding:12px}h2{break-before:page}table{border-collapse:collapse}td,th{padding:6px;border:1px solid #ccc}</style><h1>XLM-R 中日韩英案例核对</h1><p>3个成功预测、3个误报。根据可理解性和清楚的局部语言边界进行目的性筛选，不是完全随机抽样，也不代表总体频率。仅使用原双头baseline、阈值0.5的已有测试预测。记录类型沿用数据标签，不保证等于局部边界类型。中文解释及英文释义由助手拟写，仍请用户确认。后文仅用于核对，不是模型输入。</p><p>这6例替换上个补充包中的西班牙语／菲律宾语主案例。原菲律宾语especially案例疑似自动标签错误，不作为可信误报展示。未重新训练或推理；未添加mBERT结果。</p>']
for r in rows:
    p+=['<h2>Case '+str(r['case'])+' — '+r['category']+' '+r['pair']+'</h2>','<p>'+r['id']+' / word_idx='+str(r['word_idx'])+' / record type='+r['record_type']+'</p>','<b>模型可见前缀 Visible prefix</b><pre>'+html.escape(r['visible_prefix'])+'</pre><b>未见后文 Unseen continuation</b><pre>'+html.escape(r['unseen_continuation'])+'</pre>','<p>中文解释：'+r['chinese_explanation']+'</p><p>English gloss draft: '+r['english_gloss_draft']+'</p>','<p>预测概率：'+f"{r['sw_prob']*100:.2f}%"+'；实际切换：'+str(r['sw_true'])+'；词边界：'+html.escape(r['current_word'])+' → '+html.escape(r['next_word'])+'</p>','<p>Duration真实档／预测档（0=1–2，1=3–6，2=7+）：'+str(r['dur_true'])+' / '+str(r['dur_pred'])+'；实际连续词数：'+str(r['actual_run_words'])+'。无真实切换时不评价Duration。</p>','<p>'+r['interpretation']+'</p><p>'+r['label_check']+'</p><img src="case_'+str(r['case'])+'.png">']
(O/'Case_Review.html').write_text('\n'.join(p)+'</html>',encoding='utf-8')
(O/'Changes_For_XiaoZhao.txt').write_text('The six proposed primary cases are replaced by Chinese-English, Japanese-English and Korean-English examples so the presenting student can review and explain them. Selection is purposive, not claimed to be a purely random sample. There are three TP and three FP cases; both categories cover intersentential and intrasentential record labels, with high-confidence FPs. The earlier Filipino especially FP was rejected as a suspected silver-label error. Local boundaries were inspected by the assistant, but translations and annotation suitability still require human confirmation. mBERT comparisons remain unavailable. Use the new case_ids.txt, not the previous IDs. Original full-test aggregate metrics are unchanged.\n',encoding='utf-8')
print(pd.DataFrame(rows)[['case','category','id','word_idx','sw_prob','dur_true','dur_pred']].to_string(index=False))
