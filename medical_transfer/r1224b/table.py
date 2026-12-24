"""Build aggregate report text from scored episode counts (no patient data)."""
from pathlib import Path
import json
def fmt(i,n):return f"{i}/{n}（{100*i/n:.1f}%）"
def ci(c):return '['+', '.join(f'{100*x:+.1f}' for x in c)+']'
d=json.loads(Path('result.json').read_text());a=d['total'];n=a['n'];p=a['correct']['policy']
names=dict(gn='原 GN',small='每题干 24 条反馈',policy='每题干 96 条反馈',small_memory='小库一律采用',memory='大库一律采用',knn='同库 5 近邻',prior='同题干多数答案',shuffled='打乱反馈的视觉读出')
titles=['异常类型','息肉数量','器械数量','器械类型','检查类型','息肉类型','异常数量','是否易检出']
s=['| 策略 | 答对 | 主策略相对该项改对 / 改错 | 差值及配对区间，百分点 |','|---|---:|---:|---:|']
for k,title in names.items():
    v=a['correct'][k];b=a['paired'].get(k)
    comparison="— | —" if not b else f"{b['gain']} / {b['harm']} | {100*(p-v)/n:+.1f} {ci(b['ci'])}"
    s.append(f"| {title} | {fmt(v,n)} | {comparison} |")
s+=['','| 问题（各 32 条） | 原 GN | 小库策略 | 大库策略 | 纯大库 | 多数答案 | 5 近邻 | 大库早退 |','|---|---:|---:|---:|---:|---:|---:|---:|']
for title,b in zip(titles,d['tasks']):
    s.append('| '+title+' | '+' | '.join(str(b['correct'][k]) for k in ('gn','small','policy','memory','prior','knn'))+f" | {b['early']} |")
s+=['',f"大库策略直接返回 {a['early']} 题，其中答对 {a['early_correct']} 题，原 GN 在这些输入上答对 {a['gn_on_early']} 题。其余 {n-a['early']} 题走原 GN，答对 {p-a['early_correct']}。题干内随机选取相同数量的输入直接返回，期望答对 {a['random_expected']:.2f} 题。原 GN 流程失败 {a['gn_failures']} 题，均计入总数。"]
g=a['calls'];h=a['tools']
s+=['',f"以独立部署估算，语言模型生成次数从 {g['gn']} 降至 {g['policy']}，原图内工具从 {h['gn']} 降至 {h['policy']} 次，另需 {n} 次视觉编码与外部读出。为保留同例对照，实验实际运行了全部原图。没有实测上述策略的端到端加速。"]
print('\n'.join(s))
