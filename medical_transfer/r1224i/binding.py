"""Keep the request that owns a lookup separate from model-edited text."""
from dataclasses import dataclass
from pathlib import Path
import json, sys

ORIGIN = Path.cwd().parent/'agent_visual_20261115'
sys.path.insert(0,str(ORIGIN/'code'))
from episodic import references


def read(p):
    return json.loads(Path(p).read_text())


def lines(p):
    with Path(p).open() as f:
        yield from map(json.loads, f)


def ids(refs):
    return [r['source_id'] for r in refs]


@dataclass(frozen=True)
class Request:
    task_id: str
    question: str
    image: str

    def lookup(self, state, records, registry):
        paths = [x['path'] for x in state['task_context']['files'] if x['type']=='image']
        if (state['internal_sample_id'] != self.task_id or len(paths)!=1
                or Path(paths[0]).resolve()!=Path(self.image).resolve()):
            raise ValueError('reference lookup does not belong to this request')
        return references(records, registry, self.question, self.task_id)


def history():
    learned = read(ORIGIN/'fresh/private_final_state.json')
    train = read(ORIGIN/'private_learning.json')['train']
    registry = {str(x['task_id']):dict(question=x['question'],image=x['image']) for x in train}
    assert len(registry) == 24
    return learned, registry


def build_plan():
    state, registry = history()
    raw = state['memory']['raw']
    folder = ORIGIN/'confirm_GN'
    previous = {v['query_id']:v for v in lines(folder/'private_retrieval_audit.jsonl')}
    traces = {x['prediction']['task_id']:x['prediction']['trace']
              for x in lines(folder/'private_predictions.jsonl')}
    rows = read(ORIGIN/'private_confirmation.json')
    assert len(previous)==len(traces)==len(rows)==100
    audit = dict(total=100, matched=0, original=0, bound=0, changed=0)
    plan=[]
    for index,x in enumerate(rows):
        k=x['task_id']
        visible=json.JSONDecoder().raw_decode(traces[k]['prompt'].split('[MODEL_VISIBLE_INPUT]',1)[1].lstrip())[0]
        edited=next(y['content'] for y in visible['evidence']['items'] if y['modality']=='text')
        old=ids(references(raw,registry,edited,k))
        assert old==previous[k]['source_ids'] and len(old)==previous[k]['reference_count']
        new=ids(references(raw,registry,x['question'],k))
        audit['matched']+=1
        audit['original']+=int(bool(old))
        audit['bound']+=int(bool(new))
        if new!=old:
            audit['changed']+=1
            v={key:x[key] for key in ('id','question','image','visible_context','task_id','task_name','task_type','split')}
            plan.append(dict(index=index,input=v,old=old,new=new))
    return audit,plan


if __name__=='__main__':
    print(build_plan()[0])
