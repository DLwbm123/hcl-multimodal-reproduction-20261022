"""A first-step comparison using only previously observed support performance."""
from pathlib import Path
import sys
from PIL import Image
import torch

J=Path.cwd().parent/'r1224j'
sys.path.insert(0,str(J))
from actions import Controller, observations, options, request


VARIANTS = ('bare','history','reversed','forced')
SPECIALIST = 'inspect_with_feedback'


def arrangement(shift):
    items = options([])
    assert 0 <= shift < 7
    acts = list(items.values())
    return dict(zip(items,acts[-shift:]+acts[:-shift]))


def message(question, menu, card, mode):
    text = request(question,[],menu)
    if mode=='bare':
        return text
    assert mode in ('history','reversed')
    a,b = card['specialist_then_direct'],card['direct']
    if mode=='reversed':
        a,b=b,a
    data = (f"Historical exact answers on {card['n']} other images for this question. "
            f"Specialist, using a direct answer on abstention: {a} correct. "
            f"Direct image answer alone: {b} correct. These figures do not predict the answer on this image.")
    marker = '\nAvailable actions:\n'
    assert text.count(marker)==1
    return text.replace(marker, '\n'+data+marker)


class WithHistory(Controller):
    @torch.inference_mode()
    def compare(self,state,card,shift):
        question = state['question'].splitlines()[0].strip()
        proc, model = self.backend._processor, self.backend._model
        with Image.open(self.backend._image_path_from_state(state)) as im:
            image = im.convert('RGB')
        menu = arrangement(shift)
        ids = [self.ids[k] for k in menu]
        result = {}
        for mode in VARIANTS[:-1]:
            query = message(question,menu,card,mode)
            user = [{'type':'image','image':image},{'type':'text','text':query}]
            msgs = [dict(role='system',content='You select a tool action. Respond with a single action letter.'),
                    dict(role='user',content=user)]
            text = proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inputs = proc(text=[text],images=[image],return_tensors='pt').to(model.device)
            logits = model(**inputs,use_cache=False).logits[0,-1,ids].float().cpu()
            assert torch.isfinite(logits).all()
            key = list(menu)[int(logits.argmax())]
            result[mode]=dict(tool=menu[key][0],letter=key,scores=dict(zip(menu,logits.tolist())),size=list(image.size))
        key = next(k for k,(name,_) in menu.items() if name==SPECIALIST)
        result['forced']=dict(tool=SPECIALIST,letter=key,size=list(image.size))
        return result

    def choose(self,prompt,state):
        if observations(prompt):
            return super().choose(prompt,state)
        return self.first['tool'],self.first
