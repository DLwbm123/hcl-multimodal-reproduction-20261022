"""One image-conditioned action selection, plus argument generation only for box tools."""
import json
from PIL import Image
import torch


MENU = {
    'A': ('inspect_with_feedback', 'Ask the specialist for this exact question. It examines this image using corrected previous examples. It can return a short answer or abstain.'),
    'B': ('answer_visual_question', 'Ask a general visual assistant to answer the question from the entire image.'),
    'C': ('classify_image', 'Classify the image using categories given in the question.'),
    'D': ('localize_region', 'Return coordinates of a target region in the format requested by the question.'),
    'E': ('analyze_image_quality', 'Measure whole-image brightness and contrast statistics.'),
    'F': ('inspect_region', 'Crop one rectangle to examine a local detail and ask the question there.'),
    'G': ('segmentation', 'Get a proposed foreground mask in a rectangle using image color and contrast.'),
    'H': ('finish', 'Send the observations to the final answerer without requesting another tool.'),
}


def observations(prompt):
    section=prompt.split('\nOBSERVATIONS:\n',1)[1].split('\nACTION CONTRACT:\n',1)[0]
    return json.loads(section)


def options(obs):
    used={z['tool'] for z in obs}
    return {letter:pair for letter,pair in MENU.items()
            if pair[0] not in used and (obs or pair[0]!='finish')}


def request(q,obs,opts):
    menu='\n'.join(f'{letter}. {desc}' for letter,(_,desc) in opts.items())
    return ('Choose the most useful next action for this user question. The tool observations refer to '
            'the current image. Consider whether you have sufficient information to finish. Return only '
            'the letter of one of the available actions. Do not answer the question.\n'
            'User question: '+q+'\nObservations: '+json.dumps(obs,ensure_ascii=False)+
            '\nAvailable actions:\n'+menu+'\nAction letter:')


class Controller:
    def __init__(self,backend):
        self.backend=backend
        p=backend._processor
        tokens={letter:p.tokenizer.encode(letter,add_special_tokens=False) for letter in MENU}
        assert all(len(x)==1 for x in tokens.values())
        self.ids={k:v[0] for k,v in tokens.items()}
        assert len(set(self.ids.values()))==len(MENU)

    @torch.inference_mode()
    def choose(self,prompt,state):
        obs=observations(prompt)
        opts=options(obs)
        q=state['question'].splitlines()[0].strip()
        model=self.backend._model
        proc=self.backend._processor
        with Image.open(self.backend._image_path_from_state(state)) as im:
            image=im.convert('RGB')
        user=[{'type':'image','image':image},{'type':'text','text':request(q,obs,opts)}]
        msgs=[dict(role='system',content='You select a tool action. Respond with a single action letter.'),
              dict(role='user',content=user)]
        text=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        batch=proc(text=[text],images=[image],return_tensors='pt').to(model.device)
        ids=[self.ids[k] for k in opts]
        logits=model(**batch,use_cache=False).logits[0,-1,ids].float().cpu()
        if not torch.isfinite(logits).all():
            raise ValueError('Non-finite action score')
        key=list(opts)[int(logits.argmax())]
        return opts[key][0],dict(letter=key,scores=dict(zip(opts,logits.tolist())),size=list(image.size))


def assemble(name,state,choice,generate_box,retry):
    q=state['question'].splitlines()[0].strip()
    if name=='finish':
        return json.dumps({'finish':True})
    if name in ('inspect_with_feedback','analyze_image_quality'):
        args={}
    elif name in ('answer_visual_question','classify_image','localize_region'):
        args={'instruction':q}
    else:
        assert name in ('inspect_region','segmentation')
        w,h=choice['size']
        prompt=(f'Select one relevant rectangle for {name} given the current question: '+q+
            f'\nImage size {w} by {h}. Respond only with a JSON array [x1,y1,x2,y2] of integer pixel bounds. '
            f'Require 0 <= x1 < x2 <= {w} and 0 <= y1 < y2 <= {h}.')
        if retry:
            prompt+='\nThe preceding action failed validation. Return a valid four-integer rectangle.'
        value=generate_box(prompt)
        try:
            coords=json.loads(value)
        except ValueError:
            coords=None
        args={'bbox':coords}
        if name=='inspect_region':
            args['question']=q
    return json.dumps({'tool':name,'arguments':args},ensure_ascii=False)
