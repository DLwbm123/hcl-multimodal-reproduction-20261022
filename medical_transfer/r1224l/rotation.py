"""Rotate only descriptions. Align scores by action identity before averaging."""
from pathlib import Path
import sys
import torch
from PIL import Image

J = Path.cwd().parent / 'r1224j'
sys.path.insert(0, str(J))
from actions import Controller, observations, options, request


def rotate(items):
    letters = list(items)
    values = list(items.values())
    assert len(letters) == len({v[0] for v in values}) == 7
    return [dict(zip(letters, values[-i:] + values[:-i])) for i in range(7)]


def combine(orders, sequence):
    table = {name: [] for name, desc in orders[0].values()}
    decisions = []
    ties = 0
    for order, row in zip(orders, sequence, strict=True):
        assert list(order) == list(row)
        best = max(row.values())
        ties += int(sum(v == best for v in row.values()) > 1)
        decisions.append(order[max(row, key=row.get)][0])
        for k, (name, _) in order.items():
            table[name].append(row[k])
    mean = {name: sum(scores) / 7 for name, scores in table.items()}
    winner = min(mean, key=lambda name: (-mean[name], name))
    return dict(selected=winner, mean=mean, decisions=decisions,
                mean_tie=sum(v == mean[winner] for v in mean.values()) > 1,
                ties=ties, original=sequence[0])


class Balanced(Controller):
    @torch.inference_mode()
    def decide(self, state, obs):
        q = state['question'].splitlines()[0].strip()
        with Image.open(self.backend._image_path_from_state(state)) as im:
            image = im.convert('RGB')
        proc = self.backend._processor
        model = self.backend._model
        orders = rotate(options(obs))
        sequence = []
        for order in orders:
            user = [{'type': 'image', 'image': image},
                    {'type': 'text', 'text': request(q, obs, order)}]
            msgs = [dict(role='system', content='You select a tool action. Respond with a single action letter.'),
                    dict(role='user', content=user)]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            batch = proc(text=[text], images=[image], return_tensors='pt').to(model.device)
            ids = [self.ids[k] for k in order]
            logits = model(**batch, use_cache=False).logits[0,-1,ids].float().cpu()
            if not torch.isfinite(logits).all():
                raise ValueError('Non-finite action score')
            sequence.append(dict(zip(order, logits.tolist())))
        result = combine(orders, sequence)
        result['size'] = list(image.size)
        return result

    def choose(self, prompt, state):
        row = self.decide(state, observations(prompt))
        return row['selected'], row
