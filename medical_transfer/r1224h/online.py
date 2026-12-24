"""Compile visual readouts once. Query routines never take evaluation labels or ids."""
from dataclasses import dataclass
import numpy as np
from memory import unit, score, calibrate, margin
from toolspec import NAMES, FALLBACK
from queries import QUESTIONS


@dataclass(frozen=True)
class Readout:
    center: np.ndarray
    coef: np.ndarray
    bias: np.ndarray
    answers: tuple
    threshold: float | None

    @classmethod
    def fit(cls, X, labels):
        vocab = tuple(sorted(set(labels)))
        if len(vocab) < 2 or len(X) != len(labels):
            raise ValueError('Feedback must include paired images and multiple classes')
        Y = np.eye(len(vocab))[[vocab.index(a) for a in labels]]
        center = X.mean(0)
        x = unit(X - center)
        bias = Y.mean(0)
        dual = np.linalg.solve(x @ x.T + 0.1 * np.eye(len(X)), Y - bias)
        cut = calibrate(X, Y)['threshold']
        head = cls(center, x.T @ dual, bias, vocab, cut)
        expected = score(X, Y, X)[0]
        got = head.predict_scores(X)
        size = sum(a.nbytes for a in (head.center, head.coef, head.bias))
        stats = dict(features_bytes=X.nbytes, parameters_bytes=size,
                     classes=len(vocab), dimension=X.shape[1], rows=len(X),
                     max_error=float(np.abs(got - expected).max()),
                     discrepancies=int((expected.argmax(1) != got.argmax(1)).sum()))
        return head, stats

    def predict_scores(self, z):
        return unit(z - self.center) @ self.coef + self.bias

    def __call__(self, z):
        s = self.predict_scores(z.reshape(1, -1))
        gap = float(margin(s)[0])
        return dict(answer=self.answers[int(s[0].argmax())], margin=gap,
                    reliable=self.threshold is not None and gap >= self.threshold)


TOOLS = (*NAMES, FALLBACK)
LETTERS = 'ABCDEFGHI'
DESCRIPTIONS = (*QUESTIONS, 'Other requests, including those that cannot be answered by any exact specialist capability.')
SYSTEM = 'You choose the most suitable tool for a user request. Return only the letter of that tool.'


def letter_prompt(question):
    entries = '\n'.join(f'{key}. {name} — {desc}' for key, name, desc in zip(LETTERS, TOOLS, DESCRIPTIONS))
    return ('Select the one tool that answers the request exactly. Different wording is allowed. '
            'If no specialist can answer it, choose the general tool. Do not answer the question.\n'
            + entries + '\nUser request:\n' + question + '\nTool letter:')


class ShortActions:
    """The label space is the list of executable actions, never a list of answers."""
    def __init__(self, model, processor):
        self.model = model
        self.processor = processor
        codes = [processor.tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
        assert len(codes) == len(TOOLS) == len(DESCRIPTIONS)
        assert all(len(c) == 1 for c in codes)
        self.tokens = [c[0] for c in codes]
        assert len(set(self.tokens)) == len(self.tokens)

    def __call__(self, question):
        import torch
        p = self.processor
        messages = [dict(role='system', content=SYSTEM), dict(role='user', content=letter_prompt(question))]
        text = p.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = p(text=[text], return_tensors='pt').to(self.model.device)
        with torch.inference_mode():
            logits = self.model(**inputs, use_cache=False).logits[0, -1, self.tokens]
            return TOOLS[int(logits.argmax().item())]


class Online:
    """Each callback executes its action. No answer or action caches."""
    def __init__(self, heads, encode, json_route, short_route, direct, graph):
        assert tuple(heads) == NAMES
        self.heads = heads
        self.encode = encode
        self.json_route = json_route
        self.short_route = short_route
        self.direct = direct
        self.graph = graph

    def answer(self, arm, v):
        if arm not in ('gn', 'direct', 'guard', 'json', 'compact'):
            raise ValueError('unknown arm')
        selected = None
        visual = None
        if arm in ('guard', 'json', 'compact'):
            route = self.short_route if arm == 'compact' else self.json_route
            selected = route(v['question'])
            if selected in self.heads:
                visual = self.heads[selected](self.encode(v['image']))
                if arm != 'guard' or visual['reliable']:
                    return dict(answer=visual['answer'], selected=selected, path='visual', visual=visual, failed=False)
        if arm in ('gn', 'guard'):
            answer, failed = self.graph(v)
            path = 'gn'
        else:
            answer, failed = self.direct(v), False
            path = 'direct'
        return dict(answer=answer, selected=selected, path=path, visual=visual, failed=failed)
