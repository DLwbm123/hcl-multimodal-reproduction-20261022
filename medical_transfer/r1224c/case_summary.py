"""Print selected categorical evidence locally, excluding identifiers and image paths."""
import json
from pathlib import Path
d=json.loads(Path('private_cases.json').read_text())
for arm,examples in d.items():
    print(arm)
    for k,z in examples.items():
        seq=z if isinstance(z,list) else [z]
        for x in seq:
            allowed=(x['question'][:45],x['before'][:60],x['truth'][:40],x['memory'][:40],x['majority'][:40],round(x['margin'],3))
            print(k,allowed)
