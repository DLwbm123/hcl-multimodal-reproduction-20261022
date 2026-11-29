"""Text-only Qwen scoring at the branch points of the fixed JSON grammar."""
import os
import re
from unittest.mock import patch

import torch
from torch.nn.functional import linear
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from peft.tuners.lora import model as lora_backend
from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

from diagnostic_env import ACTIONS, encode


class Policy:
    def __init__(self):
        root = os.environ["MODEL_ROOT"]
        self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, padding_side="left")
        self.base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            root, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            local_files_only=True, device_map={"": 0},
        )
        self.base.requires_grad_(False)
        targets = [name for name, layer in self.base.named_modules()
                   if isinstance(layer, torch.nn.Linear)
                   and re.fullmatch(r"model\.(?:language_model\.)?layers\.\d+\.self_attn\.[qkvo]_proj", name)]
        assert len(targets) == 4 * self.base.config.num_hidden_layers
        config = LoraConfig(r=16, lora_alpha=32, bias="none", lora_dropout=0.0,
                            target_modules="(?:" + "|".join(map(re.escape, targets)) + ")")
        with patch.object(lora_backend, "is_bnb_available", return_value=False), \
                patch.object(lora_backend, "is_bnb_4bit_available", return_value=False):
            self.model = get_peft_model(self.base, config)
        self.model.eval()
        self.trainable = tuple(param for param in self.model.parameters() if param.requires_grad)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        sequences = [tuple(self.tokenizer.encode(encode(action), add_special_tokens=False)) +
                     (self.tokenizer.eos_token_id,) for action in ACTIONS]
        next_tokens = {}
        for sequence in sequences:
            for step, token in enumerate(sequence):
                next_tokens.setdefault(sequence[:step], set()).add(token)
        self.prefixes = tuple(prefix for prefix, options in next_tokens.items() if len(options) > 1)
        self.options = tuple(torch.tensor(sorted(next_tokens[prefix]), device="cuda")
                             for prefix in self.prefixes)
        self.paths = tuple(
            tuple((index, sorted(next_tokens[prefix]).index(sequence[len(prefix)]))
                  for index, prefix in enumerate(self.prefixes) if sequence[:len(prefix)] == prefix)
            for sequence in sequences
        )
        assert len(set(sequences)) == len(ACTIONS) and all(self.paths)

    def prefix(self, episode):
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": episode.prompt()}],
                                                 tokenize=False, add_generation_prompt=True)
        return tuple(self.tokenizer.encode(text, add_special_tokens=False))

    def scores(self, states):
        # Evaluating shared branch prefixes reproduces the prior constrained scorer's
        # forced-token probabilities without materializing a full-vocabulary tensor.
        rows = [list(prompt + prefix) for prompt, _ in states for prefix in self.prefixes]
        batch = self.tokenizer.pad({"input_ids": rows}, return_tensors="pt").to("cuda")
        positions = batch.attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
        hidden = self.base.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                                 position_ids=positions.unsqueeze(0).expand(3, -1, -1),
                                 use_cache=False, return_dict=True).last_hidden_state[:, -1]
        weight = self.base.lm_head.weight
        n = len(self.prefixes)
        result = []
        for index, (_, legal) in enumerate(states):
            branch_dist = [
                linear(hidden[index * n + j], weight.index_select(0, options)).float().log_softmax(0)
                for j, options in enumerate(self.options)
            ]
            joint = torch.stack([
                torch.stack([branch_dist[j][k] for j, k in self.paths[action]]).sum()
                for action in legal
            ])
            result.append(joint.log_softmax(0))
        return result

    def save(self, path):
        self.model.save_pretrained(path, selected_adapters=["default"])
        assert get_peft_model_state_dict(self.model)
