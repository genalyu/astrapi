"""Shared multimodal inputs and constrained response distribution for Qwen3.8."""

import base64, io, json
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

TEMP = 0.8
TOP_P = 0.95
PREFIX = '{"anchors":['


def load(path, device):
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    policy = Qwen3_5ForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": device},
        local_files_only=True,
        attn_implementation="sdpa",
    )
    return processor, policy


def inputs(proc, packet, device):
    images = [
        Image.open(io.BytesIO(base64.b64decode(i))).convert("RGB")
        for i in packet["images"]
    ]
    content = [dict(type="image") for _ in images] + [
        dict(type="text", text=packet["prompt"])
    ]
    prompt = (
        proc.apply_chat_template(
            [dict(role="user", content=content)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        + PREFIX
    )
    return proc(text=prompt, images=images, return_tensors="pt").to(device)


class Grammar:
    """Constrain numeric JSON rows; keep the exact sampled nucleus for replay."""

    def __init__(self, tokenizer, device):
        import regex

        self.tok = tokenizer
        n = r"-?(?:0|[1-9][0-9]{0,2})(?:\.[0-9]{1,4})?"
        row = r"\[" + ",".join([n] * 7) + r"\]"
        self.pattern = regex.compile(row + "(?:," + row + r")*\]\}")
        vocab = tokenizer.get_vocab()
        self.text = [s for s in vocab if regex.fullmatch(r"[0-9.,\[\]}\-]{1,5}", s)]
        self.ids = torch.tensor([vocab[s] for s in self.text], device=device)
        self.history = []
        self.prefix = ""
        self.last = None

    def __call__(self, input_ids, scores):
        if self.last is not None:
            self.prefix += self.tok.decode(input_ids[0, -1:])
        self.last = True
        valid = [
            j
            for j, s in enumerate(self.text)
            if self.pattern.fullmatch(self.prefix + s, partial=True)
        ]
        # Reserve enough tokens to finish the current row and close JSON.
        # Never drop generated tokens or train on a repaired response.
        if len(self.history) >= 1450:
            valid = [j for j in valid if "]," not in (self.prefix[-1:] + self.text[j])]
        choices = self.ids[valid]
        logits = scores[0, choices].float() / TEMP
        z, order = logits.sort(descending=True)
        prob = z.softmax(0)
        keep = prob.cumsum(0) - prob < TOP_P
        ids = choices[order[keep]]
        values = z[keep]
        self.history.append((ids, values.log_softmax(0)))
        out = torch.full_like(scores, -torch.inf)
        out[0, ids] = values.to(out.dtype)
        return out


@torch.inference_mode()
def sample(proc, policy, packet, seed):
    torch.manual_seed(seed)
    data = inputs(proc, packet, policy.device)
    tok = proc.tokenizer
    rule = Grammar(tok, policy.device)
    stop = [int(k) for k, s in zip(rule.ids.tolist(), rule.text) if s.endswith("}")]
    seq = policy.generate(
        **data,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        max_new_tokens=1536,
        eos_token_id=stop,
        pad_token_id=tok.pad_token_id,
        logits_processor=[rule],
        use_cache=True,
    )
    ids = seq[0, data.input_ids.shape[1] :].tolist()
    reply = json.loads(PREFIX + tok.decode(ids))
    support = []
    old = []
    for token, (idx, z) in zip(ids, rule.history, strict=True):
        mask = idx.tolist()
        support.append(mask)
        old.append(z.tolist()[mask.index(token)])
    return dict(anchors=reply["anchors"], ids=ids, support=support, old=old)


def response_logps(proc, policy, turn, device):
    data = inputs(proc, turn["packet"], device)
    ids = torch.tensor([turn["ids"]], device=device)
    n = ids.size(1)
    data["input_ids"] = torch.cat([data.input_ids, ids], 1)
    for name, value in [
        ("attention_mask", 1),
        ("mm_token_type_ids", 0),
        ("token_type_ids", 0),
    ]:
        if name in data:
            data[name] = torch.nn.functional.pad(data[name], (0, n), value=value)
    logits = policy(**data, use_cache=False, logits_to_keep=n + 1).logits[0, :-1]
    width = max(map(len, turn["support"]))
    allowed = torch.tensor(
        [s + [-1] * (width - len(s)) for s in turn["support"]], device=device
    )
    selected = (
        logits.gather(1, allowed.clamp_min(0))
        .float()
        .masked_fill(allowed < 0, -torch.inf)
    )
    return logits.gather(1, ids.T).flatten().float() / TEMP - torch.logsumexp(
        selected / TEMP, 1
    )
