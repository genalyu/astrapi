"""Single GPU owner. Admit requests between tokens and compact hybrid caches on exit."""

import json, queue, threading, time, traceback
from concurrent.futures import Future
from types import SimpleNamespace
import torch
from .policy import Grammar, inputs, TEMP, TOP_P, PREFIX


def join(cache, other):
    n, m = cache.get_seq_length(), other.get_seq_length()
    for a, b in zip(cache.layers, other.layers, strict=True):
        if hasattr(a, "conv_states"):
            for k in ("conv_states", "recurrent_states"):
                setattr(a, k, torch.cat((getattr(a, k), getattr(b, k))))
        else:
            for k in ("keys", "values"):

                def pad(x):
                    return torch.nn.functional.pad(
                        x, (0, 0, max(n, m) - x.shape[-2], 0)
                    )

                setattr(a, k, torch.cat((pad(getattr(a, k)), pad(getattr(b, k)))))
    return cache


def compact(cache, rows, length):
    for a in cache.layers:
        if hasattr(a, "conv_states"):
            for k in ("conv_states", "recurrent_states"):
                setattr(a, k, getattr(a, k)[rows].clone())
        else:
            for k in ("keys", "values"):
                setattr(a, k, getattr(a, k)[rows, :, -length:].contiguous())
    return cache


class Decoder:
    def __init__(self, proc, model, refresh, slots):
        self.proc, self.model, self.refresh, self.slots = proc, model, refresh, slots
        self.version = 0
        self.q = queue.Queue()
        self.rule = Grammar(proc.tokenizer, model.device)
        self.choices = {}
        self.tokens = dict(zip(self.rule.ids.tolist(), self.rule.text))
        threading.Thread(target=self.loop, daemon=True).start()

    def submit(self, step, packet=None, seed=None, publish=None):
        f = Future()
        events = queue.Queue() if publish else None
        if publish:
            f.add_done_callback(lambda _: events.put(None))
        self.q.put(
            SimpleNamespace(
                f=f,
                events=events,
                offset=0,
                cursor=0,
                step=step,
                packet=packet,
                seed=seed,
                start=time.monotonic(),
            )
        )
        if publish:
            try:
                while (row := events.get()) is not None:
                    publish(row)
            except OSError:
                f.cancel()
                raise
        return f.result()

    def draw(self, r, scores):
        # Completed rows all leave the parser in the same state.
        tail = r.text.rsplit("],", 1)[-1]
        key = (tail.count(","), tail.rsplit(",", 1)[-1], len(r.ids) >= 1450)
        if key not in self.choices:
            js = [
                j
                for j, t in enumerate(self.rule.text)
                if self.rule.pattern.fullmatch(r.text + t, partial=True)
                and not (key[-1] and "]," in r.text[-1:] + t)
            ]
            self.choices[key] = self.rule.ids[js]
        choices = self.choices[key]
        z, order = (scores[choices].float() / TEMP).sort(descending=True)
        p = z.softmax(0)
        keep = p.cumsum(0) - p < TOP_P
        ids = choices[order[keep]]
        logp = z[keep].log_softmax(0)
        j = torch.multinomial(logp.exp(), 1, generator=r.rng).item()
        support = ids.tolist()
        token = support[j]
        r.ids.append(token)
        r.support.append(support)
        r.old.append(logp[j].item())
        r.text += self.tokens[token]
        if r.events is not None and "]" in self.tokens[token]:
            # A tokenizer piece may close the row and open the next one.
            end = r.text.find("]", r.cursor)
            if end >= 0:
                start = r.text.find("[", r.cursor, end)
                if start >= 0:
                    row = json.loads(r.text[start : end + 1])
                    if len(row) != 7:
                        raise ValueError("invalid row")
                    r.events.put(
                        dict(
                            anchor=row,
                            ids=r.ids[r.offset :],
                            support=r.support[r.offset :],
                            old=r.old[r.offset :],
                        )
                    )
                    r.offset = len(r.ids)
                    r.cursor = end + 1
        if r.text.endswith("}"):
            rows = json.loads(PREFIX + r.text)["anchors"]
            print(
                "complete",
                r.seed,
                time.monotonic() - r.start,
                len(r.ids),
                r.paired,
                flush=True,
            )
            if not r.f.cancelled():
                r.f.set_result(
                    len(rows)
                    if r.events is not None
                    else dict(anchors=rows, ids=r.ids, support=r.support, old=r.old)
                )
        elif len(r.ids) >= 1536:
            raise ValueError("Incomplete JSON")

    @torch.inference_mode()
    def loop(self):
        active = []
        cache = None
        device = self.model.device
        while True:
            r = None
            try:
                while len(active) < self.slots:
                    try:
                        r = self.q.get(block=not active)
                    except queue.Empty:
                        break
                    if r.step != self.version:
                        if active or r.step < self.version:
                            r.f.set_exception(ValueError("version mismatch"))
                            continue
                        self.refresh(self.model, r.step)
                        self.version = r.step
                    if r.packet is None:
                        r.f.set_result(self.version)
                        continue
                    data = inputs(self.proc, r.packet, device)
                    out = self.model(**data, use_cache=True, logits_to_keep=1)
                    r.length = data.input_ids.size(1)
                    r.delta = int(out.rope_deltas.item())
                    r.rng = torch.Generator(device=device).manual_seed(r.seed)
                    r.ids, r.support, r.old, r.text, r.paired = [], [], [], "", 0
                    self.draw(r, out.logits[0, -1])
                    if not r.f.done():
                        cache = (
                            join(cache, out.past_key_values)
                            if active
                            else out.past_key_values
                        )
                        active.append(r)
                    del out, data
                if not active:
                    continue
                width = max(x.length for x in active)
                mask = None
                if any(x.length != width for x in active):
                    mask = torch.arange(width + 1, device=device)[
                        None, :
                    ] >= torch.tensor(
                        [[width - x.length] for x in active], device=device
                    )
                pos = torch.tensor(
                    [[x.length + x.delta] for x in active], device=device
                )
                ids = torch.tensor([[x.ids[-1]] for x in active], device=device)
                h = self.model.model.language_model(
                    input_ids=ids,
                    position_ids=pos[None].expand(3, -1, -1),
                    attention_mask=mask,
                    past_key_values=cache,
                    use_cache=True,
                )
                logits = self.model.lm_head(h.last_hidden_state[:, -1])
                del h
                for i, x in enumerate(active):
                    x.length += 1
                    x.paired += len(active) > 1
                    if not x.f.cancelled():
                        self.draw(x, logits[i])
                live = [i for i, x in enumerate(active) if not x.f.done()]
                if not live:
                    cache = None
                elif len(live) < len(active):
                    compact(cache, live, max(active[i].length for i in live))
                active = [active[i] for i in live]
            except Exception as exc:
                traceback.print_exc()
                for x in [*active, r]:
                    if x and not x.f.done():
                        x.f.set_exception(RuntimeError(str(exc)))
                active = []
                cache = None
