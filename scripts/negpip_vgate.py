"""NegPiP without extra tokens, for the DiT models of Forge Neo: Anima, Z-Image, MOSS-Image.

The other way takes (word:-1) out of the prompt, encodes it on its own, appends it to the
conditioning and turns its Value around. A token on its own weighs far more in these models
than one in the middle of a sentence, so two or three words were enough to wreck the picture.

Here the word stays where it is. Query and Key are left alone, and with them the attention
map. Only the Value of its tokens changes: it is moved along the line from the mean of the
other words, by the weight as it is written. At -1 the word is subtracted as much as it would
have added, at 1.5 it adds half as much again.

This file is loaded by every web-ui, but only used where Forge Neo runs one of these models.
"""
import re
import sys
import unicodedata

import torch
from modules import prompt_parser

NUMBER = r"[+-]?(?:\d+\.?\d*|\.\d+)"
# escaped brackets are part of the word
WEIGHTED = re.compile(rf"\(((?:[^(:)\\]|\\.)*):\s*({NUMBER})\s*\)")

# A weighted word is kept between two private characters while the prompt goes through the
# parsers of the web-ui. The first one says which weight it has
FIRST, LAST, END = 0xE000, 0xF8FE, "\uf8ff"
MARKS = re.compile("[\ue000-\uf8ff]")


def mark(text, positive=False):
    """(text with the marks, weights). The brackets and the numbers are gone from it.
    positive: take (word:1.3) as well, not only what has a minus."""
    weights = []

    def replace(found):
        word, weight = found[1].strip(), float(found[2])
        minus = found[2].startswith("-")
        if not word or word == "BREAK" or not (minus or positive) or FIRST + len(weights) > LAST:
            return found[0]
        weights.append(weight)
        return chr(FIRST + len(weights) - 1) + word + END

    return WEIGHTED.sub(replace, MARKS.sub("", text)), weights


def unmark(text):
    return MARKS.sub("", text)


def spans_of(text, weights, current=None):
    """(plain text, [(start, end, weight), ...], the weight still open at the end)"""
    plain, spans, start = [], [], 0
    for char in text:
        if char == END or FIRST <= ord(char) <= LAST:
            if current is not None and len(plain) > start:
                spans.append((start, len(plain), current))
            current, start = None if char == END else weights[ord(char) - FIRST], len(plain)
        else:
            plain.append(char)
    if current is not None and len(plain) > start:
        spans.append((start, len(plain), current))
    return "".join(plain), spans, current


class Unknown(Exception):
    """The tokens of a prompt cannot be told, so this way does not work."""


def tokens_with_offsets(tokenizer, text):
    """[(start, end), ...] in characters, for each token of the text."""
    if getattr(tokenizer, "is_fast", False):
        pairs = [tuple(pair) for pair in tokenizer(text, return_offsets_mapping=True)["offset_mapping"]]
        # T5 has a token for the space in front of a word, and gives it the first letter
        return [(start, start) if following[0] == start and following[1] > start else (start, end)
                for (start, end), following in zip(pairs, pairs[1:] + [(-1, -1)])]

    # The slow tokenizer of Qwen writes every byte as one character
    if unicodedata.normalize("NFC", text) != text:
        raise Unknown("the text is not in its normal form")
    special = set(tokenizer.all_special_tokens) | set(getattr(tokenizer, "added_tokens_encoder", ()))
    sizes = [len(token.encode("utf-8")) if token in special else len(token)
             for token in tokenizer.convert_ids_to_tokens(tokenizer(text)["input_ids"])]
    owner = [i for i, char in enumerate(text) for _ in char.encode("utf-8")]
    if sum(sizes) != len(owner):
        raise Unknown("the tokens do not add up to the text")
    out, at = [], 0
    for size in sizes:
        out.append((owner[at], owner[at + size - 1] + 1) if size else (0, 0))
        at += size
    return out


class Plan:
    """What happens to the tokens of one prompt."""
    def __init__(self, length, changed, keep, from_end=False):
        self.length = length        # tokens of the conditioning
        self.changed = changed      # {token: weight}
        self.keep = keep            # the tokens whose mean is the reference
        self.from_end = from_end    # what comes in front may be longer than known here


def make_plan(tokens, weights, prompt, from_end=False):
    """tokens: the text of each, weights: the weight of each or None, prompt: its range"""
    content = [i for i in range(*prompt) if has_letters(tokens[i])]
    changed = {i: weights[i] for i in range(*prompt) if weights[i] is not None}
    if not changed:
        return None
    others = [i for i in content if i not in changed]
    if len(others) < 3:
        others = [i for i in content if changed.get(i, 1.0) > 0]
    # with nothing else in the prompt there is no mean, and the Value is multiplied as it is
    return Plan(len(tokens), changed, others, from_end)


def has_letters(text):
    return any(char.isalnum() for char in text)


def weight_at(spans, text, start, end):
    """The weight of the token there. Commas and brackets are left alone, unless the word is
    made of nothing else, as an emoji is."""
    for first, last, weight in spans:
        if start < last and end > first and (has_letters(text[start:end]) or not has_letters(text[first:last])):
            return weight
    return None


def plan_templated(engine, text, weights, from_end):
    """Z-Image and MOSS-Image: a chat template around the prompt, all in one piece."""
    from backend.text_processing._comfy import escape_important, unescape_important

    text = unescape_important(escape_important(unicodedata.normalize("NFC", text)))
    if from_end:
        text = text.strip() or " "
    head, tail = engine.llama_template.split("{}")
    plain, spans, _ = spans_of(text, weights)
    spans = [(first + len(head), last + len(head), weight) for first, last, weight in spans]
    whole = head + plain + tail
    offsets = tokens_with_offsets(engine.tokenizer.tokenizer, whole)
    inside = [i for i, (start, end) in enumerate(offsets) if end > len(head) and start < len(head) + len(plain)]
    if not inside:
        return None
    return make_plan([whole[start:end] for start, end in offsets],
                     [weight_at(spans, whole, start, end) for start, end in offsets], (inside[0], inside[-1] + 1), from_end)


def plan_anima(engine, text, weights):
    """Anima: the conditioning follows the tokens of T5, which come in pieces, one for
    each emphasis."""
    from backend.text_processing._comfy import escape_important, token_weights, unescape_important

    t5 = engine.t5_tokenizer
    text = escape_important(text)
    pieces = [text] if engine.emphasis.name == "None" else [piece for piece, _ in token_weights(text, 1.0)]
    tokens, found, current = [], [], None
    if t5.start_token is not None:
        tokens.append("")
        found.append(None)
    for piece in pieces:
        plain, spans, current = spans_of(unescape_important(piece), weights, current)
        if plain:
            offsets = tokens_with_offsets(t5.tokenizer, plain)
            for start, end in offsets[t5.tokens_start:-1 if t5.tokenizer_adds_end_token else None]:
                tokens.append(plain[start:end])
                found.append(weight_at(spans, plain, start, end))
    return make_plan(tokens, found, (0, len(tokens)))


def plan_prompt(kind, engine, text, weights):
    if not MARKS.search(text):
        return None
    if kind == "Anima":
        return plan_anima(engine, text, weights)
    return plan_templated(engine, text, weights, from_end=kind == "MOSS")


def split_rows(cond):
    """One (tokens, features) per prompt. A list, where the prompts differ in length.
    Anima has another axis of one, before or after the batch."""
    if cond is None:
        return []
    if isinstance(cond, dict):
        cond = cond["crossattn"]
    if torch.is_tensor(cond):
        return list(cond.reshape(-1, *cond.shape[-2:]))
    return [one.reshape(-1, one.shape[-1]) for one in cond]


def same_text(row, context):
    """Whether this row of the context was made from that conditioning. It may have another
    precision, padding at the end, or be repeated to the length of another prompt."""
    n = min(row.shape[0], context.shape[0])
    return row.shape[1:] == context.shape[1:] and torch.equal(row[:n].to(context), context[:n])


def steer(value, weight, keep):
    """value: (batch, heads, tokens, features), the others (batch, 1, tokens, 1)"""
    full = value.float()
    mean = (full * keep).sum(dim=2, keepdim=True)
    return torch.where(weight == 1.0, value, (mean + weight * (full - mean)).to(value.dtype))


class InPlace:
    def __init__(self, kind, engine, positive):
        self.kind = kind
        self.engine = engine
        self.positive = positive and kind != "Anima"  # Anima has an emphasis of its own
        self.plans = {}         # {(hires, positive prompt): [[(last step, Plan or None), ...], ...]}
        self.count = {}
        self.rows = {True: [], False: []}
        self.now = {True: [], False: []}
        self.models = []
        self.undo = []
        self.forget()

    def forget(self):
        self.context = None
        self.call = None        # (weight, keep) for the rows of the running call
        self.latent = (0, 0)
        self.length = 0

    ##### the prompts

    def read(self, prompts, positive, hires, steps):
        """Reads the weights and returns the prompts as the text encoder is to see them.
        Raises Unknown when the tokens cannot be told."""
        clean, plans, count = [], [], 0
        for prompt in prompts:
            marked, weights = mark(prompt, self.positive)
            clean.append(unmark(marked))
            parts = [marked]
            if positive:
                # what AND joins has a conditioning each
                order, flat, _ = prompt_parser.get_multicond_prompt_list([marked])
                parts = [flat[index] for index, _ in order[0]]
            for part in parts:
                schedule = [(last, plan_prompt(self.kind, self.engine, text, weights))
                            for last, text in prompt_parser.get_learned_conditioning_prompt_schedules([part], *steps)[0]]
                count = max([count] + [len(plan.changed) for _, plan in schedule if plan])
                plans.append(schedule)
        self.plans[hires, positive] = plans
        if not hires:
            self.count[positive] = count
        return clean

    @property
    def wanted(self):
        return any(plan for plans in self.plans.values() for schedule in plans for _, plan in schedule)

    def on_step(self, text_cond, text_uncond, step, hires):
        """Called by the denoiser callback: which conditionings and which plans count now."""
        self.context = None
        for positive, cond in ((True, text_cond), (False, text_uncond)):
            plans = self.plans.get((hires, positive)) or self.plans.get((False, positive)) or []
            self.rows[positive] = split_rows(cond)
            self.now[positive] = [next((plan for last, plan in schedule if step <= last), schedule[-1][1]) for schedule in plans]

    ##### the running model

    def plan_of(self, context, positive, index):
        """The plan and the length of the conditioning a row of the context was made from.
        Prompts that differ in nothing but a weight are encoded alike, so the one that
        ought to be at this place is looked at first."""
        sides = (True, False) if positive is None else (positive,)
        found = [(side, k) for side in sides for k, row in enumerate(self.rows[side]) if same_text(row, context)]
        if not found:
            # something else has changed the conditioning. Left alone, the word would be drawn
            if positive is None or index >= len(self.rows[positive]):
                return None
            found = [(positive, index)]
        side, k = min(found, key=lambda one: (self.rows[one[0]][one[1]].shape != context.shape, one[1] != index))
        if k >= len(self.now[side]) or self.now[side][k] is None:
            return None
        return self.now[side][k], self.rows[side][k].shape[0]

    def on_call(self, x, context, options):
        self.latent = tuple(x.shape[-2:])
        if context is None or context is self.context:
            return
        self.context, self.call = context, None
        context = context.reshape(-1, *context.shape[-2:])
        self.length = context.shape[1]
        flags = (options or {}).get("cond_or_uncond")
        batch = context.shape[0]
        per = batch // len(flags) if flags and batch % len(flags) == 0 else 0
        weight, keep = torch.ones(batch, self.length), torch.zeros(batch, self.length)
        for i in range(batch):
            found = self.plan_of(context[i], flags[i // per] == 0 if per else None, i % per if per else i)
            if found is None:
                continue
            plan, own = found
            shift = own - plan.length if plan.from_end else 0
            # a shorter prompt is repeated up to the length of the other one
            for copy in range(max(1, self.length // own) if self.length % own == 0 else 1):
                at = copy * own + shift
                for token, value in plan.changed.items():
                    if 0 <= token + at < self.length:
                        weight[i, token + at] = value
            kept = [token + shift for token in plan.keep if 0 <= token + shift < self.length]
            keep[i, kept] = 1.0 / max(1, len(kept))
        if bool((weight != 1).any()):
            shape = (batch, 1, self.length, 1)
            self.call = weight.view(shape).to(context.device), keep.view(shape).to(context.device)

    ##### getting into the models

    def install(self, model):
        """model: the diffusion model. Does nothing when it is known already."""
        if model is None or any(model is known for known in self.models):
            return
        self.models.append(model)

        def before(module, args, kwargs):
            self.on_call(args[0], kwargs.get("context", args[2] if len(args) > 2 else None), kwargs.get("transformer_options"))

        self.undo.append(model.register_forward_pre_hook(before, with_kwargs=True).remove)
        getattr(self, "_install_" + self.kind.lower())(model)

    def remove(self):
        for undo in reversed(self.undo):
            undo()
        self.undo, self.models = [], []
        self.rows, self.now = {True: [], False: []}, {True: [], False: []}
        self.forget()

    def _replace(self, owner, name, value):
        had, original = name in vars(owner), getattr(owner, name)
        setattr(owner, name, value)

        def undo():
            if had:
                setattr(owner, name, original)
            else:
                vars(owner).pop(name, None)
        self.undo.append(undo)

    def _install_anima(self, model):
        for block in model.blocks:
            self._replace(block.cross_attn, "torch_attention_op", self._cross_attention(block.cross_attn.torch_attention_op))

    def _cross_attention(self, original):
        def torch_attention_op(q, k, v, *args, **kwargs):
            if self.call is not None and v.shape[0] == self.call[0].shape[0]:
                flat = v.reshape(v.shape[0], -1, *v.shape[-2:]).transpose(1, 2)
                if flat.shape[2] == self.length:
                    v = steer(flat, *self.call).transpose(1, 2).reshape(v.shape)
            return original(q, k, v, *args, **kwargs)
        return torch_attention_op

    def _install_zimage(self, model):
        patch = int(getattr(model, "patch_size", 2) or 2)
        multiple = int(getattr(model, "pad_tokens_multiple", None) or 1)
        full = lambda size: -(-size // multiple) * multiple

        def text_start(length):
            # The text comes first, and either half is padded. The blocks that refine one
            # half on its own have no room for both
            image = full(-(-self.latent[0] // patch) * -(-self.latent[1] // patch))
            return 0 if length == full(self.length) + image else None

        def image_range(length):
            return full(self.length), length
        self._joint_attention(model.layers[0].attention, text_start, image_range)

    def _install_moss(self, model):
        def text_start(length):
            # the image, the text, and then the images to edit from
            image = self.latent[0] * self.latent[1]
            return image if length >= image + self.length else None

        def image_range(length):
            return 0, self.latent[0] * self.latent[1]
        self._joint_attention(model.layers[0], text_start, image_range)

    def _joint_attention(self, block, text_start, image_range):
        """Text and image share the sequence. Only the image is to see the words changed,
        the text goes on reading itself as it was written."""
        module = sys.modules[type(block).__module__]
        original = module.attention_function

        def attention_function(q, k, v, heads, mask=None, *args, **kwargs):
            if self.call is None or q.shape[0] != self.call[0].shape[0]:
                return original(q, k, v, heads, mask, *args, **kwargs)
            reshaped = kwargs.get("skip_reshape", False)
            length = q.shape[2 if reshaped else 1]
            text = text_start(length)
            if text is None:
                return original(q, k, v, heads, mask, *args, **kwargs)
            if not reshaped:
                q, k, v = (t.view(t.shape[0], -1, heads, t.shape[-1] // heads).transpose(1, 2) for t in (q, k, v))
                kwargs["skip_reshape"] = True

            changed = v.clone()
            changed[:, :, text:text + self.length] = steer(v[:, :, text:text + self.length], *self.call)
            first, last = image_range(length)
            out = []
            for start, end, value in ((0, first, v), (first, last, changed), (last, length, v)):
                if end > start:
                    part = mask[..., start:end, :] if mask is not None and mask.dim() > 2 and mask.shape[-2] == length else mask
                    out.append(original(q[:, :, start:end], k, value, heads, part, *args, **kwargs))
            return torch.cat(out, dim=1)

        self._replace(module, "attention_function", attention_function)
