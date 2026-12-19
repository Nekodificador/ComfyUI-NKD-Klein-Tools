"""The upsampler's memo, and Pin Model off this machine.  python tests/test_upsample_memo.py"""
import gc
import importlib
import logging
import os
import sys
from pathlib import Path

import torch

PACK = Path(__file__).resolve().parents[1]
for p in (PACK.parents[1], PACK.parent):
    sys.path.insert(0, str(p))
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
nodes = importlib.import_module(f"{PACK.name}.nodes")


class FakeLLM:
    """Stands in for the connected CLIP; answers with its name and how often it was asked."""
    def __init__(self, name):
        self.name, self.calls = name, 0

    def tokenize(self, text, **kw):
        return text

    def generate(self, tokens, **kw):
        self.calls += 1
        return f"{self.name} {self.calls}"

    def decode(self, ids):
        return ids


def _image():
    # Whole numbers, so a mirrored copy has exactly the same size and sum.
    return (torch.arange(64 * 64 * 3) % 7 == 0).float().reshape(1, 64, 64, 3)


def ask(llm, *images, prompt="a cat"):
    return nodes._upsample(llm, prompt, list(images), None, (1024, 1024))


def test_same_request_is_not_asked_twice():
    a = FakeLLM("a")
    # What a LoRA change on the model side does: Presampling runs again with equal inputs.
    assert ask(a, _image()) == ask(a, _image()) == "a 1" and a.calls == 1


def test_another_llm_is_asked():
    a, b = FakeLLM("a"), FakeLLM("b")
    assert ask(a, _image()) == "a 1" and ask(b, _image()) == "b 1"


def test_mirrored_image_is_another_image():
    a, im = FakeLLM("a"), _image()
    flip = im.flip(2)
    assert im.sum() == flip.sum() and not torch.equal(im, flip)
    ask(a, im)
    assert ask(a, flip) == "a 2"


def test_memo_is_small_and_goes_with_the_llm():
    gc.collect()
    before, a = len(nodes._UPSAMPLE_CACHE), FakeLLM("a")
    for i in range(20):
        ask(a, prompt=f"cat {i}")
    assert len(nodes._UPSAMPLE_CACHE[a]) == 8
    del a
    gc.collect()
    assert len(nodes._UPSAMPLE_CACHE) == before


def test_prompt_is_not_logged_at_info():
    seen, h = [], logging.Handler()
    h.emit = lambda r: seen.append(r.getMessage())
    log = logging.getLogger(nodes.__name__)
    log.addHandler(h)
    old = log.level
    log.setLevel(logging.INFO)
    try:
        ask(FakeLLM("secret"))
    finally:
        log.removeHandler(h)
        log.setLevel(old)
    assert not any("secret" in m for m in seen), seen


def test_pin_model_only_on_your_own_machine():
    from comfy import model_management
    pins, real = [], model_management.load_models_gpu
    model_management.load_models_gpu = lambda models, **kw: pins.append(models)
    saved = {k: os.environ.pop(k, None) for k in ("COMFY_CLOUD", "NKD_LOCAL_ROUTES")}
    args = dict(clip=None, vae=None, positive="", negative="", aspect_ratio="As Reference", megapixels=1.0,
                custom_width=64, custom_height=64, image_fit="Native", outpaint_fill="Gray", slide=0.5)
    try:
        for cloud, pin, expected in ((None, True, 1), (None, False, 0), ("true", True, 0)):
            pins.clear()
            if cloud:
                os.environ["COMFY_CLOUD"] = cloud
            try:
                nodes.NKDKleinPresampling.execute(model="m", pin_model=pin, **args)
            except AttributeError:
                pass    # no text encoder here: it stops after the pin
            assert len(pins) == expected, (cloud, pin, pins)
    finally:
        model_management.load_models_gpu = real
        os.environ.pop("COMFY_CLOUD", None)
        os.environ.update({k: v for k, v in saved.items() if v is not None})


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
