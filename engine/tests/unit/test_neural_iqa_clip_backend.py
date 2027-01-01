"""CLIP backend selection (clip -> open_clip), name mapping and backend equivalence."""
import importlib.util
import logging
import os
import sys
import types
from pathlib import Path

try:  # torch must be imported before numpy/cv2 on Windows
    import torch
except Exception:  # pragma: no cover
    torch = None

import numpy as np
import pytest

import neural_iqa
from neural_iqa import CLIPQualityAssessor, resolve_clip_backend, to_open_clip_name

pytestmark = pytest.mark.skipif(torch is None, reason="torch unavailable")

DIM = 16


class _FakeModel:
    """Deterministic stand-in for a CLIP model (same weights for both fake backends)."""

    def __init__(self):
        g = torch.Generator().manual_seed(7)
        self.text_proj = torch.randn(256, DIM, generator=g)
        self.img_proj = torch.randn(3, DIM, generator=g)
        self.eval_called = False

    def eval(self):
        self.eval_called = True
        return self

    def encode_text(self, tokens):
        return torch.nn.functional.one_hot(tokens % 256, 256).float().sum(1) @ self.text_proj

    def encode_image(self, x):
        return x.float().mean(dim=(2, 3)) @ self.img_proj


def _tokenize(texts):
    out = torch.zeros(len(texts), 8, dtype=torch.long)
    for i, t in enumerate(texts):
        for j, ch in enumerate(t[:8]):
            out[i, j] = ord(ch)
    return out


def _preprocess(pil_image):
    arr = np.asarray(pil_image.resize((8, 8)), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def _fake_clip_module(calls):
    mod = types.ModuleType("clip")

    def load(name, device="cpu", download_root=None, **_kw):
        calls.append(("clip.load", name, device))
        return _FakeModel(), _preprocess

    mod.load = load
    mod.tokenize = _tokenize
    return mod


def _fake_open_clip_module(calls):
    mod = types.ModuleType("open_clip")

    def create_model_and_transforms(name, pretrained=None, device="cpu", **kw):
        calls.append(("open_clip.create", name, pretrained, device, kw.get("force_quick_gelu")))
        return _FakeModel(), None, _preprocess

    def get_tokenizer(name):
        calls.append(("open_clip.tokenizer", name))
        return _tokenize

    mod.create_model_and_transforms = create_model_and_transforms
    mod.get_tokenizer = get_tokenizer
    return mod


def _frame(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (32, 48, 3), dtype=np.uint8)


@pytest.mark.parametrize("src,dst", [
    ("ViT-B/32", "ViT-B-32"),
    ("ViT-B/16", "ViT-B-16"),
    ("ViT-L/14", "ViT-L-14"),
    ("ViT-L/14@336px", "ViT-L-14-336"),
    ("RN50", "RN50"),
    ("RN50x4", "RN50x4"),
])
def test_name_mapping(src, dst):
    assert to_open_clip_name(src) == dst


def test_backend_order_prefers_clip(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "clip", _fake_clip_module(calls))
    monkeypatch.setitem(sys.modules, "open_clip", _fake_open_clip_module(calls))
    name, mod = resolve_clip_backend()
    assert name == "clip" and mod is sys.modules["clip"]


def test_falls_back_to_open_clip(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "clip", None)  # makes `import clip` raise ImportError
    monkeypatch.setitem(sys.modules, "open_clip", _fake_open_clip_module(calls))
    assert resolve_clip_backend()[0] == "open_clip"


def test_unrelated_clip_package_is_skipped(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "clip", types.ModuleType("clip"))  # no load/tokenize
    monkeypatch.setitem(sys.modules, "open_clip", _fake_open_clip_module(calls))
    assert resolve_clip_backend()[0] == "open_clip"


def test_no_backend_warns_with_new_text(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "clip", None)
    monkeypatch.setitem(sys.modules, "open_clip", None)
    assert resolve_clip_backend() == (None, None)
    a = CLIPQualityAssessor(device="cpu")
    with caplog.at_level(logging.WARNING):
        res = a.assess_quality(_frame())
    assert res["available"] is False and res["quality_score"] == 5.0
    assert "CLIP not installed. Run: pip install openai-clip (or open-clip-torch)" in caplog.text
    assert a.is_available() is False


def _run_backend(monkeypatch, which):
    calls = []
    if which == "clip":
        monkeypatch.setitem(sys.modules, "clip", _fake_clip_module(calls))
        monkeypatch.setitem(sys.modules, "open_clip", None)
    else:
        monkeypatch.setitem(sys.modules, "clip", None)
        monkeypatch.setitem(sys.modules, "open_clip", _fake_open_clip_module(calls))
    a = CLIPQualityAssessor(device="cpu", model_name="ViT-B/32")
    res = a.assess_quality(_frame(3))
    return a, res, calls


def test_clip_backend_calls_and_scoring(monkeypatch):
    a, res, calls = _run_backend(monkeypatch, "clip")
    assert a._backend == "clip" and res["available"]
    assert calls == [("clip.load", "ViT-B/32", "cpu")]
    assert set(res["artifacts"]) == {"compression", "blocky", "color", "mosquito", "ringing"}


def test_open_clip_backend_uses_mapped_name(monkeypatch):
    a, res, calls = _run_backend(monkeypatch, "open_clip")
    assert a._backend == "open_clip" and res["available"]
    assert ("open_clip.create", "ViT-B-32", "openai", "cpu", True) in calls
    assert ("open_clip.tokenizer", "ViT-B-32") in calls


def test_both_backends_give_equivalent_results(monkeypatch):
    a1, r1, _ = _run_backend(monkeypatch, "clip")
    a2, r2, _ = _run_backend(monkeypatch, "open_clip")
    for key in ("quality_score", "positive_similarity", "negative_similarity", "quality_ratio"):
        assert r1[key] == pytest.approx(r2[key], abs=1e-6)
    assert r1["artifacts"] == pytest.approx(r2["artifacts"], abs=1e-6)
    # text features are unit-normalised float32 on both backends
    for a in (a1, a2):
        assert a._positive_features.dtype == torch.float32
        assert a._positive_features.norm(dim=-1).allclose(torch.ones(len(a.prompts["positive"])), atol=1e-5)


def test_uint16_frame_is_accepted(monkeypatch):
    a, _, _ = _run_backend(monkeypatch, "clip")
    res = a.assess_quality((_frame(4).astype(np.uint16)) * 257)
    assert res["available"] is True


# ---- real model smoke test: only when a backend is installed AND weights are available ----

def _real_backend_ready():
    if importlib.util.find_spec("clip") is None and importlib.util.find_spec("open_clip") is None:
        return False
    if os.environ.get("RUN_REAL_CLIP_TESTS") == "1":
        return True
    cache = Path(os.environ.get("CLIP_CACHE_DIR") or Path.home() / ".cache" / "clip")
    return (cache / "ViT-B-32.pt").exists()


@pytest.mark.skipif(not _real_backend_ready(),
                    reason="no CLIP backend installed / weights not cached (set RUN_REAL_CLIP_TESTS=1)")
def test_real_clip_runs_on_sharp_and_blurred():
    import cv2
    img = np.full((224, 224, 3), 180, np.uint8)
    cv2.rectangle(img, (20, 20), (110, 110), (30, 60, 200), -1)
    cv2.putText(img, "SHARP", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2, cv2.LINE_AA)
    a = CLIPQualityAssessor(device="cpu")
    sharp = a.assess_quality(img)
    blurred = a.assess_quality(cv2.GaussianBlur(img, (0, 0), 6))
    assert sharp["available"] and blurred["available"]
    assert 1.0 <= sharp["quality_score"] <= 10.0


def test_score_frames_batch_returns_one_float_per_frame_for_b1_output():
    """A [B, 1] model output must not yield nested lists (the non-streaming path then did
    `score * 10`, repeating the list ten times, and crashed on the NaN filter)."""
    import numpy as np
    pytest.importorskip("torch")
    import torch
    import neural_iqa

    class _Out(torch.nn.Module):
        def forward(self, x):                      # [B, C, H, W] -> [B, 1]
            return x.mean(dim=(1, 2, 3)).unsqueeze(1) * 9.0 + 1.0

    scorer = neural_iqa.NeuralIQA.__new__(neural_iqa.NeuralIQA)
    scorer._torch, scorer.model, scorer.device = torch, _Out(), "cpu"
    scorer._initialized = True
    scorer.logger = __import__("logging").getLogger("t")
    frames = [np.full((16, 16, 3), v, np.uint8) for v in (0, 128, 255)]
    scores = scorer.score_frames_batch(frames)
    assert len(scores) == 3 and all(isinstance(s, float) for s in scores)
    assert scores[0] < scores[1] < scores[2]
    scaled = [s * 10 for s in scores]                  # the caller's `* 10` must scale, not repeat a list
    assert all(isinstance(v, float) for v in scaled) and scaled[2] == pytest.approx(scores[2] * 10)
