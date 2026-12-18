"""Round 16: --clock_encoding. legacy must be bit-identical to the pre-change model.py (git HEAD of the commit before round 16);
sincos / onehot4 only replace the learned per-minute embedding (-pe 0) by a fixed clock feature + one linear map."""
import importlib.util, subprocess, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import model as M

REF_COMMIT = "9252e3f"   # last commit before the clock switch (round 15)
ARGS = dict(size=4, size2=4, size3=6, size4=4, channels=[3, 8, 4], shapes=[16, 16, 5], kernel_size_conv=3, stride_size_conv=1, kernel_size_pool=2, stride_size_pool=2, n=0, max_len=1440)


def old_model():
    try:
        src = subprocess.check_output(["git", "show", "{}:model.py".format(REF_COMMIT)], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("reference commit not available")
    spec = importlib.util.spec_from_loader("model_ref", loader=None); mod = importlib.util.module_from_spec(spec)
    exec(compile(src, "model_ref.py", "exec"), mod.__dict__)
    return mod


def test_legacy_bit_identical():
    ref = old_model(); M.set_clock_encoding("legacy")
    t = torch.tensor([[0.], [29.], [30.], [725.], [1439.], [1440.], [3000.]])
    g = torch.Generator().manual_seed(0); x2d = torch.randn(7, 3, 4, 4, generator=g)
    for cls in ("ActorCNN", "TwinCriticCNN"):
        torch.manual_seed(11); new = getattr(M, cls)(**ARGS)
        torch.manual_seed(11); old = getattr(ref, cls)(**ARGS)
        sn, so = new.state_dict(), old.state_dict()
        assert list(sn) == list(so) and all(torch.equal(sn[k], so[k]) for k in sn)
        with torch.no_grad():
            h = x2d
            for c in new.convs: h = new.pool(torch.relu(c(h)))
            extra = new.linears[0].in_features - h.reshape(7, -1).shape[1]
            if cls == "ActorCNN":
                x1d = torch.randn(7, extra, generator=g)
                assert torch.equal(new(x1d, x2d, t), old(x1d, x2d, t))
            else:
                x1d, act = torch.randn(7, extra - 2, generator=g), torch.randn(7, 2, generator=g)
                o1, o2 = new(x1d, x2d, act, t), old(x1d, x2d, act, t)
                o1 = o1 if isinstance(o1, tuple) else (o1,); o2 = o2 if isinstance(o2, tuple) else (o2,)
                assert all(torch.equal(p, q) for p, q in zip(o1, o2))


@pytest.mark.parametrize("mode", ["sincos", "onehot4"])
def test_new_modes(mode):
    M.set_clock_encoding(mode)
    try:
        torch.manual_seed(1); net = M.ActorCNN(**ARGS)
        assert isinstance(net.positional_embedding, M.ClockEmbedding)
        t = torch.tensor([[0.], [100.], [400.], [800.], [1100.], [1440.], [1440. + 400]])
        e = net.positional_embedding(t.long()).squeeze(1)
        assert e.shape == (7, 16)
        assert torch.allclose(e[2], e[6])              # period of one day
        if mode == "onehot4":
            assert torch.allclose(net.positional_embedding(torch.tensor([[10]])), net.positional_embedding(torch.tensor([[359]])))
            assert not torch.allclose(net.positional_embedding(torch.tensor([[359]])), net.positional_embedding(torch.tensor([[360]])))
        else:
            tab = M.clock_table("sincos"); assert np.allclose(tab.pow(2).sum(1).numpy(), 1, atol=1e-6)
        assert any(n.endswith("proj.weight") for n, _ in net.named_parameters())   # trainable, so it must be in the optimiser built after construction
    finally:
        M.set_clock_encoding("legacy")


def test_build_args_and_default():
    import main as main_mod
    assert main_mod.get_arguments(["--data_folder", "x"]).clock_encoding == "legacy"
    import t2_run as T
    base = dict(setting="S1", start="warm", seed=1, epochs=100, passenger_model="M2", w=0.25, t3=True, market="M2")
    got = {p: T.build(SimpleNamespace(policy=p, **base))[1] for p in ("P1.5SClr03", "P1.5SC_sincos", "P1.5SC_onehot4")}
    assert "--clock_encoding" not in got["P1.5SClr03"]
    for p, m in (("P1.5SC_sincos", "sincos"), ("P1.5SC_onehot4", "onehot4")):
        a = got[p]; assert a[a.index("--clock_encoding") + 1] == m
        assert a[a.index("--share_actor_lr_scale") + 1] == "0.3" and a[a.index("--share_residual_clip") + 1] == "0.2"
        assert a[a.index("--residual_start") + 1].endswith("_start_P1.json") and "--residual_zero_init" in a and "--log_action_stats" in a
        rest = [x for x in a if x not in ("--clock_encoding", m)]; rest2 = got["P1.5SClr03"]
        diff = [(x, y) for x, y in zip(rest, rest2) if x != y]
        assert all(("S15C" in x and "S15C" in y) for x, y in diff), diff
