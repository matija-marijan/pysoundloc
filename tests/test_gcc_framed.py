"""Framed GCC-PHAT (gcc_phat_pairs, dft="framed") must equal Gcc(mode="stft").

Run from the parent of this repository:
    python -m pytest pysoundloc/tests/test_gcc_framed.py
or, without pytest:
    python -m pysoundloc.tests.test_gcc_framed
"""

import torch

from ..pysoundloc.gcc import Gcc, gcc_phat_pairs

SR = 16000


def _pair(batch_size=8, n_samples=8000, delay=25, seed=0):
    # Broadband signal and a delayed, noisy copy
    generator = torch.Generator().manual_seed(seed)
    s = torch.randn(batch_size, n_samples + delay, generator=generator)
    x1 = s[:, delay:]
    x2 = s[:, :n_samples] + 0.1*torch.randn(batch_size, n_samples, generator=generator)
    return x1, x2


def test_framed_equals_gcc_stft():
    x1, x2 = _pair()
    for abs in (False, True):
        for n_dft, hop_size in ((1024, 512), (512, 256), (2048, 1024)):
            cc, delays = gcc_phat_pairs(x1, x2, SR, abs=abs, dft="framed",
                                        n_dft=n_dft, hop_size=hop_size)
            cc_ref, delays_ref = Gcc(SR, abs=abs, mode="stft", n_dft=n_dft,
                                     hop_size=hop_size)(x1, x2)
            assert cc.shape == cc_ref.shape == (x1.shape[0], n_dft)
            assert torch.equal(delays, delays_ref)
            assert torch.allclose(cc, cc_ref, rtol=0, atol=1e-6), \
                (abs, n_dft, hop_size, (cc - cc_ref).abs().max().item())


def test_framed_peak_at_true_delay():
    delay = 25
    x1, x2 = _pair(delay=delay)
    cc, delays = gcc_phat_pairs(x1, x2, SR, dft="framed")
    peak_lags = (delays[cc.abs().argmax(dim=1)]*SR).round()
    # Same lag convention as dft="full"
    cc_full, delays_full = gcc_phat_pairs(x1, x2, SR, dft="full")
    peak_lags_full = (delays_full[cc_full.abs().argmax(dim=1)]*SR).round()
    assert torch.equal(peak_lags, peak_lags_full)
    assert torch.all(peak_lags.abs() == delay)


if __name__ == "__main__":
    test_framed_equals_gcc_stft()
    test_framed_peak_at_true_delay()
    print("ok")
