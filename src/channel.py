# -*- coding: utf-8 -*-
"""
AWGN 加性高斯白噪声信道模块
按每比特信噪比 Eb/N0 精确校准实信号与复基带信号的噪声方差。
"""
import numpy as np


def add_awgn_real(signal, eb_n0_db, bits_per_symbol=1, avg_symbol_energy=1.0, rng=None):
    """
    为实基带信号（如 2ASK 相干、2PSK、正交 2FSK 分量）添加 AWGN 噪声。
    噪声方差: sigma^2 = N0 / 2，其中 N0 = (Es / k) / (Eb/N0)。
    """
    if rng is None:
        rng = np.random.default_rng()
    gamma_b = 10.0 ** (eb_n0_db / 10.0)
    eb = avg_symbol_energy / float(bits_per_symbol)
    n0 = eb / gamma_b
    sigma = np.sqrt(n0 / 2.0)
    noise = rng.normal(0.0, sigma, size=signal.shape)
    return signal + noise


def add_awgn_complex(signal, eb_n0_db, bits_per_symbol=1, avg_symbol_energy=1.0, rng=None):
    """
    为复基带信号（如 QPSK、16QAM、非相干 2ASK/2FSK 复包络）添加圆对称复高斯白噪声 CN(0, N0)。
    实部与虚部各自独立服从 N(0, N0/2)。
    """
    if rng is None:
        rng = np.random.default_rng()
    gamma_b = 10.0 ** (eb_n0_db / 10.0)
    eb = avg_symbol_energy / float(bits_per_symbol)
    n0 = eb / gamma_b
    sigma = np.sqrt(n0 / 2.0)
    noise = rng.normal(0.0, sigma, size=signal.shape) + 1j * rng.normal(0.0, sigma, size=signal.shape)
    return signal + noise
