# -*- coding: utf-8 -*-
"""
基带脉冲成形与匹配滤波模块
实现根升余弦（RRC）成形滤波器、发送端上采样滤波、接收端匹配滤波及眼图切片提取。
"""
import numpy as np


def rrc_filter(alpha=0.35, sps=8, span=8):
    """
    生成单位能量的根升余弦（Root-Raised-Cosine, RRC）滤波器冲激响应。
    参数:
        alpha: 滚降系数 (0 < alpha <= 1)
        sps:   每符号采样点数 (samples per symbol)
        span:  滤波器截断长度（符号数，总抽头数 = span * sps + 1）
    """
    n_taps = span * sps + 1
    t = (np.arange(n_taps) - (n_taps - 1) / 2.0) / float(sps)
    h = np.zeros_like(t, dtype=np.float64)

    for idx, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[idx] = 1.0 - alpha + 4.0 * alpha / np.pi
        elif alpha > 0 and abs(abs(ti) - 1.0 / (4.0 * alpha)) < 1e-12:
            h[idx] = (alpha / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * alpha))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * alpha))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - alpha)) + 4.0 * alpha * ti * np.cos(np.pi * ti * (1.0 + alpha))
            den = np.pi * ti * (1.0 - (4.0 * alpha * ti) ** 2)
            h[idx] = num / den

    # 归一化为单位能量，保证发送与接收 RRC 级联后满足奈奎斯特无码间串扰条件
    h = h / np.sqrt(np.sum(h ** 2))
    return h


def simulate_baseband_rrc_link(n_symbols=600, eb_n0_db=12.0, alpha=0.35, sps=8, span=8, seed=42):
    """
    端到端基带 RRC 脉冲成形 -> AWGN 信道 -> RRC 匹配滤波 -> 最佳抽样判决仿真。
    返回无噪/含噪匹配滤波输出波形（用于绘制眼图）及抽样判决误码率。
    """
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=n_symbols, dtype=np.int8)
    symbols = 2.0 * bits.astype(np.float64) - 1.0  # BPSK 基带符号 {-1, +1}

    h = rrc_filter(alpha=alpha, sps=sps, span=span)

    # 上采样并经发送 RRC 脉冲成形
    upsampled = np.zeros(n_symbols * sps, dtype=np.float64)
    upsampled[::sps] = symbols
    tx_wave = np.convolve(upsampled, h, mode="full")

    # AWGN 信道：因 h 单位能量，单采样点噪声方差为 N0 / 2
    gamma_b = 10.0 ** (eb_n0_db / 10.0)
    sigma = np.sqrt(1.0 / (2.0 * gamma_b))
    rx_wave_clean = np.convolve(tx_wave, h, mode="full")
    rx_wave_noisy = np.convolve(tx_wave + rng.normal(0.0, sigma, size=tx_wave.shape), h, mode="full")

    # 群时延 = span * sps
    delay = span * sps
    sample_indices = delay + np.arange(n_symbols) * sps
    rx_samples = rx_wave_noisy[sample_indices]
    rx_bits = (rx_samples >= 0.0).astype(np.int8)
    ber = float(np.mean(rx_bits != bits))

    return {
        "rx_clean": rx_wave_clean[delay : delay + (n_symbols - 2) * sps],
        "rx_noisy": rx_wave_noisy[delay : delay + (n_symbols - 2) * sps],
        "sps": sps,
        "alpha": alpha,
        "eb_n0_db": eb_n0_db,
        "ber": ber,
    }
