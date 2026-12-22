# -*- coding: utf-8 -*-
"""
理论误码率（BER）解析计算模块
依据《通信原理》经典公式，基于互补误差函数 erfc / Q 函数计算各调制方式在 AWGN 信道下的理论 BER。
"""
import math
import numpy as np


def q_func(x):
    """标准高斯 Q 函数: Q(x) = 0.5 * erfc(x / sqrt(2))"""
    x_arr = np.asarray(x, dtype=np.float64)
    return 0.5 * np.vectorize(math.erfc)(x_arr / math.sqrt(2.0))


def ber_2ask_coherent(eb_n0_db):
    """2ASK（OOK）相干解调理论 BER: Q(sqrt(Eb/N0))"""
    gamma_b = 10.0 ** (np.asarray(eb_n0_db, dtype=np.float64) / 10.0)
    return q_func(np.sqrt(gamma_b))


def ber_2ask_noncoherent(eb_n0_db):
    """2ASK（OOK）非相干包络检波高信噪比近似理论 BER: 0.5 * exp(-Eb/(2*N0))"""
    gamma_b = 10.0 ** (np.asarray(eb_n0_db, dtype=np.float64) / 10.0)
    return 0.5 * np.exp(-gamma_b / 2.0)


def ber_2fsk_coherent(eb_n0_db):
    """正交 2FSK 相干解调理论 BER: Q(sqrt(Eb/N0))"""
    gamma_b = 10.0 ** (np.asarray(eb_n0_db, dtype=np.float64) / 10.0)
    return q_func(np.sqrt(gamma_b))


def ber_2fsk_noncoherent(eb_n0_db):
    """正交 2FSK 非相干解调精确理论 BER: 0.5 * exp(-Eb/(2*N0))"""
    gamma_b = 10.0 ** (np.asarray(eb_n0_db, dtype=np.float64) / 10.0)
    return 0.5 * np.exp(-gamma_b / 2.0)


def ber_bpsk(eb_n0_db):
    """2PSK（BPSK）相干解调理论 BER: Q(sqrt(2 * Eb/N0))"""
    gamma_b = 10.0 ** (np.asarray(eb_n0_db, dtype=np.float64) / 10.0)
    return q_func(np.sqrt(2.0 * gamma_b))


def ber_qpsk(eb_n0_db):
    """格雷码 QPSK 相干解调理论 BER: Q(sqrt(2 * Eb/N0))"""
    return ber_bpsk(eb_n0_db)


def ber_16qam(eb_n0_db):
    """格雷码方形 16QAM 相干解调理论 BER 紧近似: (3/4) * Q(sqrt(4/5 * Eb/N0))"""
    gamma_b = 10.0 ** (np.asarray(eb_n0_db, dtype=np.float64) / 10.0)
    return 0.75 * q_func(np.sqrt(0.8 * gamma_b))
