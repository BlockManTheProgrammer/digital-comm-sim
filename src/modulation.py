# -*- coding: utf-8 -*-
"""
数字调制与解调模块
实现 2ASK（相干/非相干）、2FSK（相干/非相干）、2PSK(BPSK)、格雷码 QPSK、格雷码 16QAM。
所有调制方案均归一化平均符号能量 Es = 1.0，便于在统一 Eb/N0 基准下公平对比。
"""
import numpy as np


# ========================= 1. 2ASK (OOK) =========================
def mod_2ask(bits):
    """2ASK（OOK）调制: 0 -> 0, 1 -> sqrt(2)，平均符号能量 Es = 0.5 * (0 + 2) = 1"""
    return bits.astype(np.float64) * np.sqrt(2.0)


def demod_2ask_coherent(rx):
    """2ASK 相干解调：最佳判决门限 A/2 = sqrt(2)/2"""
    return (rx >= (np.sqrt(2.0) / 2.0)).astype(np.int8)


def demod_2ask_noncoherent(rx_complex):
    """2ASK 非相干包络检波：对复包络取模 |r|，门限设为 A/2 = sqrt(2)/2"""
    envelope = np.abs(rx_complex)
    return (envelope >= (np.sqrt(2.0) / 2.0)).astype(np.int8)


# ========================= 2. 2FSK (正交) =========================
def mod_2fsk(bits):
    """
    正交 2FSK 调制（二维正交信号空间表示）:
    0 -> [1, 0], 1 -> [0, 1]，平均符号能量 Es = 1。
    """
    n = len(bits)
    symbols = np.zeros((n, 2), dtype=np.float64)
    symbols[bits == 0, 0] = 1.0
    symbols[bits == 1, 1] = 1.0
    return symbols


def demod_2fsk_coherent(rx):
    """正交 2FSK 相干解调：比较两路相关器输出 y1 与 y0"""
    return (rx[:, 1] > rx[:, 0]).astype(np.int8)


def demod_2fsk_noncoherent(rx_complex):
    """正交 2FSK 非相干解调：比较两路带通滤波后的包络 |y1| 与 |y0|"""
    return (np.abs(rx_complex[:, 1]) > np.abs(rx_complex[:, 0])).astype(np.int8)


# ========================= 3. 2PSK (BPSK) =========================
def mod_bpsk(bits):
    """2PSK（BPSK）调制: 0 -> -1.0, 1 -> +1.0，Es = 1"""
    return 2.0 * bits.astype(np.float64) - 1.0


def demod_bpsk(rx):
    """2PSK 相干解调：零门限判决"""
    return (rx >= 0.0).astype(np.int8)


# ========================= 4. QPSK (格雷码) =========================
def mod_qpsk(bits):
    """
    格雷码 QPSK 调制（每符号 2 比特，归一化 Es = 1）:
      00 -> (-1 - 1j) / sqrt(2)
      01 -> (-1 + 1j) / sqrt(2)
      11 -> (+1 + 1j) / sqrt(2)
      10 -> (+1 - 1j) / sqrt(2)
    """
    assert len(bits) % 2 == 0, "QPSK 输入比特数必须为 2 的整数倍"
    b = bits.reshape(-1, 2)
    i_part = 2.0 * b[:, 0] - 1.0
    q_part = 2.0 * b[:, 1] - 1.0
    return (i_part + 1j * q_part) / np.sqrt(2.0)


def demod_qpsk(rx_complex):
    """格雷码 QPSK 相干解调：分别对 I/Q 路做零门限判决"""
    b0 = (rx_complex.real >= 0.0).astype(np.int8)
    b1 = (rx_complex.imag >= 0.0).astype(np.int8)
    return np.column_stack((b0, b1)).reshape(-1)


# ========================= 5. 16QAM (格雷码) =========================
# 2-bit Gray 映射表：00 -> -3, 01 -> -1, 11 -> +1, 10 -> +3
_PAM4_LEVELS = np.array([-3.0, -1.0, 3.0, 1.0], dtype=np.float64)  # 索引为 2*b0 + b1
_QAM16_NORM = np.sqrt(10.0)


def mod_16qam(bits):
    """
    格雷码方形 16QAM 调制（每符号 4 比特，归一化 Es = 1）。
    I 路与 Q 路各自采用 2-bit 格雷码映射至 {-3, -1, +1, +3} / sqrt(10)。
    """
    assert len(bits) % 4 == 0, "16QAM 输入比特数必须为 4 的整数倍"
    b = bits.reshape(-1, 4)
    idx_i = (b[:, 0] << 1) | b[:, 1]
    idx_q = (b[:, 2] << 1) | b[:, 3]
    i_val = _PAM4_LEVELS[idx_i]
    q_val = _PAM4_LEVELS[idx_q]
    return (i_val + 1j * q_val) / _QAM16_NORM


def _demod_pam4_gray(val_scaled):
    """对缩放回 {-3, -1, +1, +3} 尺度的 4PAM 分量进行格雷码硬判决"""
    b0 = (val_scaled >= 0.0).astype(np.int8)
    b1 = (np.abs(val_scaled) < 2.0).astype(np.int8)
    return b0, b1


def demod_16qam(rx_complex):
    """格雷码方形 16QAM 相干解调"""
    i_scaled = rx_complex.real * _QAM16_NORM
    q_scaled = rx_complex.imag * _QAM16_NORM
    b0, b1 = _demod_pam4_gray(i_scaled)
    b2, b3 = _demod_pam4_gray(q_scaled)
    return np.column_stack((b0, b1, b2, b3)).reshape(-1)
