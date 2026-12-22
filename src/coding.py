# -*- coding: utf-8 -*-
"""
(7, 4) 系统汉明码信道编解码模块
实现生成矩阵编码与基于伴随式（Syndrome）的单比特纠错译码。
码率 R = 4/7，最小汉明距离 d_min = 3，可纠正任意 1 比特错误。
"""
import numpy as np

# 系统生成矩阵 G = [I_4 | P] (4x7)
G = np.array([
    [1, 0, 0, 0, 1, 1, 0],
    [0, 1, 0, 0, 1, 0, 1],
    [0, 0, 1, 0, 0, 1, 1],
    [0, 0, 0, 1, 1, 1, 1],
], dtype=np.int8)

# 校验矩阵 H = [P^T | I_3] (3x7)
H = np.array([
    [1, 1, 0, 1, 1, 0, 0],
    [1, 0, 1, 1, 0, 1, 0],
    [0, 1, 1, 1, 0, 0, 1],
], dtype=np.int8)

# 伴随式 (s0*4 + s1*2 + s2) -> 错误比特位置 (0..6)，0 表示无错
_SYNDROME_TO_POS = {
    0: -1,  # 000 -> 无错
    6: 0,   # 110 -> 第 0 列
    5: 1,   # 101 -> 第 1 列
    3: 2,   # 011 -> 第 2 列
    7: 3,   # 111 -> 第 3 列
    4: 4,   # 100 -> 第 4 列
    2: 5,   # 010 -> 第 5 列
    1: 6,   # 001 -> 第 6 列
}


def hamming74_encode(bits):
    """对输入比特流进行 (7, 4) 汉明码编码，输入长度需为 4 的整数倍"""
    assert len(bits) % 4 == 0, "(7,4) 汉明码输入比特数必须为 4 的整数倍"
    blocks = bits.reshape(-1, 4).astype(np.int8)
    coded = (blocks @ G) % 2
    return coded.reshape(-1).astype(np.int8)


def hamming74_decode(rx_bits):
    """
    基于伴随式查表的 (7, 4) 汉明码硬判决译码：
    1. 计算伴随式 S = r * H^T (mod 2)
    2. 若 S != 0，查表定位单比特错误位置并翻转纠错
    3. 提取前 4 位信息比特输出
    """
    assert len(rx_bits) % 7 == 0, "(7,4) 汉明码接收比特数必须为 7 的整数倍"
    blocks = rx_bits.reshape(-1, 7).astype(np.int8).copy()
    syndromes = (blocks @ H.T) % 2
    syn_idx = (syndromes[:, 0] << 2) | (syndromes[:, 1] << 1) | syndromes[:, 2]

    for syn_val, err_pos in _SYNDROME_TO_POS.items():
        if err_pos >= 0:
            mask = (syn_idx == syn_val)
            blocks[mask, err_pos] ^= 1

    return blocks[:, :4].reshape(-1).astype(np.int8)
