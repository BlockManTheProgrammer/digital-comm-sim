# -*- coding: utf-8 -*-
"""
仿真结果可视化绘图脚本
读取 results/ber_results.json 并生成 4 张高分辨率分析图表至 figures/ 目录：
  1. fig1_ber_modulation_comparison.png  — 五种数字调制方式相干解调仿真 vs 理论 BER
  2. fig2_coherent_vs_noncoherent.png    — 2ASK / 2FSK 相干与非相干解调性能对比
  3. fig3_hamming74_coding_gain.png      — (7, 4) 汉明码信道编码增益对比
  4. fig4_constellation_and_eyediagram.png — QPSK/16QAM 含噪星座图与 RRC 匹配滤波眼图
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.channel import add_awgn_complex
from src.modulation import mod_16qam, mod_qpsk
from src.pulse_shaping import simulate_baseband_rrc_link

# 配置中文字体与样式
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180


def _mask_positive(x, y):
    x_arr = np.asarray(x)
    y_arr = np.asarray(y, dtype=np.float64)
    m = y_arr > 0
    return x_arr[m], y_arr[m]


def plot_fig1_modulation(data):
    snr = np.array(data["snr_main_db"])
    m = data["modulation_coherent"]

    fig, ax = plt.subplots(figsize=(8.2, 5.2))

    # 理论曲线（虚线/实线）+ 仿真点（散点）
    ax.semilogy(snr, m["2PSK_theory"], color="#1B365D", lw=1.8, label="2PSK / QPSK 理论")
    x, y = _mask_positive(snr, m["2PSK_sim"])
    ax.semilogy(x, y, "o", color="#1B365D", ms=5.5, label="2PSK(BPSK) 仿真")
    x, y = _mask_positive(snr, m["QPSK_sim"])
    ax.semilogy(x, y, "s", color="#2B7BBA", ms=5.0, mfc="none", mew=1.5, label="QPSK (格雷码) 仿真")

    ax.semilogy(snr, m["2ASK_theory"], color="#D95F02", lw=1.8, ls="--", label="2ASK / 2FSK 相干理论")
    x, y = _mask_positive(snr, m["2ASK_sim"])
    ax.semilogy(x, y, "^", color="#D95F02", ms=5.5, label="2ASK 相干仿真")
    x, y = _mask_positive(snr, m["2FSK_sim"])
    ax.semilogy(x, y, "v", color="#E6AB02", ms=5.5, mfc="none", mew=1.5, label="2FSK 相干仿真")

    ax.semilogy(snr, m["16QAM_theory"], color="#7570B3", lw=1.8, ls="-.", label="16QAM (格雷码) 理论")
    x, y = _mask_positive(snr, m["16QAM_sim"])
    ax.semilogy(x, y, "D", color="#7570B3", ms=4.8, label="16QAM 仿真")

    ax.set_title("AWGN 信道下各数字调制方式误码率（BER）仿真与理论对比", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(r"$E_b / N_0$ (dB)", fontsize=10.5)
    ax.set_ylabel("误码率 BER", fontsize=10.5)
    ax.set_xlim(0, 14)
    ax.set_ylim(1e-5, 5e-1)
    ax.grid(True, which="both", ls=":", alpha=0.6)
    ax.legend(fontsize=8.5, ncol=2, loc="lower left", framealpha=0.92)
    fig.tight_layout()
    fig.savefig("figures/fig1_ber_modulation_comparison.png", dpi=200)
    plt.close(fig)


def plot_fig2_coherent_vs_noncoherent(data):
    snr = np.array(data["snr_main_db"])
    c = data["coherent_vs_noncoherent"]
    m = data["modulation_coherent"]

    fig, ax = plt.subplots(figsize=(8.0, 5.0))

    ax.semilogy(snr, m["2FSK_theory"], color="#1B365D", lw=1.8, label="2ASK / 2FSK 相干理论")
    x, y = _mask_positive(snr, c["2ASK_coh_sim"])
    ax.semilogy(x, y, "o", color="#1B365D", ms=5.5, label="2ASK 相干解调仿真")
    x, y = _mask_positive(snr, c["2FSK_coh_sim"])
    ax.semilogy(x, y, "s", color="#2B7BBA", ms=5.0, mfc="none", mew=1.5, label="2FSK 相干解调仿真")

    ax.semilogy(snr, c["2FSK_noncoh_theory"], color="#C0392B", lw=1.8, ls="--", label="非相干解调理论 0.5·exp(-Eb/2N0)")
    x, y = _mask_positive(snr, c["2ASK_noncoh_sim"])
    ax.semilogy(x, y, "^", color="#E67E22", ms=5.5, label="2ASK 非相干包络检波仿真")
    x, y = _mask_positive(snr, c["2FSK_noncoh_sim"])
    ax.semilogy(x, y, "D", color="#C0392B", ms=4.8, mfc="none", mew=1.5, label="2FSK 非相干包络检波仿真")

    ax.set_title("2ASK 与 2FSK 相干解调 vs 非相干解调抗噪声性能对比", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(r"$E_b / N_0$ (dB)", fontsize=10.5)
    ax.set_ylabel("误码率 BER", fontsize=10.5)
    ax.set_xlim(0, 14)
    ax.set_ylim(1e-5, 5e-1)
    ax.grid(True, which="both", ls=":", alpha=0.6)
    ax.legend(fontsize=8.8, loc="lower left", framealpha=0.92)
    fig.tight_layout()
    fig.savefig("figures/fig2_coherent_vs_noncoherent.png", dpi=200)
    plt.close(fig)


def plot_fig3_hamming(data):
    snr = np.array(data["snr_code_db"])
    h = data["hamming74"]

    fig, ax = plt.subplots(figsize=(8.0, 5.0))

    ax.semilogy(snr, h["BPSK_uncoded_theory"], color="#555555", lw=1.8, ls="--", label="未编码 BPSK/QPSK 理论")
    x, y = _mask_positive(snr, h["BPSK_uncoded_sim"])
    ax.semilogy(x, y, "o-", color="#555555", lw=1.2, ms=5.0, label="未编码 BPSK 仿真")

    x, y = _mask_positive(snr, h["BPSK_hamming74_sim"])
    ax.semilogy(x, y, "s-", color="#1B365D", lw=1.8, ms=5.5, label="BPSK + (7,4) 汉明码仿真")

    x, y = _mask_positive(snr, h["QPSK_hamming74_sim"])
    ax.semilogy(x, y, "^--", color="#27AE60", lw=1.5, ms=5.5, mfc="none", mew=1.5, label="QPSK + (7,4) 汉明码仿真")

    ax.annotate(
        "编码增益交叉点\n(约 6.0 dB 后显现纠错增益)",
        xy=(6.1, 2.1e-3),
        xytext=(6.6, 2.5e-2),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2),
        fontsize=9,
        color="#C0392B",
    )

    ax.set_title("(7, 4) 汉明码信道编解码抗噪声性能与编码增益对比", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(r"信息比特信噪比 $E_b / N_0$ (dB)", fontsize=10.5)
    ax.set_ylabel("误码率 BER", fontsize=10.5)
    ax.set_xlim(0, 10)
    ax.set_ylim(1e-5, 3e-1)
    ax.grid(True, which="both", ls=":", alpha=0.6)
    ax.legend(fontsize=9, loc="lower left", framealpha=0.92)
    fig.tight_layout()
    fig.savefig("figures/fig3_hamming74_coding_gain.png", dpi=200)
    plt.close(fig)


def plot_fig4_constellation_and_eye():
    rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # (a) QPSK 含噪星座图 (Eb/N0 = 10 dB)
    bits_q = rng.integers(0, 2, size=3000, dtype=np.int8)
    tx_q = mod_qpsk(bits_q)
    rx_q = add_awgn_complex(tx_q, eb_n0_db=10.0, bits_per_symbol=2, avg_symbol_energy=1.0, rng=rng)
    axes[0].scatter(rx_q.real, rx_q.imag, s=6, alpha=0.45, color="#2B7BBA", label="接收星座点")
    ideal_q = np.array([-1-1j, -1+1j, 1+1j, 1-1j]) / np.sqrt(2.0)
    axes[0].scatter(ideal_q.real, ideal_q.imag, s=55, marker="x", color="#C0392B", lw=2.0, label="理想星座点")
    axes[0].axhline(0, color="#888888", lw=0.8, ls="--")
    axes[0].axvline(0, color="#888888", lw=0.8, ls="--")
    axes[0].set_title("QPSK 星座图 (Eb/N0 = 10 dB)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("同相分量 I")
    axes[0].set_ylabel("正交分量 Q")
    axes[0].set_aspect("equal")
    axes[0].grid(True, ls=":", alpha=0.6)
    axes[0].legend(fontsize=8, loc="upper right")

    # (b) 16QAM 含噪星座图 (Eb/N0 = 12 dB)
    bits_16 = rng.integers(0, 2, size=6000, dtype=np.int8)
    tx_16 = mod_16qam(bits_16)
    rx_16 = add_awgn_complex(tx_16, eb_n0_db=12.0, bits_per_symbol=4, avg_symbol_energy=1.0, rng=rng)
    axes[1].scatter(rx_16.real, rx_16.imag, s=6, alpha=0.4, color="#7570B3", label="接收星座点")
    levels = np.array([-3, -1, 1, 3]) / np.sqrt(10.0)
    gx, gy = np.meshgrid(levels, levels)
    axes[1].scatter(gx.ravel(), gy.ravel(), s=45, marker="x", color="#C0392B", lw=1.8, label="理想星座点")
    axes[1].set_title("16QAM 星座图 (Eb/N0 = 12 dB)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("同相分量 I")
    axes[1].set_ylabel("正交分量 Q")
    axes[1].set_aspect("equal")
    axes[1].grid(True, ls=":", alpha=0.6)
    axes[1].legend(fontsize=8, loc="upper right")

    # (c) RRC 脉冲成形 + 匹配滤波眼图 (alpha=0.35, Eb/N0=14 dB)
    eye = simulate_baseband_rrc_link(n_symbols=400, eb_n0_db=14.0, alpha=0.35, sps=8, span=8, seed=99)
    sps = eye["sps"]
    wave = eye["rx_noisy"]
    win = 2 * sps  # 2 个符号周期窗口
    t_axis = np.linspace(-1.0, 1.0, win + 1)
    for k in range(20, 140):
        start = k * sps
        seg = wave[start : start + win + 1]
        if len(seg) == win + 1:
            axes[2].plot(t_axis, seg, color="#1B365D", alpha=0.22, lw=0.9)
    axes[2].axvline(0.0, color="#C0392B", lw=1.0, ls="--", label="最佳抽样时刻")
    axes[2].set_title("RRC 匹配滤波输出眼图 (α=0.35, 14 dB)", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("归一化时间 (t / Ts)")
    axes[2].set_ylabel("基带幅度")
    axes[2].grid(True, ls=":", alpha=0.6)
    axes[2].legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig("figures/fig4_constellation_and_eyediagram.png", dpi=200)
    plt.close(fig)


def main():
    os.makedirs("figures", exist_ok=True)
    with open("results/ber_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    plot_fig1_modulation(data)
    plot_fig2_coherent_vs_noncoherent(data)
    plot_fig3_hamming(data)
    plot_fig4_constellation_and_eye()
    print("All 4 figures saved to figures/.")


if __name__ == "__main__":
    main()
