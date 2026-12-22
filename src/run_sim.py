# -*- coding: utf-8 -*-
"""
数字通信系统蒙特卡洛仿真主脚本
运行以下 3 组核心实验并保存原始统计结果到 results/ 目录：
  实验 1：2ASK / 2FSK / 2PSK(BPSK) / QPSK / 16QAM 相干解调 BER 仿真与理论对比
  实验 2：2ASK 与 2FSK 相干解调 vs 非相干解调抗噪声性能对比
  实验 3：BPSK 与 QPSK 加入 (7, 4) 汉明码信道编解码前后的编码增益分析
"""
import csv
import json
import os
import time
import numpy as np

from src.channel import add_awgn_complex, add_awgn_real
from src.coding import hamming74_decode, hamming74_encode
from src.modulation import (
    demod_16qam,
    demod_2ask_coherent,
    demod_2ask_noncoherent,
    demod_2fsk_coherent,
    demod_2fsk_noncoherent,
    demod_bpsk,
    demod_qpsk,
    mod_16qam,
    mod_2ask,
    mod_2fsk,
    mod_bpsk,
    mod_qpsk,
)
from src.pulse_shaping import simulate_baseband_rrc_link
from src.theory import (
    ber_16qam,
    ber_2ask_coherent,
    ber_2ask_noncoherent,
    ber_2fsk_coherent,
    ber_2fsk_noncoherent,
    ber_bpsk,
    ber_qpsk,
)


def _sim_ber(eb_n0_list, sim_fn, n_bits=200000, seed=2025):
    """在给定 Eb/N0 列表上运行单次蒙特卡洛仿真并返回 BER 数组"""
    rng = np.random.default_rng(seed)
    bers = []
    for snr in eb_n0_list:
        bits = rng.integers(0, 2, size=n_bits, dtype=np.int8)
        rx_bits = sim_fn(bits, snr, rng)
        err = int(np.sum(bits != rx_bits))
        bers.append(err / float(n_bits))
    return bers


def run_all_experiments(n_bits=240000):
    t0 = time.time()
    # n_bits 需同时为 4 和 8 的倍数（兼顾 QPSK、16QAM 与 Hamming(7,4)）
    assert n_bits % 8 == 0

    snr_main = list(range(0, 15, 1))  # 0 dB ~ 14 dB

    # 1. 各调制方式相干解调
    sim_2ask_coh = _sim_ber(
        snr_main,
        lambda b, snr, r: demod_2ask_coherent(add_awgn_real(mod_2ask(b), snr, 1, 1.0, r)),
        n_bits=n_bits,
        seed=101,
    )
    sim_2fsk_coh = _sim_ber(
        snr_main,
        lambda b, snr, r: demod_2fsk_coherent(add_awgn_real(mod_2fsk(b), snr, 1, 1.0, r)),
        n_bits=n_bits,
        seed=102,
    )
    sim_bpsk = _sim_ber(
        snr_main,
        lambda b, snr, r: demod_bpsk(add_awgn_real(mod_bpsk(b), snr, 1, 1.0, r)),
        n_bits=n_bits,
        seed=103,
    )
    sim_qpsk = _sim_ber(
        snr_main,
        lambda b, snr, r: demod_qpsk(add_awgn_complex(mod_qpsk(b), snr, 2, 1.0, r)),
        n_bits=n_bits,
        seed=104,
    )
    sim_16qam = _sim_ber(
        snr_main,
        lambda b, snr, r: demod_16qam(add_awgn_complex(mod_16qam(b), snr, 4, 1.0, r)),
        n_bits=n_bits,
        seed=105,
    )

    # 2. 2ASK / 2FSK 非相干解调
    sim_2ask_noncoh = _sim_ber(
        snr_main,
        lambda b, snr, r: demod_2ask_noncoherent(
            add_awgn_complex(mod_2ask(b).astype(np.complex128), snr, 1, 1.0, r)
        ),
        n_bits=n_bits,
        seed=201,
    )
    sim_2fsk_noncoh = _sim_ber(
        snr_main,
        lambda b, snr, r: demod_2fsk_noncoherent(
            add_awgn_complex(mod_2fsk(b).astype(np.complex128), snr, 1, 1.0, r)
        ),
        n_bits=n_bits,
        seed=202,
    )

    # 3. (7, 4) 汉明码信道编码增益对比（按信息比特 Eb/N0 公平比较，码率 R = 4/7）
    snr_code = list(range(0, 11, 1))  # 0 dB ~ 10 dB
    code_rate = 4.0 / 7.0
    rate_loss_db = 10.0 * np.log10(code_rate)  # 约 -2.43 dB

    def _bpsk_hamming(bits, eb_n0_db, rng):
        coded = hamming74_encode(bits)
        tx = mod_bpsk(coded)
        # 每编码比特信噪比 Ec/N0 = R * (Eb/N0)
        rx = add_awgn_real(tx, eb_n0_db + rate_loss_db, bits_per_symbol=1, avg_symbol_energy=1.0, rng=rng)
        hard_coded = demod_bpsk(rx)
        return hamming74_decode(hard_coded)

    def _qpsk_hamming(bits, eb_n0_db, rng):
        coded = hamming74_encode(bits)  # 长度必为 7 的倍数；因 n_bits 为 8 的倍数，coded 长度为偶数
        tx = mod_qpsk(coded)
        rx = add_awgn_complex(tx, eb_n0_db + rate_loss_db, bits_per_symbol=2, avg_symbol_energy=1.0, rng=rng)
        hard_coded = demod_qpsk(rx)
        return hamming74_decode(hard_coded)

    n_bits_code = 800000
    sim_bpsk_uncoded = _sim_ber(
        snr_code,
        lambda b, snr, r: demod_bpsk(add_awgn_real(mod_bpsk(b), snr, 1, 1.0, r)),
        n_bits=n_bits_code,
        seed=301,
    )
    sim_bpsk_hamming = _sim_ber(snr_code, _bpsk_hamming, n_bits=n_bits_code, seed=302)
    sim_qpsk_hamming = _sim_ber(snr_code, _qpsk_hamming, n_bits=n_bits_code, seed=303)

    # 4. 基带 RRC 脉冲成形 + 匹配滤波链路验证
    rrc_check = simulate_baseband_rrc_link(n_symbols=4000, eb_n0_db=8.0, alpha=0.35, sps=8, span=8, seed=401)

    results = {
        "meta": {
            "n_bits_per_snr": n_bits,
            "elapsed_seconds": round(time.time() - t0, 2),
            "rrc_matched_filter_check_ebn0_8db_ber": rrc_check["ber"],
            "rrc_theoretical_bpsk_8db_ber": float(ber_bpsk(8.0)),
        },
        "snr_main_db": snr_main,
        "modulation_coherent": {
            "2ASK_sim": sim_2ask_coh,
            "2ASK_theory": ber_2ask_coherent(snr_main).tolist(),
            "2FSK_sim": sim_2fsk_coh,
            "2FSK_theory": ber_2fsk_coherent(snr_main).tolist(),
            "2PSK_sim": sim_bpsk,
            "2PSK_theory": ber_bpsk(snr_main).tolist(),
            "QPSK_sim": sim_qpsk,
            "QPSK_theory": ber_qpsk(snr_main).tolist(),
            "16QAM_sim": sim_16qam,
            "16QAM_theory": ber_16qam(snr_main).tolist(),
        },
        "coherent_vs_noncoherent": {
            "2ASK_coh_sim": sim_2ask_coh,
            "2ASK_noncoh_sim": sim_2ask_noncoh,
            "2ASK_noncoh_theory": ber_2ask_noncoherent(snr_main).tolist(),
            "2FSK_coh_sim": sim_2fsk_coh,
            "2FSK_noncoh_sim": sim_2fsk_noncoh,
            "2FSK_noncoh_theory": ber_2fsk_noncoherent(snr_main).tolist(),
        },
        "snr_code_db": snr_code,
        "hamming74": {
            "BPSK_uncoded_sim": sim_bpsk_uncoded,
            "BPSK_uncoded_theory": ber_bpsk(snr_code).tolist(),
            "BPSK_hamming74_sim": sim_bpsk_hamming,
            "QPSK_hamming74_sim": sim_qpsk_hamming,
        },
    }

    os.makedirs("results", exist_ok=True)
    with open("results/ber_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 同步导出易读 CSV 汇总表
    with open("results/ber_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Eb/N0 (dB)",
            "2ASK_Coh", "2ASK_NonCoh",
            "2FSK_Coh", "2FSK_NonCoh",
            "2PSK(BPSK)", "QPSK", "16QAM",
        ])
        for i, snr in enumerate(snr_main):
            writer.writerow([
                snr,
                f"{sim_2ask_coh[i]:.6e}",
                f"{sim_2ask_noncoh[i]:.6e}",
                f"{sim_2fsk_coh[i]:.6e}",
                f"{sim_2fsk_noncoh[i]:.6e}",
                f"{sim_bpsk[i]:.6e}",
                f"{sim_qpsk[i]:.6e}",
                f"{sim_16qam[i]:.6e}",
            ])

    print(f"Simulation completed in {results['meta']['elapsed_seconds']}s.")
    print(f"RRC matched-filter check @ Eb/N0=8dB: sim BER={rrc_check['ber']:.5e}, theory={float(ber_bpsk(8.0)):.5e}")
    print("Key BER @ Eb/N0 = 8 dB:")
    idx8 = snr_main.index(8)
    print(f"  2ASK(coh)={sim_2ask_coh[idx8]:.4e}, 2FSK(coh)={sim_2fsk_coh[idx8]:.4e}, "
          f"2PSK={sim_bpsk[idx8]:.4e}, QPSK={sim_qpsk[idx8]:.4e}, 16QAM={sim_16qam[idx8]:.4e}")
    print(f"  BPSK uncoded @8dB={sim_bpsk_uncoded[8]:.4e}, BPSK+Hamming(7,4) @8dB={sim_bpsk_hamming[8]:.4e}")


if __name__ == "__main__":
    run_all_experiments()
