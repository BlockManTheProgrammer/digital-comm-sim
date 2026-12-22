# 数字通信系统调制解调与抗噪声性能仿真平台 (Digital Comm Sim)

本项目基于 **Python + NumPy + Matplotlib** 搭建了一套轻量级、端到端的数字通信系统仿真平台，围绕《通信原理》核心理论，完整实现了**基带脉冲成形与匹配滤波、五种经典数字调制解调、AWGN 高斯白噪声信道、(7, 4) 汉明码信道编解码**及**多信噪比下的误码率（BER）蒙特卡洛仿真与理论曲线对比**。

---

## 目录结构

```text
digital-comm-sim/
├── README.md                                    # 项目说明、理论公式与仿真结果展示
├── requirements.txt                             # Python 依赖（numpy, matplotlib）
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── pulse_shaping.py                         # 根升余弦（RRC）脉冲成形、匹配滤波与眼图仿真
│   ├── modulation.py                            # 2ASK / 2FSK（相干&非相干）、2PSK、格雷码 QPSK/16QAM
│   ├── channel.py                               # 按 Eb/N0 精确校准噪声方差的 AWGN 信道模块
│   ├── coding.py                                # (7, 4) 系统汉明码编码与伴随式（Syndrome）纠错译码
│   ├── theory.py                                # 基于 Q 函数的各调制方式理论 BER 解析计算
│   ├── run_sim.py                               # 蒙特卡洛仿真主程序（输出 JSON 与 CSV）
│   └── plot_figures.py                          # 生成 4 张高分辨率分析图表
├── results/
│   ├── ber_results.json                         # 仿真与理论对比原始数据
│   └── ber_summary.csv                          # 各调制方式不同 Eb/N0 下的 BER 汇总表
└── figures/
    ├── fig1_ber_modulation_comparison.png       # 2ASK/2FSK/2PSK/QPSK/16QAM 仿真 vs 理论 BER
    ├── fig2_coherent_vs_noncoherent.png         # 2ASK / 2FSK 相干解调 vs 非相干包络检波对比
    ├── fig3_hamming74_coding_gain.png           # BPSK / QPSK 加入 (7, 4) 汉明码编码增益对比
    └── fig4_constellation_and_eyediagram.png    # QPSK / 16QAM 含噪星座图与 RRC 匹配滤波眼图
```

---

## 快速运行

```bash
# 安装依赖
pip install -r requirements.txt

# 1. 运行蒙特卡洛仿真（生成 results/ber_results.json 与 results/ber_summary.csv）
python -m src.run_sim

# 2. 生成全部 4 张可视化分析图表（输出至 figures/）
python -m src.plot_figures
```

---

## 核心通信原理对照

所有调制方案均采用**归一化平均符号能量 $E_s = 1$**，在统一每比特信噪比 $\gamma_b = E_b / N_0$ 基准下进行公平对比：

| 调制方式 | 比特/符号 ($k$) | 解调方式 | AWGN 信道理论 BER 公式 | 特点总结 |
| --- | :---: | :---: | --- | --- |
| **2ASK (OOK)** | 1 | 相干解调 | $Q(\sqrt{\gamma_b})$ | 实现简单，但抗噪性较 2PSK 差 3 dB |
| **2ASK (OOK)** | 1 | 非相干包络 | $\approx \frac{1}{2}e^{-\gamma_b/2}$（高 SNR） | 无需载波同步，抗噪性略低于相干解调 |
| **2FSK (正交)** | 1 | 相干解调 | $Q(\sqrt{\gamma_b})$ | 恒包络抗非线性，带宽占用大于 2PSK |
| **2FSK (正交)** | 1 | 非相干包络 | $\frac{1}{2}e^{-\gamma_b/2}$ | 接收机简单，低成本无线链路常用 |
| **2PSK (BPSK)** | 1 | 相干解调 | $Q(\sqrt{2\gamma_b})$ | 二进制调制中抗噪声性能最优 |
| **QPSK (格雷码)** | 2 | 相干解调 | $Q(\sqrt{2\gamma_b})$ | 与 BPSK 同等抗噪性下频谱效率翻倍 |
| **16QAM (格雷码)** | 4 | 相干解调 | $\approx \frac{3}{4}Q(\sqrt{\frac{4}{5}\gamma_b})$ | 频谱效率高，但对信噪比要求更高 |

---

## 仿真结果与分析

### 1. 五种数字调制方式 BER 仿真与理论对比
仿真散点与理论解析曲线高度吻合，直观验证了 **频谱效率与抗噪声可靠性之间的权衡**：
- 在相同 $E_b/N_0$ 下，2PSK 与格雷码 QPSK 误码率一致，且较相干 2ASK/2FSK 存在约 **3 dB** 的抗噪声优势；
- 16QAM 将每符号比特数提升至 4 bit/symbol，但达到相同 BER（如 $10^{-3}$）需比 QPSK 付出约 **3.7 dB** 的额外信噪比代价。

![BER Modulation Comparison](figures/fig1_ber_modulation_comparison.png)

### 2. 相干解调 vs 非相干包络检波
非相干解调省去了复杂的载波同步电路，但因包络检波引入非线性噪声恶化，在 BER = $10^{-3}$ 时较相干解调约有 **1 dB** 左右的性能损失。

![Coherent vs Noncoherent](figures/fig2_coherent_vs_noncoherent.png)

### 3. (7, 4) 汉明码信道编码增益分析
在统一信息比特信噪比 $E_b/N_0$ 下，由于汉明码码率 $R = 4/7$ 带来约 $-2.43\text{ dB}$ 的单编码比特能量分摊：
- 低信噪比区（$< 6\text{ dB}$）码字内易出现 $\ge 2$ 比特错误，超出单比特纠错能力，误码率略高于未编码；
- 高信噪比区（$> 6\text{ dB}$）单比特纠错优势显现，在 $E_b/N_0 = 8\text{ dB}$ 时误码率较未编码降低超过 **50%**，呈现明显编码增益。

![Hamming(7,4) Coding Gain](figures/fig3_hamming74_coding_gain.png)

### 4. QPSK / 16QAM 含噪星座图与 RRC 匹配滤波眼图
发送端采用滚降系数 $\alpha = 0.35$ 的根升余弦（RRC）脉冲成形，接收端级联匹配滤波后在最佳抽样时刻（$t = 0$）满足奈奎斯特无码间串扰（ISI）条件，“眼睛”清晰张开。

![Constellation and Eye Diagram](figures/fig4_constellation_and_eyediagram.png)

## ----------

- Powered by Gemini 4 Neon
