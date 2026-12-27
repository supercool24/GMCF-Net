# GMCF-Net

GMCF-Net 的多站阵列二维源定位代码，包含模型、训练、测试和绘图脚本。

## 环境依赖

- Python 3.10+
- PyTorch（GPU 训练需安装与本机 CUDA 匹配的版本）
- NumPy
- SciPy
- MATLAB

GPU 可选，CPU 也能运行。`train.py` 在检测到至少两张 CUDA 显卡时会自动启动两进程 DDP。

安装 Python 依赖：

```bash
python -m pip install -r requirements.txt
```

如需 GPU 训练，请先按本机 CUDA 环境安装对应的 PyTorch GPU 版，再安装其余依赖。

## 各文件的作用

| 文件 | 作用 |
| --- | --- |
| `gmcf_model.py` | 定义 GMCF-Net 模型（SAFM、MFE 和全连接回归头），以及推理权重加载函数 `load_weights`。运行 `python gmcf_model.py` 可查看默认参数量。 |
| `train.py` | 按需生成多站阵列训练/验证数据并训练模型，支持自动双卡 DDP、联合训练到坐标微调的两阶段训练、指标记录和断点续训。默认权重与日志保存在 `runs/gmcf_online`。 |
| `test_fig6.py` | 加载训练好的权重，按 Fig. 6 协议生成测试数据，比较 10 站和 6 站输入下的定位结果，输出预测、绘图数据和指标文件。 |
| `plot_fig6.m` | 读取 `test_fig6.py` 生成的 `fig6_data.mat`，绘制 Fig. 6 并导出 PNG、PDF 和 FIG 文件。 |
| `README.md` | 项目说明。 |

## 基本运行方式


```bash
# 训练
python train.py

# Fig. 6 测试
python test_fig6.py --weights runs/gmcf_online/best.pt
```

测试结果默认写入 `results`，其中包含 `fig6_predictions.csv`、`fig6_data.mat` 和 `fig6_metrics.json`。随后在 MATLAB 中运行：



图形默认输出到 `figures`，包括 `fig6.png`、`fig6.pdf` 和 `fig6.fig`。
