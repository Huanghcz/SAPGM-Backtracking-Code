# SAPGM-Backtracking-Code

用于非光滑多目标优化的 SAPGM-Back 系列算法、对比算法与可复现测试框架。

包括可调平滑衰减、固定平滑和两种曲率策略；APGMO、MPB、ESGDM、MSGDB 对比实现；
OneProx 变体与平滑最速下降兼容实现；34 个编号问题，以及可调规模矩阵、聚类、
标准和鲁棒图像复原示例。默认数据由代码生成。

## 安装与运行

需要 Python 3.10 或更新版本。在仓库目录运行：

```bash
python -m venv .venv
# 激活虚拟环境后运行：
python -m pip install -e ".[dev,image,legacy]"
sapgm-back list
sapgm-back run --problems 8 --methods back-2 mpb esgdm msgdb --starts 2 --max-iter 40 --max-total-steps 100 --output runs/quickstart
sapgm-back profiles runs/quickstart --output runs/quickstart/figures
python -m pytest -q
```

快速示例预算较小，可能在收敛前停止。完整运行、随机种子、指标定义和停止口径见
[复现说明](docs/reproducibility.md)。算法接口见[算法说明](docs/algorithms.md)，
问题分类见[问题说明](docs/problems.md)。

主要入口是 `sapgm_benchmark.algorithms.validated.solve`；旧导入路径予以保留。
`sapgm-back`、`sapgm-benchmark` 和 `nonsmooth-benchmark` 使用同一套新子命令。

运行结果保存在指定输出目录，默认示例使用 `runs/`；这些文件不进入 Git 或发行包。
算法原生成功、独立局部质量检查、外层迭代次数和总算法阶段计数分别记录。
MSGDB 仅用于已声明分量凸的问题。时间和前沿质量应结合解读，不预设算法排名。

采用 MIT 许可证。引用软件时使用实际仓库网址及版本标签或提交号，公开方法来源见
[第三方说明](THIRD_PARTY_NOTICES.md)。

## 两种缩减策略与已有结果汇总

支持 50%（`shrink_factor=0.5`）和 20%（`shrink_factor=0.8`）缩减，
缩减幅度与回溯放大倍数独立设置。默认基准比较保留三个平滑指数下的全部六种
SAPGM 配置，以及 ESGDM、MPB、MSGDB；原有方法名称继续兼容。

```bash
sapgm-back summarize combined-results.json.gz --family benchmark --output runs/summary --profiles
sapgm-back summarize image-results.json --images --family robust_batch --output runs/image-summary
```

以上命令只读取已有结果，不调用求解器。成功率、失败状态、同起点迭代数和
实际求解耗时分别保留；没有质量核验的记录不会被当作核验成功。
批量图像先在每个条件内平均各起点，再计算条件间的均值和样本标准差。

固定平滑提供两种缩减、曲率不缩减和 APGMO 四种配置。
旧版图像算法带初始曲率下限，旧版非零 TV 算法不带该下限，两者均保留为
单独接口，不能与新版基准实现混用。详见
[参数、汇总口径及使用示例](docs/curvature-reductions.md)。
