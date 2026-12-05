# CIFAR-100 时间梯度采集与离线重放

训练入口为 `scripts/train.py`。AdaLi 和 Dspike 共用仓库的 signed ECL 硬前向，默认示例为 ResNet-18、(L=2,T=4)。预设也提供 (T=2)，其他正整数时间步可在配置中设置。需要 PyTorch、NumPy 和 h5py。CPU 可读取、重放和分析，正式训练使用可用的授权 GPU。

## 反传路径和单位

输入电流 (I_t) 到发放前膜电位 (u_t=v_{t-1}+I_t)。初始状态是 (v_0=\theta/2,c_0=0)。正发放用 (u_t>\theta)，负撤回用 (u_t\le-10^{-3}) 且 (c_{t-1}\ge1)。(s_t\in\{-1,0,1\})，电荷输出为 (y_t=\theta s_t)，reset 后 (v_t=u_t-y_t)，净计数 (c_t=c_{t-1}+s_t)。没有泄漏。reset 留在计算图中，离散 count gate 只影响下一步是否允许负撤回。

`_SignedPaperEvent` 用两个归一化距离 (z_+=(u-\theta)/\theta)、(z_-=(-10^{-3}-u)/\theta) 求局部斜率。负事件符号和负距离的导数符号抵消。有效导数是 (ds/du=(f'(z_+)+\mathrm{gate}\,f'(z_-))/\theta)。电荷导数 (dy/du=\theta\,ds/du)。采集器的上游 hook 在电荷输出，(g=\partial\ell/\partial y)。内部事件的上游量为 (\theta g)，并叠加 reset 路径传回的梯度。阈值是固定 buffer。逐神经元局部 VJP 只依赖其自身轨迹，跨样本的 BN 与任务损失影响已经包含在实测 (g) 中。

AdaLi 在每轮开始用实际训练轮次和完整预算计算 logarithmic 窗宽，斜率左右尺度为 0.5。Dspike 当前路径温度固定为 1，没有温度优化器或 FDG 更新。HDF5 step 引用 run 级 `method_states.json`，相同状态跨层、跨 step 和跨 shard 只写一次。完整 checkpoint 显式保存 Python 侧状态、优化器、确定性学习率调度游标、可用的 AMP scaler、RNG 和更新计数。

## 训练

在当前训练仓库根目录运行。使用已有 (L=2) QCFS 来源和普通 ANN 教师，按需替换输出路径和空闲物理 GPU。示例采用 FP32。CUDA FP16 或 BF16 可通过 `--amp float16` 或 `--amp bfloat16` 启用。

```bash
SOURCE=results/r18_jacobian_20261125/L2_T4/qcfs/checkpoints/last.pt
TEACHER=results/resnet18_strong_source_20261024/ann_fixed400.pt
CONFIG=configs/surrogate_capture_cifar100.json
RUN_ROOT=/wdc_1tb/songfan/surrogate_capture_cifar100_l2t4

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python scripts/train.py r18-adali-l2t4 \
  --config "$CONFIG" --data data --device cuda:0 --source "$SOURCE" --teacher "$TEACHER" \
  --output "$RUN_ROOT/adali" --batch-size 512 --capture-every 64

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 python scripts/train.py r18-dspike-l2t4 \
  --config "$CONFIG" --data data --device cuda:0 --source "$SOURCE" --teacher "$TEACHER" \
  --output "$RUN_ROOT/dspike" --batch-size 512 --capture-every 64
```

GitHub `paper` 中的独立副本位于 `experiments/surrogate_capture`。进入该目录后，用训练仓库的绝对路径设置 `SOURCE`、`TEACHER` 和 `--data`。

开启采集后保存第 1 步及每隔 (N) 步的轨迹。默认每层固定抽样 128 个特征位置及最多 4 个 batch 槽位，最后的小批次相应缩小。固定 probe 默认在 0、40、80、120、160 轮使用同样的坐标和预处理。其独立抽样得到的 CIFAR 样本 ID、实际归一化输入和标签存于 `jacobians/probe_input.npz`。probe 用 eval 模式和均值 CE，不触发 optimizer 更新，运行后恢复训练模式和 RNG，保留参数梯度。probe 采样频率通过 `--probe-every` 设置。

默认保留 0、40、80、120、160 轮完整 checkpoint，另保留官方测试节点。中断后在原命令上加 `--resume`，使用最近一个完成轮次的 `latest.pt`。可用 `--stop-after-epoch 40` 在指定轮次保存并退出，原总轮次和 AdaLi 窗宽计划保持不变。采集文件按 epoch 原子写入，恢复时把未提交到最新 checkpoint 的分片转入 `interrupted/`。采集关闭时无需安装 h5py。

## 字段、形状和单位

一条轨迹对应一个 batch 槽位和一个特征位置。层内轨迹按槽位、特征位置排序，(N) 为该层该步的采样轨迹数。

| 字段 | 形状 | 含义和单位 |
|---|---|---|
| `currents`, `output` | ([N,T]) | (I,y)，进入和离开神经元的电荷单位 |
| `theta`, `initial_membrane`, `initial_count` | ([N,1]) | 正阈值、真实初始膜电位、初始净事件数 |
| `pre_reset_membrane`, `post_reset_membrane` | ([N,T]) | 发放前、reset 后的膜电位，电荷单位 |
| `spike`, `count_before`, `count_after` | ([N,T]) | 带符号事件和发放前后的净计数，无量纲整数 |
| `negative_gate`, `positive_branch_active`, `negative_branch_active` | ([N,T]) | 真实负发放资格；各分支斜率是否为非零及负分支是否通过 gate |
| `positive_spike_slope`, `negative_spike_slope` | ([N,T]) | 两个分支对 (ds/du) 的非负贡献，负分支保存 gate 之前的值，单位为电荷的倒数 |
| `effective_spike_slope` | ([N,T]) | 实际交给事件反传的 (ds/du)，含负分支 gate；乘 (\theta) 得 (dy/du) |
| `output_adjoint`, `input_adjoint` | ([N,T]) | 同次任务反传的 (g=\partial\ell/\partial y)、(h=\partial\ell/\partial I)，FP32 无 loss scale |
| `feature_indices`, `feature_shape`, `offsets` | ([F])、各维尺寸、([S,4]) | 扁平特征位置、坐标反解、每层的 step／行起点／行数／槽位数 |
| `sample_ids`, `mix_sample_ids`, `labels1/2` | 每 step 的 batch 长度 | CIFAR 原始样本 ID、混合伙伴和标签，附实际混合系数及 CutMix 矩形 |
| HDF5 文件及 step 属性 | 标量或 JSON | run、layer、method、epoch、step、RNG seed、(L,T)、来源及代码哈希、原始张量 dtype、loss scale、loss reduction、累积数、更新前后序号以及 AMP 是否跳过更新 |
| `B`（离线 NPZ） | ([N,T,T]) | 第一时间轴是输出时间，第二时间轴是输入时间；(h=B^\top g) |

浮点采集字段统一为 FP32；记录原始 dtype。FP16 下把 hook 的梯度转 FP32 后除以当次 loss scale。梯度来自裁剪和参数更新之前。FP16 动态 loss scale 遇到溢出时可跳过更新；该 step 的非有限梯度原样保存，报告单独标记。训练采集只使用子样本和同一次 backward，不计算时间矩阵。Probe 使用同一采集格式，另以 `trajectory_type=probe` 标记。

## 离线重放及 Figure 3

```bash
SHARD="$RUN_ROOT/adali/jacobians/epoch_0001.h5"

python scripts/replay_surrogate.py "$SHARD" --layer layer1.0.relu1 --step 1 \
  --scheduled-controls --matrix --output replay.npz

python scripts/replay_surrogate.py "$SHARD" --layer layer1.0.relu1 --step 1 \
  --scheduled-controls --figure3 --alpha 0.125 --output figure3.npz
```

`--matrix` 对每个单位输出时间向量调用实际神经元 autograd VJP，得到 (B) 的一行，并报告 (B^\top g) 的绝对最大误差和相对 L2 误差。native 使用记录方法和实际参数，保留原始精度以及 loss scale。shared_trace 在同一条轨迹上用一致的 FP32 计算比较四个时间反传规则，并确认共用的硬前向输出。两种模式各有独立输出字段。

`--state METHOD=PATH` 可读该方法的真实采集 HDF5 或可信 checkpoint，例如 `--state "dspike=$RUN_ROOT/dspike/epoch40.pt"`。跨方法可指定不同训练节点，参数来源写进相邻的 JSON。缺少历史参数时输出 `missing`。只有显式加 `--scheduled-controls` 才按已知确定性规则计算另一方法的参数，并在结果标记为反事实配方。这样一次训练即可重放四种规则，同时可分辨哪些状态来自真实运行。旧 J 归档的 HDF5 和独立 NPZ 可直接读取。旧归档用反事实调度时另传 `--schedule-epochs 160`。

Figure 3 的 NPZ 每行对同一轨迹和一个相邻时间对 (j,j+1) 保存 `observed`、各方法的 `predicted_*`、扰动大小、轨迹 ID、最终净计数是否相同和补偿延迟。延迟是两个扰动轨迹的累计净计数首次分开到首次重新相等的时间步数。始终未分开或未重新相等记为 −1。所有方法使用相同样本，并保留零预测。数值计算使用 (g^\top[y(I+\delta)-y(I-\delta)]) 和 (2h^\top\delta)，(\delta=\alpha\theta(e_j-e_{j+1}))。

## 完整数据打包

运行完整预算后，打包器校验完成标记、所有已提交步的分片、采样频率、随机探针和 milestone checkpoint，并生成可独立解包的 TAR 分卷和 SHA-256 索引。默认只打包采集数据、配置和指标。加 `--include-checkpoints` 可附上 0／40／80／120／160 轮的可恢复权重。小样本验证数据仅保留在本地。

```bash
python scripts/package_surrogate_capture.py "$RUN_ROOT/adali" "$RUN_ROOT/dspike" \
  --output "$RUN_ROOT/release-bundle"

TAG=surrogate-capture-cifar100-l2t4-v1
gh release create "$TAG" -R SongFan-zju/sparse-snn --target paper --draft \
  --title "CIFAR-100 signed ECL temporal gradient captures"
gh release upload "$TAG" -R SongFan-zju/sparse-snn \
  "$RUN_ROOT/release-bundle/CAPTURE_INDEX.json" "$RUN_ROOT"/release-bundle/*.tar && \
gh release edit "$TAG" -R SongFan-zju/sparse-snn --draft=false
```

## 小规模验证

用同一份已有 QCFS 来源和真实 CIFAR minibatch 检查了 FP32 的 (T=2,4,5)，以及 RTX GPU 上 FP16 的 (T=4)。采集开关对 logits、参数梯度、更新和方法状态均逐位一致。CPU 与 CUDA FP16 均验证了中断恢复后的下一轮方法状态和更新结果。合成轨迹覆盖正脉冲、负撤回、无发放、严格阈值边界和延迟补偿。

FP32 下，真实批次的 (B^\top g) 对比已记录 (h)，最大绝对误差约 (3.73\times10^{-9})。FP16 上直接 VJP 重放与实际 hook 梯度逐位一致，单位向量构造后再用 FP32 乘回的最大绝对误差约 (3.67\times10^{-5})，来自原始 FP16 的逐步舍入。旧 J 归档回放的最大绝对误差为 (3.55\times10^{-15})。Figure 3 已用两种方法实存状态导出 32 条轨迹的 96 个相邻时间对。

短测 batch 8、(T=4)、4 槽位 × 128 特征 × 17 层。GPU 峰值 allocated 约 339 MiB，采集相对关闭增加约 1.4–2.2 MiB。匹配 CPU 短测中，每个采样步增加约 0.28–0.35 秒，含首次 HDF5 建表和写入；GPU 单步计时在其他作业并发时波动较大。FP32 单步分片约 1.83–1.96 MB。按 512 batch、160 轮、每 64 步采样一次保守估算，每个方法的轨迹及 probe 约 0.5 GB，checkpoint 另计。真实写入大小取决于轨迹可压缩性和每片采样数。

可用 `scripts/check_surrogate_capture.py --help` 查看复现参数。验证数据未纳入 Git 或 Release。
