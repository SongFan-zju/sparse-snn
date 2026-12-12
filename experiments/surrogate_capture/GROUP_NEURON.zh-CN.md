# Group Neuron 的轨迹梯度与训练入口

从仓库根目录进入 `experiments/surrogate_capture` 运行下文命令。这里的训练入口、配置和测试使用本目录的 `src`。仓库根目录保留历史实现。预设描述训练方式，实验数字另见结果目录。

## GN 的 J 如何得到

训练前向始终使用 [四成员 GN](src/conversion/group_neuron.py)。给定层阈值 $\theta$，相邻成员的阈值间隔为 $q=\theta/4$，初始膜电位为 $q/2$。每步先累加输入电流，再统计达到 $q,2q,3q,4q$ 的成员数，输出电荷为该计数乘以 $q$，膜电位减去输出电荷。四成员与 QCFS 级数 L 相互独立。

令 $S_t=\sum_{i=1}^t I_i$，$C_t$ 表示累计发放数。反向对同一条轨迹共享的初相位 $a$ 积分，密度为 $\max(1-|a/q-1/2|,0)/q$。给定电流和阈值，记 $b_{t,k}$ 为使 $C_t\geq k$ 的初始膜电位下界。GN 每步最多增加四次，已有计数不能撤回，所以

$$
b_{t,k}=\min\{b_{t-1,k},\max(b_{t-1,k-4},kq-S_t)\}.
$$

其中 $b_{t,k}=-\infty$ 对 $k\leq0$ 成立，$b_{0,k}=+\infty$ 对 $k>0$ 成立。若上一步已有 $k$ 次发放，这一步必然达标。否则上一步要有至少 $k-4$ 次发放，且 $a+S_t\geq kq$。两条路径给出上式。

用 $F_q$ 表示相位分布函数。平均累计电荷为 $Q_t=q\sum_{k=1}^{4t}[1-F_q(b_{t,k})]$，$Q_0=0$。**Full J** 使用 $J_{tj}=\partial (Q_t-Q_{t-1})/\partial I_j$，反传直接算 $J^\top g$。边界相同时取所有输入同时正向扰动的一侧导数。这个结论针对局部条件均值，不保证全网硬损失下降。

[Signed ECL](src/conversion/triangular_density_horizon.py) 每步最多增加一次，还可撤回一次，使用不同的边界递推。相同电流下两者甚至可能产生相反的更新方向，见[回归测试](tests/test_group_credit.py)。[可选二阶项](src/conversion/group_curvature.py) 以固定硬电荷为中心，使用一次随机探针估计 CE+KD 的 Gauss–Newton 对角项，只用于 ResNet-18 的 L=4、T=4 配置。

## 训练与验证

使用兼容的 PyTorch 和 torchvision，CUDA 加速需要 Triton。以下环境变量分别指向 CIFAR-100 目录、对应骨干与 L 的 QCFS 权重、冻结的 ReLU 教师权重。数据和权重由运行者提供。ResNet-18 和 VGG-16 使用 ResNet-18 教师，ResNet-20 使用 ResNet-34 教师。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/train.py resnet18_l4_t4_gn_full_j \
  --config configs/gn_resnet18.json --device cuda:0 --amp bfloat16 \
  --data "$DATA" --source "$SOURCE" --teacher "$TEACHER" --output runs/gn_j
```

- [ResNet-18](configs/gn_resnet18.json)、[ResNet-20](configs/gn_resnet20.json)、[VGG-16](configs/gn_vgg16.json) 采用同一命名规则。L/T 为 2/2、2/4、4/2、4/4，各有 `gn_full_j`、`gn_sigmoid`、`gn_dspike`、`gn_adali`。4/4 另有 `gn_atan` 和 `gn_triangular`。将示例中的实验名替换成 `resnet18_l4_t4_gn_curvature` 可启用二阶修正。
- 同一组对照使用相同来源、教师和种子，按相同轮次比较官方测试集 Top-1。可加 `--teacher-target-cache cache/kd` 复用同批增强样本的蒸馏目标。GN 不支持 signed ECL 的轨迹采集选项。
- [ImageNet-1K 入口](scripts/train_imagenet1k.py) 接受 `--stage gn_full_j` 或 `--stage gn_sigmoid`，T 为 2 或 4。使用 `python scripts/train_imagenet1k.py --help` 查看权重、数据清单和训练参数。这里仅提供代码。

断点恢复时沿用原命令并加 `--resume`。从已完成的 160 轮继续到 200 轮时，先准备一个新目录，再从中恢复。保留优化器和随机状态，学习率与 AdaLi 窗宽固定在原日程终点，每 10 轮评估一次。仅加载可信的本地检查点。

```bash
python scripts/prepare_gn_continuation.py runs/gn_j/epoch160.pt runs/gn_j_tail
python scripts/train.py resnet18_l4_t4_gn_full_j --resume \
  --config runs/gn_j_tail/experiments.json --output runs/gn_j_tail \
  --device cuda:0 --amp bfloat16 --data "$DATA" --teacher "$TEACHER"
```

另有独立的 [ECL 随机初始化实验](configs/ecl_scratch.json)。学生从随机权重开始，采用四步 signed ECL、一阶 Full J 和固定阈值 2，教师使用预训练 ResNet-18。该学生没有 QCFS 来源，因此不标 L。

```bash
python scripts/train.py ecl_scratch --config configs/ecl_scratch.json \
  --data "$DATA" --teacher "$TEACHER" --device cuda:0 --amp bfloat16 --output runs/ecl_scratch
```
