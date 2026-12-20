请在当前 CUE-SFDA 仓库完成一次无人值守的夜间探索：
实现并实际运行四条机制不同的路线，共八个配置。
不要只交付代码或smoke结果，不要停下来等待我确认。

目标不是给已有loss做大规模调参，而是比较：
1. 候选纠错停止条件；
2. 文本提示之间的信息传递；
3. 三维候选区域级监督；
4. 保留疑似病灶的背景干预。

一、先读现有项目，避免重复

阅读 AGENTS.md，以及：
- analysis/local_dice_research_20261219_gt_correct/PROGRESS.md
- analysis/local_dice_research_20261219_gt_correct/correct_gt_run_report.md
- src/cue_sfda/engine/local_dice_training.py
- scripts/local_dice_research/train.py
- scripts/local_dice_research/build_shared_supervision.py
- scripts/divide_conquer/README.md
- scripts/divide_conquer/protocol.py

检查本地正在运行的进程、实验状态和已有结果。
对已存在且协议一致的实现优先复用。
不要重复启动进行中的任务；不要覆盖历史实验。
若发现某条路线已有完整同协议结果，复用并注明来源，
不要假装是新实验。

二、共同起点与数据协议

- 使用正确肝癌GT重跑的W-best作为共同起点。
  历史参考：step240，Validation44 Dice约0.341754；
  以当前checkpoint和哈希为准，不误用latest。
- Train101用于无标签训练与证据构造。
- Validation44仅用于评估。
- GT必须是DWI/labels，label_value=1，禁止DWI/liver。
- GT不得进入质量分数、候选、区域匹配、区间、风格参考选择。
- Validation44属于探索性验证集，不称独立测试集。
- 首轮seed=42，不进行参数搜索。

复用W-best的Train101多视图缓存和可靠区R、FN/FP候选。
核对checkpoint身份、病例ID、空间几何及ROI。
只补充新方法必需的缓存，不开展新的大型诊断。

两级指标沿用当前已确认协议：
image-level image:prompt=0.8:0.2；
pixel-level image:prompt=0.2:0.8，cross=0，
Class-aware Local Dice前景kernel1、背景kernel5。

病例质量q：
用Train101原始质量分数的midrank ECDF映射到[0,1]，
空标准预测病例q=0。
固定该映射，禁止用Validation44重新排名。
这些分数不是校准正确率。

三、八个配置

B0_control：
原正确-GT B0。
保留当前四提示teacher/student、可靠区损失、
FN/FP方向BCE、75/25病例采样。
该组是共同训练对照。

I1_interval：
可靠区和采样不变，只替换低置信候选损失。
三个替代提示[liver tumor,HCC,hepatocellular carcinoma]
的冻结W-best概率中位数为t。
对拟纠正方向计算Local Dice可靠性r：
FN使用前景分支，FP使用背景分支，
不能使用原预测类别的错误分支。

delta=0.05+0.20*(1-q*r)
a=clip(t-delta,0,1)
b=clip(t+delta,0,1)

原FN候选且a>0.5：允许集合[a,1]；
原FP候选且b<0.5：允许集合[0,b]；
其余弃权。

令z=clamp(p.detach(),lower,upper)，
损失为KL(Bernoulli(z)||Bernoulli(p))。
区间内该项loss/gradient为0。
FN/FP分别以原候选集合数为分母，
弃权贡献0但不缩小分母；
保持原方向间系数。
不加入其他新模块。

P0_cross_prompt_uniform：
可靠区与低置信候选范围沿用共同协议，
但student每步只使用一个提示，四提示均衡轮换。
teacher使用EMA模型的其他三个提示，排除当前student提示。
teacher目标为其他三提示概率均值。
低置信方向监督仍沿用B0形式，作用于当前student输出。
不要将它实现成四提示平均student重新拟合四提示平均teacher。

P1_cross_prompt_hierarchical：
student和teacher排除规则与P0相同。
其他三提示的逐体素权重，
使用现有Local Dice算子计算各提示与其余teacher提示的一致性，
区分foreground/background；
权重detach并归一化，得到weighted_mean。
再构造：
target=q*weighted_mean+(1-q)*median(other_three_prompts)。

只在原R及合法候选内监督；
无teacher支持的方向弃权。
不要加入新提示或把HCC当作所有肝癌的等价真值。
明确记录该方案仍共享模型，不能宣称统计独立。

O0_region_pixel：
保留可靠区原损失，
以三维候选区域的前景量约束替换逐体素FN/FP硬纠错。

区域构造使用冻结W-best：
- 每个视图分别对p>=0.5提取3D连通域；
- 按参考区域与其他视图区域IoU>=0.1匹配；
- 允许分裂/合并记录，不因一个桥接体素把全部病灶合为一个；
- 不保留最大连通域，不设置小病灶体积删除阈值；
- 至少2个prompt视图和2个image视图支持，
  才启用该候选区域的新增监督；
- 无支持表示弃权，不标为背景。
保存确定性的区域ID和匹配记录，不读取GT。

对每个区域，在当前patch的U∩区域内：
计算各冻结视图前景概率之和，取Q20、Q80和中位数M。
构造前景量范围：
lower=max(0,Q20-0.1*max(M,1))
upper=min(区域有效体素数,Q80+0.1*max(M,1))

student在同一区域的概率和为m：
loss=(relu(lower-m)+relu(m-upper))/max(M,1)。

按区域等权聚合，防止大区域完全支配；
沿用原low-loss总系数。
使用pixel可靠性确定原R/U与候选支持；
不使用image质量调节范围。
跨patch区域保持全局身份，但首轮采用patch交集约束，
不得把它描述为精确的全体积优化。

O1_region_hierarchical：
其余与O0相同，
将前景量范围的相对松弛0.1改为：
slack=0.1+0.4*(1-q)。
高质量病例范围更严格，低质量病例范围更宽。
不增加体积先验，不假设每例只有一个病灶。

C0_global_style_consistency：
保留B0原训练，增加一个0.1系数的配对一致性损失。
采用温和、保持空间结构的全局强度仿射变化。
风格统计参考病例从Train101均匀抽取。
尺度限制[0.9,1.1]，偏移绝对值不超过
当前病例valid ROI强度标准差的0.1倍。
不做旋转、缩放、块打乱、病灶copy-paste。

在冻结W-best可靠前景R_F上，
用未干预teacher目标监督干预后的student；
若无可靠前景，该新增项为0。
FN/FP等基础监督仍沿用原增强样本，不把原伪标签
无条件施加在所有受干预背景上。

C1_protected_context：
与C0使用相同的额外损失系数和强度变化上限，
但只改变疑似病灶保护区外的背景。

保护区：
冻结W-best全部图像/提示视图的前景并集，
按物理距离膨胀12mm，结合spacing正确实现。
保护区内图像数值保持不变；
保护区外温和变化，边缘用连续权重过渡。
风格参考从Train101 image质量前25%的非空病例抽取，
统计取其冻结可靠背景。
新增一致性损失仍只在R_F上计算。
若保护区覆盖全部有效区域，则该新增项跳过。
不生成GT肝脏mask，不把病灶粘贴到其他病例。
这属于背景依赖干预实验，不宣称因果识别。

四、共同实现约束

- 除配置明确规定的改动，保留LoRA位置/rank、
  学习率、EMA、192³ patch、滑窗及最终推理方式。
- 保留候选存在但可靠前景缺失时可训练的修复。
- 所有证据/掩码/区间/参考统计detach，padding排除。
- 仅修改项目适配代码，不修改外部VoxTell源代码。
- 三维形态操作使用spacing，不把毫米直接当体素。
- 不引入新外部模型、标注、prototype库、梯度投影、
  双adapter、额外anchor或后处理。
- 各组使用相同基础病例/partner计划与基础增强种子；
  新模块使用独立RNG，避免额外随机调用改变共同数据流。
- P组前向次数不同，除stage steps外记录prompt forward数、
  成功optimizer steps和GPU耗时，不声称计算量完全相同。

五、夜间调度

从启动起设8小时计算预算。
不要为了凑配置数量让任何新路线始终没有真实训练结果。

1. 先完成共同资产核验、必要实现和短smoke，
   尽早启动B0/I1或已通过smoke的新路线。
   不要等待所有模块写完才启动第一组训练。
2. 最多占用两张可用GPU，每GPU一个训练进程；
   独立CPU缓存准备可以同时进行。
   不抢占其他已有作业。
3. 所有配置先覆盖到stage step60；
   再按轮次续到120、180、300。
   每轮优先覆盖不同路线，再增加同一路线预算。
4. 第一轮顺序建议：
   B0、P0、O0、C0、I1、P1、O1、C1；
   根据已就绪模块和GPU空闲动态派发，
   但不得依据验证Dice提前淘汰某条路线。
5. 每15步保存可恢复checkpoint；
   step0及60/120/180/300评估Validation44。
   首轮关闭patience，以匹配节点比较，单组最多300步。
6. 前几个真实训练步记录吞吐量和完整评估耗时，
   更新预计完成节点；
   如8小时不足，保留所有路线已完成的共同节点，
   不降低分辨率、不偷减病例、不将未跑完标为完成。
7. 预算到达时安全保存checkpoint并汇总。
   允许之后按同命令续跑。
8. 不要因研究假设尚未验证而停下来问我；
   实现错误可自主修复并保留失败日志。
   若某模块无法完成正确实现，标failed/blocked，
   继续运行其他路线，不静默替换成另一算法。

六、必要验证，不开展诊断项目

新损失做简短数学单测与CUDA smoke：
- 区间内零损失/零梯度、区间外方向正确；
- P组teacher排除student提示且没有梯度；
- 区域匹配确定性、多个小区域保留、空区域合法；
- 区域前景量处于范围内时该项梯度为0；
- 背景干预保护区内图像数值不变；
- ROI/padding、毫米膨胀、混合精度有限性；
- 共同初始模型及标准推理结果一致；
- checkpoint完整恢复模型、optimizer、EMA、scaler和全部RNG。

通过后直接运行真实实验，不停在smoke。

七、明天交付

独立输出根目录下生成：
- 实验矩阵、完整配置和起点/缓存哈希；
- 队列状态、每组实际完成节点和耗时；
- 匹配节点结果表、各组best/latest；
- Dice、mIoU、Precision、Recall、HD95、ASD，
  距离有效病例数、空预测数、预测体积；
- 每病例结果；
- 各组相对W-best及B0的变化；
- 简短报告、日志位置、复现及续跑命令。

首要比较共同60/120/180节点，
best只作为探索性补充，不能掩盖latest退化。
未完成组明确标partial。
不要根据这一晚单seed结果宣称统计显著或论文创新成立。
不要自动搜索超参数或把多个新机制叠加。