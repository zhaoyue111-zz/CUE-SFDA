接管 CUE-SFDA 的下一轮实验，当前分支：
cross-modal-consensus-reconstruction。

本轮任务覆盖现有 task_history.md 中与下面要求冲突的旧实验设置。
请先保存旧任务说明为历史记录，再将当前有效任务更新为本说明。
完成代码、必要检查、实际训练、评估和结果汇总，不要只生成计划。
遵守现有调度器的运行权限，不终止其他用户进程，不启动重复实验。

一、研究目标与本轮主线

目标是提升 WCH_MRI145 DWI 肝癌分割。
历史最好验证 Dice=0.3830578438，作为目标线而非必须构造出的结果。

本轮主线：
1. 使用当前 Class-aware Local Dice，从原始 VoxTell 重新建立共同初始化。
2. 在该初始化上建立当前指标体系的 B0。
3. 检验静态正负语义证据是否超过单纯加强 FP BCE。
4. 有效后再加入有提示证据的局部补全。
5. 多 prompt 熵仅作为更新阶段的独立小消融；有效才合并。

禁止强制加载旧 PE 训练得到的 P3a@300。
禁止将 PE 权重训练出来的初始化改名为 Dice 初始化。
禁止根据需要分别为不同实验挑选不同共同起点。

二、先阅读现有结果，避免重复已有失败实验

优先阅读：
- analysis/hierarchical_cross_modal_dice/REPORT.md
- analysis/hierarchical_dice_self_training/REPORT.md
- analysis/p3a_multiview_recovery/REPORT.md
- analysis/p3a_rdf_recovery_gpu0/REPORT.md
- analysis/hierarchical_dynamic/REPORT.md
- outputs/p3a_stage2_low_confidence/REPORT.md

已有结论：
- local_sum/k5 的 Class-aware Prompt-only 在 union 错误检测中有优势。
- 前景1³/背景5³的Local Dice已有离线及训练实验，不能宣称首次提出。
- Local Dice 的离线优势没有自动转化为明显训练收益。
- 多视图 union 新增候选噪声很高，禁止直接作为新增前景标签。
- 普通软区间监督、全图置信度加权和动态缓存刷新已有负结果。
- FP候选约0.91精确率属于历史特定配置，不是当前新候选的已知精确率。

不要重跑完整不确定性benchmark、全部窗口或大规模融合权重搜索。

三、固定基础协议

数据：
/data/hilab/datasets/WCH_MRI145/DWI/images
使用现有 split.json：Train101 / Validation44。
44例虽然历史目录叫test，本轮允许用于选checkpoint、early stopping和少量配置选择。
Train101标签不得进入采样、掩码、参考库、候选生成和训练决策。
GT审计只能在这些结果冻结之后独立执行。

固定：
- seed=42；
- patch=192³；
- 原有VoxTell预训练权重；
- LoRA rank=8；
- 初始lr=1e-5；
- 保留现有可训练LoRA模块；
- 原有滑窗与Gaussian logits融合；
- 主评估提示固定为liver cancer。

固定提示集合和顺序：
[liver cancer, liver tumor, HCC, hepatocellular carcinoma]

这四个提示用于质量评价、候选和多提示目标。
不要在中途切换提示集合或把四个提示当成严格独立专家。
延续现有四提示平均概率训练定义，所有比较组一致。
BCE使用已修复的稳定概率混合实现：
log_p=logsumexp(logsigmoid(z_k))-log(4)
log_1mp=logsumexp(logsigmoid(-z_k))-log(4)。

可靠区域目标为teacher多提示软目标；
FN方向目标为1、FP方向目标为0。
禁止再次把teacher_target的elementwise BCE复用于FN/FP硬目标。

四、明确两级指标，禁止PE混入Local Dice掩码

病例级：
- Global Pairwise Foreground Soft Dice；
- Image:Prompt=8:2；
- 标准预测为空的病例强制低质量；
- 按现有规则固定High/Low分组。

像素级：
- 使用经过核对的LocalSum形式Class-aware Local Dice；
- 分子分母同时加epsilon，沿用现有1e-6；
- 默认前景1³、背景5³；
- Image:Prompt=2:8，Cross=0；
- 标准预测类别确定前景/背景分支；
- 前景、背景分别Otsu；
- padding排除。

复用现有已经实现的公式与缓存接口，不重新发明Local Dice。
核对local与local_sum历史差异，明确本轮实际调用的函数、邻域与epsilon。
不要用目录名pixel_pe_cache_dir判断指标；在manifest中写入真实算法名称及版本。

本轮先锁定这一配置，不搜索邻域和融合权重。
如果实际接口不支持类别分别取邻域，按已有hierarchical_dice_self_training实现接入。

五、Stage W：从原始VoxTell训练Dice共同初始化

目的：
得到由当前指标体系训练产生的最好初始化，而不是复现固定第300步。

训练病例从全部Train101均匀采样。
对每个病例使用其Local Dice可靠像素学习，
不是只训练High病例，也不是把Low病例整体丢弃。

初始R/U：
由原始冻结VoxTell的多视图预测和Local Dice生成，Stage W内固定。
teacher/student按共同多提示定义进行可靠区域Balanced BCE+Dice学习。
保留必要的前景有效patch条件，不对无依据的背景patch制造前景标签。

预算：
- 最多1000名义iterations；
- 每30步评估Validation44；
- early stopping patience=5次评估；
- 最佳判据为病例宏平均Dice，严格改善才替换best；
- latest用于恢复，best用于下一阶段初始化。
- 同时记录Precision、Recall、前景体积及空预测，但不事后随意修改选择规则。

不要求best发生在300。
记录best实际iteration、successful optimizer steps和完整配置。

Stage W结束后：
1. 冻结W-best，作为所有后续组共同初始化和参考教师。
2. 用W-best统一生成Train101图像/文本多视图。
3. 统一刷新一次Local Dice的R/U、病例质量路由和FN/FP候选。
4. 后续组共享这些缓存。
5. Validation44分组使用同一冻结模型和训练集确定的分组规则，不用验证GT分组。

所有缓存绑定同一W-best hash。
不得用新checkpoint配旧PE缓存，也不得仅改配置名称复用不匹配缓存。

六、共同初始化后的训练控制

后续所有组：
- 从完全相同W-best学生参数开始；
- 新阶段teacher统一初始化为W-best学生参数；
- 优化器统一重新初始化；
- 使用相同采样和增强种子；
- High/Low病例采样75:25，Low保留训练权限；
- 相同基础损失、学习率、EMA与评估频率；
- EMA保持0.99、每100次成功optimizer step更新；
- 每组最多新增700 iterations，patience=5；
- 步数使用stage_step，另记录global_iteration，禁止硬编码从300恢复。

额外参考/锚点抽样使用独立RNG，不能改变基础病例和增强采样序列。
各组保留best/latest及真实恢复状态。
不新增学习率、EMA、提示集合的调参组合。

七、B0：当前Dice体系基线

B0沿用：
- 可靠区域Balanced BCE+Dice；
- 低置信区域中原有多提示投票、证据Otsu和FN/FP Directional BCE；
- 稳定梯度实现；
- 当前Local Dice R/U。

B0不加新语义库损失、不加熵项、不加动态刷新。
记录它相对W-best是改善还是退化。
即使未超过0.38306，也允许完成下一阶段的少量机制实验，
不得无限回到“复现历史PE”的循环。

八、静态正负证据库及B1实验

用冻结W-best，仅从Train101建立：

正证据：
- Local Dice可靠区域内的非空前景；
- 每例限额，避免大病灶占满库。

负证据：
- 原有投票与Otsu得到的FP纠正候选；
- 称为FP candidates，不当作GT确认的FP；
- 不把所有背景纳入负库；
- 保留少量代表性局部条目，不平均成一个全局背景prototype。

第一版库固定不刷新。
不保存全量三维feature maps；采用有限局部token/区域描述与分块读取。
参考选择排除查询病例自身，避免跨病例复用实验退化为自匹配。
初始每个查询使用少量、正负预算相近的参考，例如各8个；不搜索K。

在写新loss前，检查VoxTell真实模型接口：
- 文本经prompt decoder和多尺度projection参与解码；
- 不能直接拿原始Qwen向量和不同维度视觉特征做cosine；
- 不能在完全冻结且与可训练参数无关的特征上计算无效loss；
- 正负参考停止梯度，当前查询侧必须能反传到现有LoRA。

选择原生具有对应关系的prompt-conditioned解码表征，
以正证据保持、难负证据抑制构造一个简单对比/间隔损失。
在方法说明中给出准确公式、张量位置及梯度路径，
不要仅写“contrastive loss”。
禁止只把同一FP logit的BCE重复一遍后改名为语义排斥。

运行：
B1-control：B0+额外FP BCE；
B1：B0+静态正负语义证据机制。

两者匹配额外负监督位置/预算及优化步数。
B1-control不使用正负特征相似性；B1允许利用其他病例的正负证据。
必要的正区域保持项在两组一致，避免把正锚点收益误认为语义排斥收益。

新损失系数仅尝试0.05、0.10。
先各新增180步筛选；选择一个设置完成预算。
B0使用同阶段节点作比较。
如果B1既未超过B0，也未超过B1-control，停止该语义库路线，
不继续加补全或动态库掩盖负结果。

九、E1：多prompt熵只参与更新阶段，作为独立消融

不要用熵重新生成R/U，不用熵修改病例High/Low分组。
不做全ROI熵最小化，不做熵倒数全图加权，
不改变teacher EMA规则，以免同时改变多个因素。

熵定义：
p_bar=mean_k sigmoid(z_k)
H_prompt=-p_bar*log2(p_bar)-(1-p_bar)*log2(1-p_bar)。

熵项只在已有明确监督方向的位置启用：
- Local Dice可靠前景，或已有FN/FP方向候选；
- 至少3/4个冻结参考prompt对该监督方向达成一致；
- 当前student的融合预测方向与参考监督方向一致。
- 方向不一致的位置只使用原有BCE纠正，不用熵把错误方向变得更自信。
- 不把全图稳定背景加入熵目标。

在有效前景、有效负候选上分别求均值，再对非空方向平均，
避免数量主导。
上述掩码全部detach。
L_entropy为这些位置H_prompt的均值。

E1=B0+lambda_entropy*L_entropy。
仅固定lambda_entropy=0.01，先新增180步；
记录熵项梯度相对基础梯度的量级。
如果出现明显压倒基础梯度的尺度问题，只允许据尺度做一次修正，
不得借验证结果大规模搜索系数。

目的仅是验证“在方向已可信的位置锐化多提示预测”是否有益；
不宣称它提供新标签或解决共同漏检。
特别检查是否压低提示多样性、损伤软边界、降低Recall。

E1无收益则丢弃，不继续调温度。
若B1和E1各自有效，再补一组B1+entropy判断是否互补；
不要默认单独有效就必然能相加。

十、B2：只有B1有效，才加入有提示证据的局部补全

候选来自已有多prompt/图像view的前景支持，
邻域只限制搜索范围，不能通过膨胀直接赋前景1。

- 优先考虑可靠前景附近、被部分提示支持的遗漏位置；
- 独立候选必须具有自己的多提示支持，不要求所有病灶连接现有核心；
- 无任何提示响应的位置保持未知；
- 正负证据明显冲突时保持未知；
- 邻域基于实际预处理后spacing，避免厚层方向盲目5³扩张；
- 使用分块/有限候选监督，不改变全图背景标签；
- 保留原N1强候选，新增候选采用单独较弱损失；
- 明确与旧S3软区间、union直接补全的区别。

新增损失系数先固定0.05，不再展开搜索。
B2=B1+局部补全，其他设置与B1一致。

重点验证：
新增真实前景数量、误加背景数量、FN变化、Precision/Recall和Dice，
而不仅是预测体积增长。

动态双池暂不实现。
只有静态证据+B2实际带来收益后，再提出最多一次受限刷新，
作为后续可选实验，不作为本轮必需交付。

十一、执行顺序与停止条件

1. 检查当前GPU/CPU/RAM/磁盘及其他任务。
2. 实现并验证真实Local Dice接入，训练Stage W。
3. 生成W-best绑定的共享缓存与静态正负证据。
4. 双GPU并行执行B0和E1短程。
5. 双GPU执行B1-control和B1的必要短程配置。
6. 完成有希望的组；无效分支停止。
7. B1有效才运行B2；E1有效才补对应组合。
8. 汇总所有实际运行结果，包括失败与停止项。

旧0.3524/0.3774/0.38306只列历史参照。
当前同协议比较以W-best和B0为准。
最终同时说明是否超过0.38306，不通过更换主提示或漏掉空预测提高数字。

十二、必要验证与报告

只做直接影响实验正确性的检查：
- 新初始化零更新评估与保存恢复一致；
- R/U来自Local Dice，padding排除；
- train/validation不混用；
- 高低质量病例均实际参与；
- 稳定BCE在饱和错误预测上有有限非零梯度；
- FN目标1、FP目标0；
- 语义loss确实更新现有LoRA，参考分支停止梯度；
- 熵仅出现在指定损失，不进入R/U；
- 各组基础采样序列相同；
- best/latest可恢复且指纹不丢失。

输出至新的独立实验目录，不覆盖历史结果。
保留：
- resolved configs、git SHA、split/权重/cache hash；
- W-best实际步数与选择依据；
- 各组完整验证曲线和逐病例指标；
- Dice、Foreground IoU、两类mIoU、Precision、Recall、HD95、ASD；
- 空预测数、前景体积、实际有效更新次数；
- 正负证据覆盖、候选数量及离线正确性；
- TP误伤与FP纠正、新增FN恢复；
- 三类loss及梯度量级；
- 不同prompt的辅助评价，但主提示保持固定；
- 一页结果表、方法公式、失败原因和复现命令。

44例为研发验证集，结果不写成独立测试泛化性能。
若最佳方法超过B0且超过0.38306，再补一个种子的B0/最佳方法对照，
不扩大整套搜索。

更新进度文件，提交代码、配置和脱敏汇总。
不上传原始影像、GT、全量预测或大型feature缓存。