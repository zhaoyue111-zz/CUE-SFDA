# 假设检验

- `H_BR0_D3D4_ABLATION`：不支持D3/D4特征带来有效提升。BR0=0.34065737，BR1=0.34060334；BR0仅高约0.0000540且两组均低于A1。
- `H_BR1_D3D4_RELIABLE_BOUNDARY_RELOCATION`：不支持。BR1=0.34060334，低于A1；同体积W Top-K为0胜、5负、39平。
- `H_BR1_OVERLAP_NATURAL_MISALIGNMENT`：不支持性能提升。Overlap机制实际计算窗口对和支持体素，但Dice=0.34060305，低于A1；零重叠病例未见实质恢复，同体积W Top-K为0胜、5负、39平。

判断只基于预定义Validation44和已有诊断记录。