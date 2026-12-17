# VoxTell native patch audit
Shapes and dtypes in forward order (B,C,D,H,W for spatial tensors):
- Qwen: (1, 1, 2560) torch.float32
- encoder 0: (1, 32, 192, 192, 192) torch.float16
- encoder 1: (1, 64, 96, 96, 96) torch.float16
- encoder 2: (1, 128, 48, 48, 48) torch.float16
- encoder 3: (1, 256, 24, 24, 24) torch.float16
- encoder 4: (1, 320, 12, 12, 12) torch.float16
- encoder 5: (1, 320, 6, 6, 6) torch.float16
- position: (1728, 1, 2048) torch.float32
- conditioned query: (1, 1, 2048) torch.float32
- projection 0: (1, 1, 32) torch.float16
- projection 1: (1, 1, 2048) torch.float16
- projection 2: (1, 1, 4096) torch.float16
- projection 3: (1, 1, 8192) torch.float16
- projection 4: (1, 1, 10240) torch.float16
- output logits: (1, 1, 192, 192, 192) torch.float16
Projected text (prompt only): (1, 1, 2048) torch.float16.
Encoder skips are patch-specific and reusable. Scale 4 is projected and flattened in H,W,D order.
The transformer attends to this memory with the registered positional buffer. Its output is patch- and prompt-specific.
Transfer this query before all five projections. The decoder reverses the list and concatenates multi-head fusion maps at intermediate scales.
Final visual features have the first skip shape, depend on the injected query and contract with projection 0 to give logits.
Self reinjection max absolute error: 0.0.