# Whole Liver DWI experiment plan

All groups used seed 42, the same Train101/Validation44 split, DWI/liver GT (foreground label 1), raw VoxTell initialization, learning rate 1e-5, a maximum of 600 optimizer updates, and full Validation44 validation every 10 updates. The scheduler early stop ended runs at 100 or 110 updates.

- B0: migrated DWI_P_Split Dual-LoRA baseline.
- B1: B0 plus continuous three-Prompt consensus reliability weighting.
- B2: B0 plus dynamic reliable foreground/background weighting.
- B3: B1 and B2 combined.
- B4: B3 plus parameter-free spatial reliability from frozen image-view agreement and local 3x3x3 neighborhood support.

Every group started from the same SHA-pinned raw VoxTell checkpoint and wrote to an independent scheduler LAB_DIR. Selection and independent replay used Validation44 only.
