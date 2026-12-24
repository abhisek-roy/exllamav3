# gaming-rig branch

Machine-specific changes for this box, kept on top of upstream `master`. Not meant for upstream.

Hardware: RTX 4070 Ti SUPER 16 GB + RTX 2060 SUPER 8 GB (64 KB shared memory per block), Ryzen 7 5800X3D,
78 GB DDR4, models on a USB-attached NVMe (/mnt/F/LLMs). Served headless through TabbyAPI (~/Projects/tabbyAPI).

## Updating

    git fetch origin
    git rebase origin/master      # on gaming-rig; resolve conflicts, then re-test NemoChonk-Nano and Muse-Glimmer loading

## Changes on this branch

- `modules/attention_fn/bc_attn.py`: catch `BCKernelTooLarge` while pre-configuring block-causal attention
  slots. The 2060 SUPER's 64 KB shared-memory limit can't fit the 72 KB DSA kernel; without this
  NemoChonk-Nano fails to load. The affected slot falls back to the eager path at run time.
  Not reported upstream.
- `modules/attention_fn/torch.py` `_sdpa_chunks`: run SDPA with the tensors' GPU as the current CUDA device.
  torch 2.14.1's lower-right `CausalBias` dispatch checks FlashAttention support against the current device
  (the 4070), so on the 2060 it picks FlashAttention and fails with "FlashAttention only supports Ampere GPUs
  or newer". Hit while loading Muse-Glimmer-1.5-30B (autosplit's test forward on the 2060). Not reported upstream;
  drop it once torch checks the tensors' device.
