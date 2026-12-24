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

## NemoSand on NemoChonk-Nano

The optional text-mode graft uses the NemoSand v0.1.0 M4-Sparse adapter at layer index 1,
stream 2. Use the NemoChonk-Nano-95B-A7B-Preview EXL3 checkpoint with its `tekken.json`.
The donor stays on disk. The standalone DeepSeek-V4.1-Flash-1214 Engram sidecar can
be either `IQ4_NL` or `Q8_0`. ExLlamaV3 reads the quantization and row offset from its GGUF header.

- [M4-Sparse adapter bundle](https://github.com/RNA4219/NemoSand/releases/tag/v0.1.0)
- [Engram donor files](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/engram)
- [DeepSeek donor tokenizer.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/tokenizer.json)

Set these in the shell or service that launches TabbyAPI, then load NemoChonk normally.

```bash
export NEMOSAND_ENGRAM_AUTO=1
export NEMOSAND_ENGRAM_FILE=/path/to/DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf_file
export NEMOSAND_DONOR_TOKENIZER=/path/to/deepseek-v4.1-flash-tokenizer.json
export NEMOSAND_ADAPTER_DIR=/path/to/nemosand-m4-sparse-adapter-v0.1.0
```

To use Q8_0, point `NEMOSAND_ENGRAM_FILE` at that file and restart TabbyAPI. The same
adapter and hash metadata apply to both donor quants. The defaults are `NEMOSAND_ALPHA0=0.80`,
`NEMOSAND_TAU0=0.05`, and `NEMOSAND_CACHE_MB=64` for the row cache in host RAM.
Compare against `NEMOSAND_ALPHA0=0` with the same recipient checkpoint and load settings.
Setting alpha to zero bypasses the graft and requires no donor files.

The stream-2 adapter projection occupies about 72 MiB on the GPU. Prompts whose byte window splits
a UTF-8 character skip grafting for that token until the suffix is valid. Test with plain
text, short context, and drafting disabled before measuring speed or checking a draft model.
The port carries the [NemoSand license](exllamav3/modules/arch_specific/LICENSE.nemosand).
