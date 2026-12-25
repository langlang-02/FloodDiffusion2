# G1 FD2 · 30 Hz
Use four CUDA GPUs and the sibling FloodDiffusion A0 environment plus this repository's dependencies. Set G1_PACK and G1_VAE to the absolute packed directory and best.pt from that run. Set ENCODER to a local Wan-AI/Wan2.1-T2V-1.3B directory containing models_t5_umt5-xxl-enc-bf16.pth and google/umt5-xxl tokenizer files. Use a fresh absolute RUN directory.

```bash
set -eu
: "${G1_PACK:?}" "${G1_VAE:?}" "${ENCODER:?}" "${RUN:?}"
export G1_PACK G1_VAE
python -m pip install -r requirements-a0.txt
mkdir -p "$RUN"/{logs,cache,configs,checkpoints,reports,videos}
printf '%s\n' "$ENCODER" > "$RUN/configs/encoder_path.txt"
export G1_VAE_SHA256=$(sha256sum "$G1_VAE" | cut -d' ' -f1)
sed -E "s/(\"vae_sha256\": \")[a-f0-9]+/\\1$G1_VAE_SHA256/" configs/a0_30fps.json > "$RUN/configs/train.json"
torchrun --standalone --nproc-per-node=4 scripts/prepare_g1_fd2_30fps.py "$RUN/cache/g1"
torchrun --standalone --nproc-per-node=4 scripts/train_g1_fd2_30fps.py "$RUN" --fixed-steps 125000
```

Read the ema field in checkpoints/latest.pt. The fixed run targets the historical selected step with the original 300k cosine schedule. Validation loss is retained. It skips TMR ranking, videos, baseline and early stopping. Historical selection averaged single and streaming validation R@3. The original evaluation path requires the separate G1LatentTMR stack, evaluator VAE, legacy baseline and local assets. Those are not bundled. Historical training resumed on three GPUs after step 197000, beyond the selected checkpoint. No bitwise equivalence is assumed. Reuse a RUN only to resume training with the same cache and config, skipping preparation.

The original dataset license restricts generative uses that function as commercial substitutes. Check eligibility and intended use before training.
