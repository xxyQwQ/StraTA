# Framework Setup

## Dependencies

Clone the repository and navigate to the directory:

```bash
git clone https://github.com/xxyQwQ/StraTA.git
cd StraTA
```

Create a conda environment:

```bash
conda create -n strata python=3.10
conda activate strata
```

Run the installation script:

```bash
bash ./examples/setup/scripts/install_package.sh
```

## Utilities

The checkpoints are saved in `fp32` by default. Convert them to `bf16` with the following command:

```bash
python ./examples/setup/convert_checkpoint.py \
    --load_path <path_to_fp32_checkpoint> \
    --save_path <path_to_bf16_checkpoint>
```
