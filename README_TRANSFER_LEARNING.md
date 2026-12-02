# Transferring Pre-Trained CHIMP Weights to a New Sensor (e.g., SEVIRI → FCI)

This guide summarizes a reproducible workflow for initializing a new CHIMP model (with a different number of input channels or new sensors) using pre-trained weights from an existing model (`chimp_smhi_v6_seq.pt`).

---

## Overview of the 3-Step Workflow

1. **Compute Input Statistics (`chimp eda`):** Calculate exact channel statistics (`min`, `max`, `mean`, `std_dev`) on a representative subset of the new sensor data.
2. **Initialize Target Model (`initialize_fci_model.py`):** Instantiate the target architecture from `model.toml`, copy all matching encoder/decoder/head weights, map overlapping spectral channels into the new input stem, and embed the EDA normalization statistics (`finalized = 1.0`).
3. **Two-Stage Fine-Tuning (`chimp train`):** Train the new input stem first while keeping the pre-trained backbone frozen, then unfreeze and fine-tune the entire network.

---

## Step 1: Compute Input Normalization Statistics (`chimp eda`)

Before loading any weights, run `chimp eda` on a representative sample (covering both day and night scenes across seasons) to generate `stats/input/fci.nc`. Ensure `load_weights` is **not** set in the training config during this step.

```bash
export CHIMP_EXTENSION_MODULES="fci_baltrad_ext"

chimp eda \
  --model_config config/model.toml \
  --training_config config/training_eda.toml \
  --compute_config config/compute.toml
```

---

## Step 2: Transfer Weights & Embed EDA Stats (`initialize_fci_model.py`)

Run the initialization script to build the target model and save a ready-to-train `.pt` file (`chimp_smhi_v6_seq_fci_init.pt`):

```bash
python initialize_fci_model.py \
  --model-config config/model.toml \
  --source-weights chimp_smhi_v6_seq.pt \
  --stats-file stats/input/fci.nc \
  --output-weights chimp_smhi_v6_seq_fci_init.pt
```

### What happens under the hood:
* **Backbone & Head:** All matching parameter/buffer tensors in the 3D encoder, decoder, and quantile output head are copied directly.
* **Spectral Stem Mapping:** The 11 overlapping SEVIRI channels are copied into their corresponding positions in the 16-channel `stems.fci.1.0.weight` tensor (`(32, 12, 3, 3, 3) -> (32, 16, 3, 3, 3)`). The 5 new FCI channels (`vis_04`, `vis_05`, `vis_09`, `nir_13`, `nir_22`) are zero-initialized so they do not perturb the pre-trained representations at step 0.
* **Normalization Layer (`_extra_state`):** `t_min`, `t_max`, `t_mean`, and `t_std_dev` from `stats/input/fci.nc` are loaded into `StandardizationLayer` and `finalized` is set to `1.0`.

> **Important Note on `pytorch_retrieve.training.load_weights`:**
> By default, `load_weights` skips non-tensor dictionary entries such as `_extra_state`. The `LoadExtraStateCallback` in `fci_baltrad_ext.py` automatically loads `_extra_state` from the `load_weights` file at `on_fit_start` so `StandardizationLayer` remains finalized. Once training finishes and `module.save_model()` saves the final `.pt` file, `_extra_state` is natively preserved and no extension callback is needed for inference.

---

## Step 3: Two-Stage Fine-Tuning (`chimp train`)

In `config/training.toml`, point `load_weights` to the initialized `.pt` file and protect the pre-trained weights using a two-stage schedule:

1. **`[warmup_1]` (Stem Adaptation):** Set `unfreeze = ["model.stems.fci"]` for the first few epochs. This keeps the pre-trained 3D encoder, decoder, and quantile head completely frozen while the new 16-channel stem adapts.
2. **`[stage_1]` (Full Fine-Tuning):** Set `unfreeze = [""]` with a conservative learning rate (e.g., `lr = 1e-4` or `5e-5`) to fine-tune the entire network jointly at 2 km resolution.

```toml
[warmup_1]
input_datasets = ["fci"]
reference_datasets = ["baltrad_precip_2km"]
load_weights = "chimp_smhi_v6_seq_fci_init.pt"
unfreeze = ["model.stems.fci"]
optimizer = "AdamW"
optimizer_args = {"lr" = 2e-4}
# ...

[stage_1]
input_datasets = ["fci"]
reference_datasets = ["baltrad_precip_2km"]
unfreeze = [""]
optimizer = "AdamW"
optimizer_args = {"lr" = 1e-4}
# ...
```

Launch training:
```bash
export CHIMP_EXTENSION_MODULES="fci_baltrad_ext"

chimp train \
  --model_config config/model.toml \
  --training_config config/training.toml \
  --compute_config config/compute_gpu.toml
```

---

## Adding Additional Sensors Later (e.g., Polar-Orbiting MW)

When adding a new input sensor (such as `[input.mw]`) to the trained FCI model:
1. Add the new `[input.mw]` block to `config/model.toml` and run `chimp eda` to generate `stats/input/mw.nc`.
2. Instantiate the new multi-sensor model and copy all matching keys from the trained FCI `.pt` file (`target_sd[k].copy_(source_sd[k])`), leaving `stems.mw` freshly initialized.
3. Train `[warmup_1]` with `unfreeze = ["model.stems.mw"]` before unfreezing the full network (`unfreeze = [""]`) in `[stage_1]`.
