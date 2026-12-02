"""
Initialize a 16-channel FCI CHIMP model from a pre-trained 12-channel SEVIRI
model and EDA statistics, saving a clean .pt weights file.
"""
import logging
from pathlib import Path
import click
import torch
import xarray as xr

from chimp.training import read_model_config, compile_architecture

FCI_TO_SEVIRI_MAP = {
    2: 1,   # vis_06 <- VIS006
    3: 2,   # vis_08 <- VIS008
    6: 3,   # nir_16 <- IR_016
    8: 4,   # ir_38  <- IR_039
    9: 5,   # wv_63  <- WV_062
    10: 6,  # wv_73  <- WV_073
    11: 7,  # ir_87  <- IR_087
    12: 8,  # ir_97  <- IR_097
    13: 9,  # ir_105 <- IR_108
    14: 10, # ir_123 <- IR_120
    15: 11, # ir_133 <- IR_134
}


@click.command()
@click.option("--model-config", default="config/model.toml", type=click.Path(exists=True, path_type=Path))
@click.option("--source-weights", default="chimp_smhi_v6_seq.pt", type=click.Path(exists=True, path_type=Path))
@click.option("--stats-file", default="stats/input/fci.nc", type=click.Path(exists=True, path_type=Path))
@click.option("--output-weights", default="chimp_smhi_v6_seq_fci_init.pt", type=click.Path(path_type=Path))
def init_model(
    model_config: Path,
    source_weights: Path,
    stats_file: Path,
    output_weights: Path,
):
    logger = logging.getLogger(__name__)

    # 1. Build target FCI model from config
    model_cfg = read_model_config(logger, Path("."), model_config)
    target_model = compile_architecture(model_cfg)
    target_sd = target_model.state_dict()

    # 2. Load source SEVIRI state_dict
    ckpt = torch.load(source_weights, map_location="cpu", weights_only=False)
    source_sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    # 3. Transfer all matching weights + map SEVIRI stem channels -> FCI stem
    copied = 0
    for src_key, src_tensor in source_sd.items():
        if not isinstance(src_tensor, torch.Tensor):
            continue

        if src_key == "stems.seviri.1.0.weight":
            dst_tensor = target_sd["stems.fci.1.0.weight"]
            dst_tensor.zero_()
            for fci_idx, seviri_idx in FCI_TO_SEVIRI_MAP.items():
                dst_tensor[:, fci_idx, ...] = src_tensor[:, seviri_idx, ...]
            copied += 1
        elif src_key == "stems.seviri.1.0.bias":
            target_sd["stems.fci.1.0.bias"].copy_(src_tensor)
            copied += 1
        elif src_key in target_sd and target_sd[src_key].shape == src_tensor.shape:
            target_sd[src_key].copy_(src_tensor)
            copied += 1

    target_model.load_state_dict(target_sd, strict=False)
    click.echo(f"Transferred {copied} parameter/buffer tensors from {source_weights.name}.")

    # 4. Load exact EDA stats into StandardizationLayer and finalize it
    with xr.open_dataset(stats_file) as ds:
        layer = target_model.stems["fci"][0]
        layer.t_min.copy_(torch.tensor(ds["min"].values, dtype=layer.t_min.dtype))
        layer.t_max.copy_(torch.tensor(ds["max"].values, dtype=layer.t_max.dtype))
        layer.t_mean.copy_(torch.tensor(ds["mean"].values, dtype=layer.t_mean.dtype))
        layer.t_std_dev.copy_(torch.tensor(ds["std_dev"].values, dtype=layer.t_std_dev.dtype))
        layer.finalized.fill_(1.0)
    click.echo(f"Loaded and finalized FCI stats from {stats_file}.")

    # 5. Save clean .pt file containing both weights and _extra_state
    torch.save({"state_dict": target_model.state_dict()}, output_weights)
    click.echo(f"Saved initialized FCI model weights to: {output_weights}")


if __name__ == "__main__":
    init_model()
