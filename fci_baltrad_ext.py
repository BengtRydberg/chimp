"""
fci_baltrad_ext
===============

CHIMP extension module defining 2 km FCI input data (snapped from 10-minute
to 15-minute cadence) and 2 km BALTRAD reference precipitation data.
"""
from pathlib import Path
from typing import List, Optional, Tuple, Union
import numpy as np
import torch

from chimp.utils import get_date
from chimp.data import ReferenceDataset
from chimp.data.input import InputDataset
from chimp.data.reference import RetrievalTarget
from chimp.data.baltrad import BaltradPrecip
from chimp.extensions import CHIMPCallback

FCI_CHANNELS = [
    "vis_04",
    "vis_05",
    "vis_06",
    "vis_08",
    "vis_09",
    "nir_13",
    "nir_16",
    "nir_22",
    "ir_38",
    "wv_63",
    "wv_73",
    "ir_87",
    "ir_97",
    "ir_105",
    "ir_123",
    "ir_133",
]


class FCI15MinDataset(InputDataset):
    """
    FCI input dataset on a 2 km grid that snaps native 10-minute FCI files
    to a 15-minute cadence (00, 15, 30, 45).
    """

    def __init__(self):
        super().__init__(
            dataset_name="fci",
            input_name="fci",
            scale=2,
            variables=FCI_CHANNELS,
        )
        self.stack = None

    @property
    def n_channels(self) -> int:
        return len(FCI_CHANNELS)

    def find_training_files(
        self,
        path: Union[Path, List[Path]],
        times: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, List[Path]]:
        # 1. Locate all available 10-minute FCI NetCDF files
        pattern = "fci_????????_??_??.nc"
        if isinstance(path, Path):
            raw_files = sorted(list((path / "fci").glob(pattern)))
        else:
            raw_files = sorted(
                [f for f in path if f.name.startswith("fci_") and f.suffix == ".nc"]
            )

        if len(raw_files) == 0:
            return np.array([], dtype="datetime64[s]"), []

        raw_times = np.array(list(map(get_date, raw_files)))

        # 2. Generate 15-minute target timestamps (00, 15, 30, 45)
        if times is None:
            t_start = raw_times.min().astype("datetime64[h]")
            t_end = raw_times.max()
            target_times = np.arange(
                t_start, t_end + np.timedelta64(15, "m"), np.timedelta64(15, "m")
            )
        else:
            target_times = np.sort(times)

        # 3. Match each 15-minute step to the closest FCI file (within max 7 min)
        matched_times = []
        matched_files = []
        max_delta = np.timedelta64(7, "m")

        for t_target in target_times:
            diffs = np.abs(raw_times - t_target)
            min_idx = np.argmin(diffs)
            if diffs[min_idx] <= max_delta:
                matched_times.append(t_target)
                matched_files.append(raw_files[min_idx])

        return np.array(matched_times, dtype=raw_times.dtype), matched_files


class BaltradPrecip2km(BaltradPrecip):
    """
    BaltradPrecip reference dataset on a 2 km grid (15-minute cadence: 00, 15, 30, 45).
    """

    def __init__(self):
        ReferenceDataset.__init__(
            self,
            "baltrad_precip_2km",
            scale=2,
            targets=[RetrievalTarget("reflectivity")],
            quality_index="qi",
        )


FCI = FCI15MinDataset()
BALTRAD_PRECIP_2KM = BaltradPrecip2km()


class LoadExtraStateCallback(CHIMPCallback):
    """
    Loads StandardizationLayer _extra_state from the weights file specified in
    load_weights, since pytorch_retrieve.training.load_weights skips dict entries.
    """

    def on_fit_start(self, trainer, pl_module):
        weights_path = getattr(pl_module.current_training_config, "load_weights", None)
        if not weights_path:
            return
        data = torch.load(weights_path, map_location="cpu", weights_only=False)
        state = data.get("model_state", data.get("state_dict", data))
        extra_state = {k: v for k, v in state.items() if k.endswith("_extra_state")}
        if extra_state:
            pl_module.model.load_state_dict(extra_state, strict=False)


LOAD_EXTRA_STATE = LoadExtraStateCallback()
