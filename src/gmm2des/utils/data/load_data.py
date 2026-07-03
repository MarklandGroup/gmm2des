"""
Loads data into appropriate dataset classes.
"""

from typing import Any
import torch
from gmm2des.data.linear import LinearSpectrum, PulseProfile
from gmm2des.data.system import SystemSpectra
from pathlib import Path
from gmm2des.utils.utils import loadFile
from omegaconf import open_dict, DictConfig


def loadLinearData(data_cfg: DictConfig[str, Any]) -> LinearSpectrum:
    """
    Loads linear spectrum data from a file and returns a LinearSpectrum object.

    Arguments
    ----------
    data_cfg: DictConfig
        A dictionary containing the configuration for loading the linear spectrum data.
        Must include the key 'filename' with the path to the data file.

    Returns
    --------
    LinearSpectrum
        A LinearSpectrum object containing the loaded linear spectrum data.
    """
    data_dir = Path(data_cfg["data_dir"])
    filename = data_dir / data_cfg["filename"]
    x, y = loadFile(filename)  # Expect the file to contain a tuple of (x, y) data
    x, y = torch.tensor(x).float(), torch.tensor(y).float()  # Convert to torch tensors
    return LinearSpectrum(axis=x, spectrum=y, **data_cfg)


def loadAxis(data_cfg: DictConfig[str, Any], key: str) -> torch.Tensor:
    """
    Loads a single named axis array directly from a data file, without loading the
    (potentially large) spectra tensor. Useful for retrieving an axis in a different
    domain/representation than what data_cfg["axes_keys"]/["spectra_key"] currently
    point to (e.g. getting the raw t1 time axis even when the main load targets a
    frequency-domain "w1" axis/spectrum).

    Arguments
    ----------
    data_cfg: DictConfig
        A dictionary containing at least "data_dir" and "filename" for the data file.
    key: str
        The key of the axis dataset to load from the file.

    Returns
    --------
    torch.Tensor
        The requested axis as a float32 tensor.
    """
    data_dir = Path(data_cfg["data_dir"])
    filename = data_dir / data_cfg["filename"]
    data = loadFile(filename)
    return torch.tensor(data[key][()]).float()


def loadSystemData(data_cfg: DictConfig[str, Any]) -> SystemSpectra:
    """
    Loads multidimensional spectrum data from a file and returns a MultidimSpectrum object.

    Arguments
    ----------
    data_cfg: DictConfig
        A dictionary containing the configuration for loading the multidimensional spectrum data.
        Must include the key 'filename' with the path to the data file.

    Returns
    --------
    MultidimSpectrum
        A MultidimSpectrum object containing the loaded multidimensional spectrum data.
    """
    data_dir = Path(data_cfg["data_dir"])
    filename = data_dir / data_cfg["filename"]

    print(f"Loading system data from dir {data_dir} and filename {filename}...")
    from pprint import pprint
    pprint(f"Data config: {data_cfg}")

    data = loadFile(filename)  # Expects h5py file with keys that point to axes and spectra
    # Grab keys from data_cfg
    axes_keys = data_cfg["axes_keys"]
    spectra_key = data_cfg["spectra_key"]
    # Load axes and spectra from the file using the specified keys
    axes = [
        torch.tensor(data[key][()]).float() for key in axes_keys
    ]  # Load axes and convert to float32 tensors
    if data_cfg["data_in_memory"]:
        _s = torch.tensor(data[spectra_key][()])
        spectrum = _s.to(torch.complex64) if _s.is_complex() else _s.float()
    else:
        spectrum = data[spectra_key]  # Keep spectrum as h5py dataset for lazy loading

    # Load the auxiliary spectra if specified in the data_cfg
    with open_dict(data_cfg):
        auxiliary_spectra = data_cfg.get("auxiliary_spectra", dict())

    aux_spectra: dict[str, LinearSpectrum] = dict()
    for key, aux_filename in auxiliary_spectra.items():
        if key == "pulse_profile":
            continue  # We will handle pulse profile separately, as it requires additional processing steps
        x, y = loadFile(aux_filename)  # Expect the file to contain a tuple of (x, y) data
        aux_spectra[key] = LinearSpectrum(
            axis=torch.tensor(x).float() if not isinstance(x, torch.Tensor) else x.float(),
            spectrum=torch.tensor(y).float() if not isinstance(y, torch.Tensor) else y.float(),
            norm=False,  # Default to no normalization for auxiliary spectra, but this can be overridden later
        )
    if "pulse_profile" in auxiliary_spectra:
        pulse_profile_dict = auxiliary_spectra["pulse_profile"]
        pulse_profile_filename = pulse_profile_dict.get("filename", None)
        assert pulse_profile_filename is not None, (
            "Pulse profile specified in auxiliary spectra, but no filename provided in data_cfg auxiliary_spectra for pulse_profile key."
        )
        interp_fn = auxiliary_spectra["pulse_profile"].get(
            "interpolation_fn", "createInterpolator1d"
        )
        interp_fn_args = auxiliary_spectra["pulse_profile"].get("interpolation_fn_args", {"k": 1})
        x, y = loadFile(pulse_profile_filename)  # Expect the file to contain a tuple of (x, y) data
        pulse_profile = PulseProfile(
            axis=torch.tensor(x).float() if not isinstance(x, torch.Tensor) else x.float(),
            spectrum=torch.tensor(y).float() if not isinstance(y, torch.Tensor) else y.float(),
            interpolation_fn=interp_fn,
            interpolation_fn_args=interp_fn_args,
            norm=True,  # Default to normalization for pulse profile, but this can be overridden later
        )
        aux_spectra["pulse_profile"] = pulse_profile

    return SystemSpectra(axes=axes, spectra=spectrum, aux_spectra=aux_spectra, **data_cfg)
