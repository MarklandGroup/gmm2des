"""
parse_results.py. Load and visualize a trained GMM-2DES model.

Produces three figures:
  1. Fit spectral density with linear absorption inset
  2. Predicted 2DES spectra at the requested population times
  3. Intensity trace as a function of population time

Usage
-----
    python examples/parse_results.py load_info.run_dirs=[logs/version_0]
    python examples/parse_results.py load_info.run_dirs=[logs/version_0] load_info.t2_values=[80,200,500]
    python examples/parse_results.py load_info.run_dirs=[logs/version_0] \\
        linear_plot_options.save_name=figures/linear.pdf \\
        multidim_plot_options.save_name=figures/2des.pdf

The run directory must contain:
  - full_config.yaml
  - checkpoints/*.pt
"""

import os
from pathlib import Path
from typing import Any, Callable
import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf, DictConfig
from tqdm import tqdm
# import gmm2des.model  # noqa: F401 -- initialises MODEL_MAP
import gmm2des.utils.model as model_utils
import gmm2des.utils.data.forward_fns as data_forward_fns
import gmm2des.utils.data.load_data as load_data
import gmm2des.utils.model.forward_fns as model_forward_fns
import gmm2des.utils.spectra.constants as consts
import gmm2des.utils.spectra.physical_calculations as spec_calc
import gmm2des.utils.utils as utils
from gmm2des.data.multidim import MultidimSpectrum
from gmm2des.utils.model.build_model import buildModel

# Plotting defaults
LINEAR_LINES = [
    {"label": "Reference", "color": "lightgrey", "style": "shaded"},
    {"label": "Mean $J(\\omega)$ (One $t_2$)", "color": "C1", "linestyle": "-", "style": "line"},
    {"label": "Mean $J(\\omega)$ (Two $t_2$s)", "color": "C2", "linestyle": "-.", "style": "line"},
]

SPEC_DENS_AX_OPTIONS = {
    "xlim": (0, 4000),
    "ylim": (0, "max+10%"),
    "xlabel": "Frequency (cm$^{-1}$)",
    "ylabel": "Intensity (eV$^{2}\\cdot$fs)",
}

LINEAR_ABS_AX_OPTIONS = {
    "title": None,
    "xlim": "paper_fig",
    "xticks": None,
    "xlabel": "Frequency ($10^3$ cm$^{-1}$)",
    "ylabel": "Intensity (a.u.)",
    "ylim": (0, 1.1),
    "yticks": [],
}


# Matplotlib configuration
def _configure_matplotlib() -> None:
    """Configure matplotlib for consistent plotting style."""
    plt.rc("font", family="serif")
    plt.rcParams["mathtext.fontset"] = "dejavuserif"
    plt.rcParams.update({"font.size": 28})
    plt.rc("xtick", labelsize=20)
    plt.rc("ytick", labelsize=20)


def _save_or_show(fig: plt.Figure, save_name: str | None) -> None:
    """Save the figure to a file or display it interactively."""
    if save_name:
        out = Path(save_name)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
        print(f"Saved → {out}")
    else:
        plt.show()
    plt.close(fig)


# Plotting helpers
def copyPlotSettings(settings_to_copy: list[dict] | dict) -> list[dict] | dict:
    """Helper function to copy plot settings without modifying the original."""
    if isinstance(settings_to_copy, list):
        return [s.copy() for s in settings_to_copy]
    return settings_to_copy.copy()


def plotDetach(tensor_or_array: torch.Tensor | np.ndarray | list, iterated: bool = False) -> np.ndarray | list[np.ndarray]:
    """Detach a tensor and convert to numpy; pass numpy arrays through unchanged."""
    def detach(x):
        if isinstance(x, torch.Tensor):
            return x.detach().numpy()
        return np.asarray(x)

    if iterated:
        return [detach(x) for x in tensor_or_array]
    return detach(tensor_or_array)


def roundTowardsZero(x: np.ndarray, num_decimals: int) -> np.ndarray:
    """Round values towards zero to a specified number of decimal places."""
    x = np.asarray(x)
    is_negative = x < 0
    x = np.abs(x)
    multiplier = 10 ** num_decimals
    result = np.trunc(x * multiplier) / multiplier
    result[is_negative] = -result[is_negative]
    return result


def parseLimOptions(lim_options: tuple[float | str, float | str], plt_axis: np.ndarray) -> tuple[float, float]:
    """Parse limit options for plotting axes."""
    def parseStrOption(s):
        if s == "min":
            return np.min(plt_axis)
        if s == "max":
            return np.max(plt_axis)
        if "+" in s:
            base, offset = s.split("+")
            base = parseStrOption(base)
            if offset.endswith("%"):
                offset_val = float(offset[:-1]) * (np.max(plt_axis) - np.min(plt_axis)) / 100.0
            else:
                offset_val = float(offset)
            return base + offset_val
        try:
            return float(s)
        except ValueError:
            raise ValueError(f"Invalid limit option string: {s!r}. Expected 'min', 'max', or a number.")

    min_lim, max_lim = lim_options
    min_lim = parseStrOption(min_lim) if isinstance(min_lim, str) else min_lim
    max_lim = parseStrOption(max_lim) if isinstance(max_lim, str) else max_lim
    return (min_lim, max_lim)


# Plotting
def linearSpectrumPlotInset(
    xs: list[torch.Tensor | np.ndarray],
    ys: list[torch.Tensor | np.ndarray],
    line_options: list[dict] | None = None,
    ax_options: dict | None = None,
    show_inset: bool = True,
    show_legend: bool = True,
    label_size: int = 21,
    tick_size: int = 15,
    fig_size: tuple[float, float] = (10, 7.5),
    inset_xs: list[torch.Tensor | np.ndarray] | None = None,
    inset_ys: list[torch.Tensor | np.ndarray] | None = None,
    inset_pos: tuple[float, float, float, float] = (0.6, 0.4, 0.3, 0.3),
    inset_line_options: list[dict] | None = None,
    inset_ax_options: dict | None = None,
    shift_legend: tuple[float, float] | None = None
    ) -> plt.Figure:
    """
    Plot linear spectra with optional inset. Supports multiple lines and custom styling.

    Arguments
    ---------
    xs : list of array-like
        List of x-axis data for each line.
    ys : list of array-like
        List of y-axis data for each line.
    line_options : list of dict, optional
        List of dictionaries containing line styling options for each line.
    ax_options : dict, optional
        Dictionary of axis options (e.g., labels, limits).
    show_inset : bool, optional
        Whether to show an inset plot. Default is True.
    show_legend : bool, optional
        Whether to show a legend. Default is True.
    label_size : int, optional
        Font size for axis labels. Default is 21.
    tick_size : int, optional
        Font size for tick labels. Default is 15.
    fig_size : tuple, optional
        Size of the figure. Default is (10, 7.5).
    inset_xs : list of array-like, optional
        List of x-axis data for the inset plot.
    inset_ys : list of array-like, optional
        List of y-axis data for the inset plot.
    inset_pos : tuple, optional
        Position of the inset axes (left, bottom, width, height). Default is (0.6, 0.4, 0.3, 0.3).
    inset_line_options : list of dict, optional
        List of dictionaries containing line styling options for each line in the inset plot.
    inset_ax_options : dict, optional
        Dictionary of axis options for the inset plot (e.g., labels, limits).
    shift_legend : tuple, optional
        Shift the legend by the specified amount (x, y). Default is None.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure object.
    """
    if ax_options is None:
        ax_options = {}
    if inset_ax_options is None:
        inset_ax_options = {}
    if line_options is None:
        line_options = [{}] * len(xs)

    xs = plotDetach(xs, iterated=True)
    ys = plotDetach(ys, iterated=True)

    fig, ax = plt.subplots(figsize=fig_size)
    for x, y, line_opts in zip(xs, ys, line_options):
        plot_style = line_opts.pop("style", "line")
        plt_func = ax.plot if plot_style == "line" else ax.fill_between
        plt_func(x, y, **line_opts)

    ylabel = ax_options.pop("ylabel", "Intensity (a.u.)")
    ax.set_ylabel(ylabel, fontsize=label_size)
    if "xlabel" in ax_options:
        ax.set_xlabel(ax_options.pop("xlabel"), fontsize=label_size)

    xlim = ax_options.pop("xlim", None)
    if xlim is not None:
        ax_options["xlim"] = parseLimOptions(xlim, np.concatenate(xs))
    ylim = ax_options.pop("ylim", None)
    if ylim is not None:
        ax_options["ylim"] = parseLimOptions(ylim, np.concatenate(ys))
    ax.tick_params(axis="both", labelsize=tick_size)

    if show_inset:
        assert inset_xs is not None, "inset_xs must be provided if show_inset is True"
        assert inset_ys is not None, "inset_ys must be provided if show_inset is True"
        inset_xs = plotDetach(inset_xs, iterated=True)
        inset_ys = plotDetach(inset_ys, iterated=True)

        ax_inset = fig.add_axes(inset_pos)
        for x, y, line_opts in zip(inset_xs, inset_ys, inset_line_options):
            plot_style = line_opts.pop("style", "line")
            plt_func = ax_inset.plot if plot_style == "line" else ax_inset.fill_between
            plt_func(x, y, **line_opts)
        if "xlabel" in inset_ax_options:
            ax_inset.set_xlabel(inset_ax_options.pop("xlabel"), fontsize=label_size)
        if "ylabel" in inset_ax_options:
            ax_inset.set_ylabel(inset_ax_options.pop("ylabel"), fontsize=label_size)

        xlim = inset_ax_options.pop("xlim", None)
        if xlim == "paper_fig":
            # Auto-detect x-range from where the last inset spectrum exceeds a threshold
            y_thresh = inset_ax_options.pop("y_threshold", 0.05)
            plt_idxs = np.where(y > y_thresh)
            min_idx = plt_idxs[0][0] if len(plt_idxs[0]) > 0 else 0
            max_idx = plt_idxs[0][-1] if len(plt_idxs[0]) > 0 else -1
            min_val, max_val = parseLimOptions(
                (f"{x[min_idx]}+-2.5%", f"{x[max_idx]}+2.5%"), inset_xs[0]
            )
            min_val, max_val = np.round(min_val, 1), np.round(max_val, 1)
            inset_ax_options["xlim"] = (min_val, max_val)
            inset_ax_options["xticks"] = np.linspace(min_val, max_val, 3)
        elif xlim is not None:
            inset_ax_options["xlim"] = parseLimOptions(xlim, np.concatenate(inset_xs))

        ylim = inset_ax_options.pop("ylim", None)
        if ylim is not None:
            inset_ax_options["ylim"] = parseLimOptions(ylim, np.concatenate(inset_ys))
        ax_inset.tick_params(axis="both", labelsize=tick_size)
        ax_inset.set(**inset_ax_options)

    ax.set(**ax_options)
    plt.tight_layout()
    if show_legend:
        if show_inset:
            if len(xs) > 2:
                plt.legend(fontsize=label_size, bbox_to_anchor=(-0.25, 1.8), loc='upper left')
            elif shift_legend is not None:
                plt.legend(fontsize=label_size, bbox_to_anchor=(shift_legend[0], shift_legend[1]), loc="upper left")
            else:
                plt.legend(fontsize=label_size, bbox_to_anchor=(0.2, 1.8), loc="upper left")
        else:
            plt.legend(fontsize=label_size)

    return fig


def preparePlottingData(
    reference_data: MultidimSpectrum,
    model: torch.nn.Module,
    t2_values: torch.Tensor,
    cfg: DictConfig,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    domain: str = "wtw",
    plot_wn: bool = True,
    normalize: bool = True,
    paths: list[str] | None = None,
    ) -> tuple:
    """
    Prepare data for plotting 2DES spectra from reference and model predictions.

    Arguments
    ---------
    reference_data : MultidimSpectrum
        The reference 2DES data.
    model : torch.nn.Module
        The trained GMM-2DES model.
    t2_values : list of float
        Population times for which to extract spectra.
    cfg : OmegaConf
        Configuration object containing model and data settings.
    xlim : tuple of float
        X-axis limits for plotting.
    ylim : tuple of float
        Y-axis limits for plotting.
    domain : str, optional
        Domain of the spectra, either 'ttw' (t1, t2, w3) or 'wtw' (w1, t2, w3). Default is 'wtw'.
    plot_wn : bool, optional
        Whether to plot in wavenumber units (cm^-1) or energy units (eV). Default is True.
    normalize : bool, optional
        Whether to normalize the spectra. Default is True.
    paths : list of str, optional
        Liouville pathways to include in the model forward calculation. Default is None, which uses the paths the model was trained with.
        See gmm2des.utils.spectra.physical_calculations for more details.

    Returns
    -------
    target_data : tuple
        Tuple containing reference axes and spectra for plotting.
    model_data : tuple
        Tuple containing model axes and predicted spectra for plotting.
    xlabel : str
        Label for the x-axis.
    ylabel : str
        Label for the y-axis.
    xlim : tuple of float
        X-axis limits for plotting.
    ylim : tuple of float
        Y-axis limits for plotting.
    """

    if domain == "ttw":
        xlabel = "$t_1$"
    elif domain == "wtw":
        xlabel = r"$\omega_1$ $10^3$ cm$^{-1}$" if plot_wn else r"$\omega_1$ (eV)"
    else:
        raise ValueError(f"Invalid domain: {domain}. Must be 'ttw' or 'wtw'.")
    ylabel = r"$\omega_3$ $10^3$ cm$^{-1}$" if plot_wn else r"$\omega_3$ (eV)"

    data_forward_cfg = cfg.training.training_args["data_forward"]
    data_forward_fn = getattr(data_forward_fns, data_forward_cfg["data_forward_fn"])
    data_forward_args = OmegaConf.to_container(data_forward_cfg.get("data_forward_args", {}))

    r_x1, r_t2, r_w3 = reference_data.getOrderedAxes()
    reference_t2_idxs = utils.indicesFromValues(r_t2, t2_values)
    r_t2 = r_t2[reference_t2_idxs]
    reference_plt_data = [reference_data[i] for i in reference_t2_idxs]

    keys = reference_plt_data[0].keys()
    for a_key in keys:
        if a_key not in ("axes", "aux_spectra"):
            reference_plt_data[0][a_key] = torch.stack(
                [torch.as_tensor(spec[a_key]) for spec in reference_plt_data], dim=0
            )
    reference_plt_data = reference_plt_data[0]
    data_out = data_forward_fn(reference_plt_data, **data_forward_args)
    reference_plt_data = data_out["2DES"]

    model_forward_cfg = cfg.training.training_args["model_forward"]
    model_forward_fn = getattr(model_forward_fns, model_forward_cfg["model_forward_fn"])
    model_forward_args = OmegaConf.to_container(model_forward_cfg.get("model_forward_args", {}))
    model_forward_args["spectral_density_axis"] = model.spectral_density_axis
    model_forward_args["time_axes"] = model.time_axes
    model_forward_args["time_axis"] = model.full_time_axis
    model_forward_args["population_times"] = t2_values
    model_forward_args["domain"] = domain
    model_forward_args["t1_values"] = utils.restrictT1Values(
        model.time_axes[0], reference_data.ref_t1_axis, domain
    )
    if cfg.model.norm_t2 == "first":
        norm_to_idx = utils.indicesFromValues(model.time_axes[1], t2_values.min())
        model_forward_args["norm_t2"] = model.time_axes[1][norm_to_idx]
    else:
        model_forward_args["norm_t2"] = model.norm_t2
    if "pulse_profile" in reference_data.aux_spectra:
        model_forward_args["pulse_profile"] = reference_data.aux_spectra["pulse_profile"]
    if "linear_absorption" in data_out:
        model_forward_args["linear_absorption_freqs"] = data_out["linear_absorption_freqs"]
    if paths is not None:
        model_forward_args["paths"] = paths

    out = model.forward(model_forward_fn, model_forward_args)
    pred_spectra = out["2DES"].detach()
    m_x1, m_t2, m_x3 = out["axes"]
    m_x3 = m_x3 * consts.invfs_to_eV

    r_w3 = r_w3 * consts.eV_to_kwn if plot_wn else r_w3
    m_x3 = m_x3 * consts.eV_to_kwn if plot_wn else m_x3
    xlim = np.array(xlim) * consts.eV_to_kwn if plot_wn else np.array(xlim)
    ylim = np.array(ylim) * consts.eV_to_kwn if plot_wn else np.array(ylim)

    if domain == "wtw":
        r_x1 = r_x1 * consts.eV_to_kwn if plot_wn else r_x1
        m_x1 = m_x1 * consts.invfs_to_eV # Convert to eV
        m_x1 = m_x1 * consts.eV_to_kwn if plot_wn else m_x1

    if normalize:
        pred_spectra = pred_spectra / pred_spectra[0].real.abs().max()
        reference_plt_data = reference_plt_data / reference_plt_data[0].real.abs().max()

    model_data = ([m_x1, m_t2, m_x3], pred_spectra)
    target_data = ([r_x1, r_t2, r_w3], reference_plt_data)

    return target_data, model_data, xlabel, ylabel, xlim, ylim


def plot2DES(
    reference_data: MultidimSpectrum,
    model: torch.nn.Module,
    t2_values: torch.Tensor,
    cfg: DictConfig,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    domain: str = "wtw",
    reference_name: str = "Reference",
    model_name: str = "GMM",
    show_colorbar: bool = True,
    plot_wn: bool = True,
    num_decimals: int = 2,
    normalize: bool = True,
    figure_kwargs: dict | None = None,
    ax_kwargs: dict | None = None,
    ) -> plt.Figure:
    """
    Plot 2DES spectra for reference data and model predictions side by side.

    Arguments
    ---------
    reference_data : MultidimSpectrum
        The reference 2DES dataset.
    model : torch.nn.Module
        The trained GMM-2DES model.
    t2_values : torch.Tensor
        Population times at which to plot spectra.
    cfg : DictConfig
        Configuration object containing model and data settings.
    xlim : tuple of float
        x-axis limits in eV (converted to wavenumbers if plot_wn is True).
    ylim : tuple of float
        y-axis limits in eV (converted to wavenumbers if plot_wn is True).
    domain : str, optional
        Spectral domain, either 'ttw' (t1, t2, w3) or 'wtw' (w1, t2, w3). Default is 'wtw'.
    reference_name : str, optional
        Row label for the reference spectra. Default is 'Reference'.
    model_name : str, optional
        Row label for the model predictions. Default is 'GMM'.
    show_colorbar : bool, optional
        Whether to draw a shared colorbar. Default is True.
    plot_wn : bool, optional
        Whether to plot axes in wavenumber units (10^3 cm^-1). Default is True.
    num_decimals : int, optional
        Decimal places used when rounding tick labels. Default is 2.
    normalize : bool, optional
        Whether to normalize each spectrum to its maximum absolute value. Default is True.
    figure_kwargs : dict, optional
        Passed to contourf; supports 'cmap' (default 'seismic'), 'extend' (default 'both'),
        and 'levels' as [min, max, n] passed to np.linspace (default [-1, 1, 32]).
    ax_kwargs : dict, optional
        Passed to ax.set(); supports 'xticks', 'yticks', and 'title'.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure object.
    """
    if figure_kwargs is None:
        figure_kwargs = {}
    if ax_kwargs is None:
        ax_kwargs = {}

    reference_spectra, model_predictions, xlabel, ylabel, xlim, ylim = preparePlottingData(
        reference_data,
        model,
        t2_values,
        cfg,
        xlim,
        ylim,
        domain = domain,
        plot_wn = plot_wn,
        normalize = normalize,
    )

    ax_kwargs = {"xlim": xlim, "ylim": ylim, "xlabel": xlabel, "ylabel": ylabel} | ax_kwargs
    cmap = figure_kwargs.pop("cmap", "seismic")
    extend = figure_kwargs.pop("extend", "both")
    levels = np.linspace(*figure_kwargs.pop("levels", [-1, 1, 32]))

    _, t2s, _ = reference_spectra[0]
    plt_width = plt_height = 5

    datasets = [
        (reference_name, *reference_spectra),
        (model_name, *model_predictions),
    ]

    fig, axs = plt.subplots(
        nrows=len(datasets),
        ncols=len(t2s),
        figsize=(plt_width * len(t2s), plt_height * len(datasets)),
        sharex="col",
        sharey="row",
    )
    # Ensure axs is always a 2D array for consistent indexing
    if len(datasets) == 1 or len(t2s) == 1:
        axs = np.array([[axs]])
    elif len(datasets) == 1:
        axs = axs[np.newaxis, :]
    elif len(t2s) == 1:
        axs = axs[:, np.newaxis]

    for row_idx, (name, axes, spectra) in enumerate(datasets):
        spectra = plotDetach(spectra).real
        for col_idx, t2 in enumerate(t2s):
            cur_ax = axs[row_idx, col_idx]
            spectrum = spectra[col_idx].real
            x1, _, w3 = plotDetach(axes, iterated=True)
            xticks = ax_kwargs.get("xticks", None)
            yticks = ax_kwargs.get("yticks", None)
            if xticks is None:
                x_min, x_max = ax_kwargs.get("xlim", (x1.min(), x1.max()))
                xticks = roundTowardsZero(np.linspace(x_min, x_max, 5), num_decimals)
                ax_kwargs["xlim"] = (xticks[0], xticks[-1])
            if yticks is None:
                y_min, y_max = ax_kwargs.get("ylim", (w3.min(), w3.max()))
                yticks = roundTowardsZero(np.linspace(y_min, y_max, 5), num_decimals)
                ax_kwargs["ylim"] = (yticks[0], yticks[-1])

            cur_ax.contourf(
                x1, w3, spectrum.T,
                levels=levels,
                cmap=cmap,
                extend=extend,
                **figure_kwargs,
            )

            if row_idx == 0:
                cur_ax.set_title(ax_kwargs.get("title", rf"$t_2 = {t2:.0f}$ fs"))
            if col_idx == 0:
                cur_ax.text(0.01, 0.98, name, transform=cur_ax.transAxes, ha="left", va="top")

            if col_idx == (len(t2s) - 1):
                cur_ax.set_yticks(yticks[:-1] if row_idx > 0 else yticks)
            if row_idx == (len(datasets) - 1):
                cur_ax.set_xticks(xticks[:-1] if col_idx < (len(t2s) - 1) else xticks)

            cur_ax.set(**ax_kwargs)
            cur_ax.label_outer()

    if show_colorbar:
        cbar_ax = fig.add_axes([0.91, 0.175, 0.02, 0.7])
        cbar = fig.colorbar(
            plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=-1, vmax=1)),
            cax=cbar_ax,
        )
        cbar.set_ticks(np.linspace(levels.min(), levels.max(), 5))

    plt.subplots_adjust(wspace=0.0, hspace=0.0, left=0.1, bottom=0.12, top=0.925)

    return fig


def getModelIntensityTrace(
    model: torch.nn.Module,
    cfg: DictConfig | dict,
    t2_values: torch.Tensor,
    trace_point: tuple[float, float] | None = None,
    batch_size: int = 32,
    reference_data: MultidimSpectrum | None = None,
    ) -> np.ndarray:
    """
    Compute the model intensity trace at a fixed (w1, w3) point as a function of population time.

    Arguments
    ---------
    model : torch.nn.Module
        The trained GMM-2DES model.
    cfg : DictConfig or dict
        Configuration object containing model_forward settings.
    t2_values : torch.Tensor
        Population times at which to evaluate the trace.
    trace_point : tuple of float or None, optional
        (w1, w3) coordinates in eV at which to extract the trace. If None, uses the
        location of the maximum in the earliest time-point spectrum. Default is None.
    batch_size : int, optional
        Number of population times per forward pass. Default is 32.
    reference_axes : tuple or None, optional
        Reference (t1, t2, w3) axes; used to set the t1 grid when the training domain
        is 'ttw'. Default is None.
    reference_data : MultidimSpectrum or None, optional
        Reference dataset; used to inject the pulse profile if present. Default is None.

    Returns
    -------
    intensity_trace : np.ndarray
        Intensity at trace_point normalized to its value at the first population time,
        shape (len(t2_values),).
    """
    # Get prediction args and model data
    model_forward_cfg = cfg.training.training_args["model_forward"]
    model_forward_fn = getattr(model_forward_fns, model_forward_cfg["model_forward_fn"])
    model_forward_args = OmegaConf.to_container(model_forward_cfg.get("model_forward_args", dict()))

    model_forward_args["spectral_density_axis"] = model.spectral_density_axis
    model_forward_args["time_axes"] = model.time_axes
    model_forward_args["time_axis"] = model.full_time_axis
    model_forward_args = {**model_forward_args} # Make a copy to avoid modifying original
    model_forward_args["domain"] = "wtw" # Ensure domain is wtw to get the correct axes for trace extraction
    model_forward_args["t1_values"] = utils.restrictT1Values(
        model.time_axes[0], reference_data.ref_t1_axis, model_forward_args["domain"]
    )
    model_forward_args["norm_t2"] = None # Ensure no normalization is applied to the spectra for trace extraction

    # Use pulse profile if provided
    if "pulse_profile" in reference_data.aux_spectra:
        model_forward_args["pulse_profile"] = reference_data.aux_spectra["pulse_profile"]

    if batch_size < len(t2_values):
        batched_t2_values = [t2_values[i : i + batch_size] for i in range(0, len(t2_values), batch_size)]
    else:
        batched_t2_values = [t2_values]
    
    intensity_trace = list()
    for i, batched_t2s in tqdm(enumerate(batched_t2_values), total=len(batched_t2_values), desc="Computing model intensity trace..."):
        model_forward_args["population_times"] = batched_t2s
        out = model.forward(model_forward_fn, model_forward_args)
        pred_spectra = out["2DES"].detach()
        w1, _, w3 = out["axes"]

        # If trace point not specified, grab (w1, w3) point where maximum occurs in earliest time point
        if (i == 0) and (trace_point is None):
            trace_idxs = torch.argmax(pred_spectra[0].real)
            trace_idxs = torch.unravel_index(trace_idxs, pred_spectra[0].shape)
        # Otherwise, get the indices where the trace point occurs
        elif (i == 0):
            trace_w1_idx = utils.indicesFromValues(w1, torch.tensor(trace_point[0]))
            trace_w3_idx = utils.indicesFromValues(w3, torch.tensor(trace_point[1]))
            trace_idxs = (trace_w1_idx, trace_w3_idx)

        # Extract the intensity at the trace point
        intensity_trace.extend(pred_spectra[:, trace_idxs[0], trace_idxs[1]].real.cpu().numpy())

    intensity_trace = np.array(intensity_trace)
    intensity_trace = intensity_trace / intensity_trace[0] # Normalize to first value   

    return np.array(intensity_trace)


def getReferenceIntensityTrace(
    ref_spectra: MultidimSpectrum,
    cfg: DictConfig | dict,
    t2_values: torch.Tensor,
    domain: str,
    trace_point: tuple[float, float] | None = None,
    batch_size: int = 32,
    ) -> tuple[torch.Tensor, np.ndarray]:
    """
    Compute the reference intensity trace at a fixed (w1, w3) point as a function of population time.

    Arguments
    ---------
    ref_spectra : MultidimSpectrum
        The reference 2DES dataset.
    cfg : DictConfig or dict
        Configuration object containing data_forward settings.
    t2_values : torch.Tensor
        Population times at which to compute the trace.
    trace_point : tuple of float or None, optional
        (w1, w3) coordinates in eV at which to extract the trace. If None, uses the
        location of the maximum in the earliest time-point spectrum. Default is None.
    batch_size : int, optional
        Number of t2 values to process per batch. Default is 32.

    Returns
    -------
    reference_t2_values : torch.Tensor
        Population times available in the reference data, aligned to t2_values.
    intensity_trace : np.ndarray
        Intensity at trace_point normalized to its value at the first population time.
    """
    data_forward_fn = getattr(
        data_forward_fns, cfg.training.training_args["data_forward"]["data_forward_fn"]
    )
    data_forward_args = OmegaConf.to_container(
        cfg.training.training_args["data_forward"].get("data_forward_args", dict())
    )

    # Get the t2 values that align with the reference spectra
    r_x1, r_t2, r_w3 = ref_spectra.getOrderedAxes()
    reference_t2_idxs = torch.unique(utils.indicesFromValues(r_t2, t2_values))
    reference_t2_values = r_t2[reference_t2_idxs]
    # Batch the t2 values for processing
    if batch_size < len(reference_t2_values):
        batched_t2_indices = [reference_t2_idxs[i : i + batch_size] for i in range(0, len(reference_t2_idxs), batch_size)]
    else:
        batched_t2_indices = [reference_t2_idxs]

    intensity_trace = list()
    for i, batched_indices in tqdm(enumerate(batched_t2_indices),
                                total=len(batched_t2_indices),
                                desc="Computing reference intensity trace..."):
        # Get the spectra corresponding to the current batch of t2 values
        cur_outs = [ref_spectra[i] for i in batched_indices]
        batch_spectra = torch.stack([data_forward_fn(cur_out, **data_forward_args)["2DES"] for cur_out in cur_outs], dim=0)
        # Fourier transform to wtw domain if needed
        if domain == "ttw":
            r_t1_idx = list(ref_spectra.permute_indices).index(0) # Get the index of t1 in the permuted axes of the reference spectra
            r_w1, r_w3, batch_spectra = spec_calc.fourier.ttwToWtw(r_x1, r_w3, batch_spectra, t1_axis=r_t1_idx)
        elif domain == "wtw":
            r_w1 = r_x1
        else:
            raise ValueError(f"Invalid domain: {domain}. Must be 'ttw' or 'wtw'.")
        
        # If trace point not specified, grab (w1, w3) point where maximum occurs in earliest time point
        if (i == 0) and (trace_point is None):
            trace_idxs = torch.argmax(batch_spectra[0].real)
            trace_idxs = torch.unravel_index(trace_idxs, batch_spectra[0].shape)
        # Otherwise, get the indices where the trace point occurs
        elif (i == 0):
            trace_w1_idx = utils.indicesFromValues(r_w1, torch.tensor(trace_point[0]))
            trace_w3_idx = utils.indicesFromValues(r_w3, torch.tensor(trace_point[1]))
            trace_idxs = (trace_w1_idx, trace_w3_idx)

        # Extract the intensity at the trace point
        intensity_trace.extend(batch_spectra[:, trace_idxs[0], trace_idxs[1]].real.cpu().numpy())

    intensity_trace = np.array(intensity_trace)
    intensity_trace = intensity_trace / intensity_trace[0] # Normalize to first value
        
    return reference_t2_values, intensity_trace


def queryByCommittee(
    loaded_dict: dict,
    t2_values: torch.Tensor,
    trace_point: tuple[float, float] | None = None,
    batch_size: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the uncertainty of the intensity trace

    Arguments
    ---------
    loaded_dict : dict
        Dictionary containing the loaded models and reference data.
    t2_values : torch.Tensor
        Population times at which to compute the intensity trace.
    trace_point : tuple of float or None, optional
        (w1, w3) coordinates in eV at which to extract the trace. If None, uses the location of the maximum in the earliest time-point spectrum. Default is None.
    batch_size : int, optional
        Number of t2 values to process per batch. Default is 32.

    Returns
    -------
    mean_trace : torch.Tensor
        Mean intensity trace across the committee of models.
    std_trace : torch.Tensor
        Standard deviation of the intensity trace across the committee of models.
    """
    # Build a dummy model for current model
    dummy_model = buildModel(loaded_dict["cfg"]["model"], loaded_dict["reference_data"])
    dummy_model.freeze()
    model_intensity_traces = list()
    for i, version_info in tqdm(enumerate(loaded_dict["loaded_versions"]), total = len(loaded_dict["loaded_versions"])):
        cur_spec_dens = loaded_dict["stacked_spec_dens"][i]
        dummy_model.spectral_density = cur_spec_dens
        cur_lineshape = spec_calc.lineshapeFromSpectralDensity(
            spectral_density = cur_spec_dens,
            spectral_density_axis = version_info["spectral_density_axis"],
            time_axis = version_info["full_time_axis"]
        )
        dummy_model.lineshape = cur_lineshape
        cur_wegav = version_info["wegav"]
        dummy_model.wegav = torch.nn.Parameter(cur_wegav)
        cur_trace = getModelIntensityTrace(
            model = dummy_model,
            cfg = loaded_dict["cfg"],
            t2_values = t2_values,
            trace_point = trace_point,
            batch_size = batch_size,
            reference_data = loaded_dict["reference_data"]
        )
        cur_trace = cur_trace / cur_trace[0] # Normalize to first value
        model_intensity_traces.append(cur_trace)
    model_intensity_traces = np.array(model_intensity_traces)
    
    return model_intensity_traces.mean(axis=0), model_intensity_traces.std(axis=0)


# Loading helpers
def filterRuns(run_dir: Path, filter_opts: dict[str, Any]) -> list[Path]:
    """Return version directories from run_dir that pass filter_opts."""

    def assessMatch(versions_list, filter_value, from_cfg_path):
        if filter_value is None:
            return versions_list, False
        filtered_versions = []
        for version in versions_list:
            cur_cfg_path = version / "full_config.yaml"
            if not cur_cfg_path.exists():
                continue
            cfg = OmegaConf.load(cur_cfg_path)
            if from_cfg_path is None:
                continue
            if OmegaConf.select(cfg, from_cfg_path) == filter_value:
                filtered_versions.append(version)
        return filtered_versions, True

    all_versions = sorted(run_dir.glob("version*"))
    num_versions = len(all_versions)
    keep_versions = all_versions.copy()

    # Check for version filter first. Overrides other filters if specified.
    if filter_opts.get("version") is not None:
        keep_version = run_dir / f"version_{filter_opts['version']}"
        if not keep_version.exists():
            raise ValueError(f"Specified version {filter_opts['version']} does not exist in {run_dir}.")
        return [keep_version]
    filter_opts.pop("version", None)

    filtered = False
    for _, (filter_value, cfg_filter_path) in filter_opts.items():
        keep_versions, did_filter = assessMatch(keep_versions, filter_value, cfg_filter_path)
        filtered = filtered or did_filter

    if not filtered or len(keep_versions) == num_versions:
        print("Nothing filtered out. Using all versions.")
    return keep_versions


def loadModelFromVersion(model_version: str | Path, load_ckpt: str | None = None, return_reference: bool = True, domain: str = "wtw") -> tuple[DictConfig, dict, MultidimSpectrum | None]:
    """Load a model checkpoint and optionally reference data from a version directory."""
    if load_ckpt:
        load_ckpt = Path(model_version.strip()) / load_ckpt
    else:
        all_ckpts = list((Path(model_version) / "checkpoints").glob("*.pt"))
        loss_ckpts = [ckpt for ckpt in all_ckpts if "train" in str(ckpt)]
        if loss_ckpts:
            all_metrics = [
                torch.load(c, weights_only=False, map_location="cpu")["metrics"]
                for c in loss_ckpts
            ]
            all_losses = [m.get("train/2DES_loss", np.inf) for m in all_metrics]
            load_ckpt = loss_ckpts[np.argmin(all_losses)]
        else:
            try:
                load_ckpt = sorted(all_ckpts, key=os.path.getmtime)[-1]
            except IndexError:
                raise FileNotFoundError(f"No checkpoints found in {Path(model_version) / 'checkpoints'}")

    cfg = OmegaConf.load(Path(model_version) / "full_config.yaml")
    data_cfg = cfg.data.train
    if return_reference:
        if domain == "ttw":
            data_cfg["axes_keys"] = ["ttw/t2", "ttw/w3", "ttw/t1"]
            data_cfg["spectra_key"] = "ttw/S"
        elif domain == "wtw":
            data_cfg["axes_keys"] = ["wtw/t2", "wtw/w3", "wtw/w1"]
            data_cfg["spectra_key"] = "wtw/S"
        else:
            raise ValueError(f"Invalid domain: {domain}. Must be 'ttw' or 'wtw'.")
        reference_data = (
            load_data.loadSystemData(data_cfg)
            if data_cfg["type"] in {"multidim", "system"}
            else load_data.loadLinearData(data_cfg)
        )
        # Always attach the raw t1 (time-domain) axis, regardless of display domain,
        # so model_forward_args["t1_values"] can be restricted to match the
        # reference's own t1 sampling even when plotting in "wtw" (frequency) domain.
        if isinstance(reference_data, MultidimSpectrum):
            reference_data.ref_t1_axis = (
                reference_data.getOrderedAxes()[0]
                if domain == "ttw"
                else load_data.loadAxis(data_cfg, "ttw/t1")
            )
    else:
        reference_data = None
    ckpt = torch.load(load_ckpt, weights_only=False, map_location="cpu")

    return cfg, ckpt["model_state_dict"], reference_data


def loadModelsFromVersions(model_versions: list[str | Path], load_ckpt: str | None = None, domain: str = "wtw") -> tuple[list[dict], MultidimSpectrum]:
    """Load models from multiple version directories and collect into a list."""
    cfg, model, reference = loadModelFromVersion(model_versions[0], load_ckpt, return_reference=True, domain=domain)
    ret_infos = [{"cfg": cfg, "model": model}]
    for version in tqdm(model_versions[1:], initial=1, desc="Loading models..."):
        cfg, model, _ = loadModelFromVersion(version, load_ckpt, return_reference=False, domain=domain)
        ret_infos.append({"cfg": cfg, "model": model})

    for i, info in tqdm(enumerate(ret_infos), desc="Reconfiguring loaded model info..."):
        m = info["model"]
        ret_infos[i] = {
            "cfg": info["cfg"],
            "model": m,
            "centers": m.get("centers"),
            "spreads": m.get("spreads"),
            "amplitudes": m.get("amplitudes"),
            "wegav": m.get("wegav"),
            "spectral_density_axis": m.get("spectral_density_axis"),
            "time_axes": m.get("time_axes"),
            "full_time_axis": m.get("full_time_axis"),
            "calc_spec_dens_fn": m["additional_attributes"].get("calculate_spectral_density_fn"),
        }

    return ret_infos, reference


def calcGMMSpecDens(model_info: dict, calc_spec_dens_fn: Callable) -> torch.Tensor:
    """Calculate the spectral density for a single GMM model."""
    return calc_spec_dens_fn(
        model_info["centers"],
        model_info["spreads"],
        model_info["amplitudes"],
        model_info["spectral_density_axis"],
    )


def loadMeanModel(
    run_dir: str | Path,
    filter_options: dict | None = None,
    domain: str = "wtw",
    device: torch.device = torch.device("cpu"),
    ) -> dict:
    """Load and average a committee of models from run_dir, returning the mean model and data."""
    assert domain.lower() in {"ttw", "wtw"}, f"Invalid domain: {domain}. Must be 'ttw' or 'wtw'."
    if filter_options is None:
        filter_options = {}
    run_dir = Path(run_dir)
    keep_versions = filterRuns(run_dir, filter_options)
    print(f"Using {len(keep_versions)} out of {len(list(run_dir.glob('version*')))} versions after filtering.")

    loaded_versions, reference_data = loadModelsFromVersions([str(v) for v in keep_versions], domain=domain)

    cfg = loaded_versions[0]["cfg"]
    model_info = loaded_versions[0]["model"]
    calc_spec_dens_fn = getattr(model_utils.spectral_density_fns, loaded_versions[0]["calc_spec_dens_fn"])
    full_time_axis = model_info["full_time_axis"]
    spectral_density_axis = model_info["spectral_density_axis"]

    all_spec_dens = []
    all_wegav = []
    for loaded_info in tqdm(loaded_versions, desc="Calculating committee spectral densities..."):
        all_spec_dens.append(calcGMMSpecDens(loaded_info, calc_spec_dens_fn))
        all_wegav.append(loaded_info["wegav"])

    all_spec_dens = torch.vstack(all_spec_dens)
    mean_spec_dens = all_spec_dens.mean(dim=0)
    spec_dens_std = all_spec_dens.std(dim=0)
    mean_wegav = torch.mean(torch.tensor(all_wegav)) if len(all_wegav) > 1 else all_wegav[0]

    mean_lineshape = spec_calc.lineshapeFromSpectralDensity(
        spectral_density = mean_spec_dens,
        spectral_density_axis = spectral_density_axis,
        time_axis = full_time_axis,
    )
    lin_x, mean_lin_y = spec_calc.linearAbsorptionSpectrum(
        time_axis = full_time_axis,
        lineshape = mean_lineshape,
        shift = 1j * mean_wegav,
    )
    mean_lin_y = mean_lin_y[0].real.detach()
    mean_lin_y = mean_lin_y - mean_lin_y.min()
    mean_lin_y = mean_lin_y / mean_lin_y.max()
    mean_reorg_energy = spec_calc.reorgEnergy(mean_spec_dens, spectral_density_axis)

    if isinstance(reference_data, MultidimSpectrum):
        if "spec_dens" in reference_data.aux_spectra:
            ref_spec_dens_x, ref_spec_dens_y = reference_data.getAuxiliarySpectrum("spec_dens")
        else:
            ref_spec_dens_x, ref_spec_dens_y = torch.tensor([0]), torch.tensor([0])
        if "linear_absorption" in reference_data.aux_spectra:
            ref_linear_absorption_x, ref_linear_absorption_y = reference_data.getAuxiliarySpectrum("linear_absorption")
        else:
            ref_linear_absorption_x, ref_linear_absorption_y = torch.tensor([0]), torch.tensor([0])
    else:
        raise NotImplementedError("Reference data type not supported for mean model loading.")

    model = buildModel(cfg.model, reference_data)
    model = model.to(device)
    model.spectral_density = mean_spec_dens.to(device)
    model.wegav = torch.nn.Parameter(mean_wegav.to(device))
    model.lineshape = mean_lineshape.to(device)
    model.freeze()

    return {
        "cfg": cfg,
        "model": model,
        "keep_versions": keep_versions,
        "loaded_versions": loaded_versions,
        "reference_data": reference_data,
        "mean_spec_dens": mean_spec_dens,
        "stacked_spec_dens": all_spec_dens,
        "std_spec_dens": spec_dens_std,
        "mean_wegav": mean_wegav,
        "mean_linear_absorption": (lin_x, mean_lin_y),
        "mean_reorg_energy": mean_reorg_energy,
        "ref_spec_dens": (ref_spec_dens_x, ref_spec_dens_y),
        "ref_linear_absorption": (ref_linear_absorption_x, ref_linear_absorption_y),
    }


def runPlot2DES(
    loaded_dicts: list[dict],
    t2_values: torch.Tensor,
    plot_options: dict,  
    domain: str = "wtw",
    save_name: str | None = None,
    ) -> None:
    """
    Plot 2DES spectra for the loaded models at the given t2 values.

    Arguments
    ---------
    loaded_dicts : list of dict
        List of dictionaries containing loaded models and reference data.
    t2_values : torch.Tensor
        Population times at which to plot spectra.
    plot_options : dict
        Dictionary containing plotting options such as xlim, ylim, and lims_in_wn.
    domain : str
        Spectral domain, either 'ttw' (t1, t2, w3) or 'wtw' (w1, t2, w3). Default is 'wtw'.
    save_name : str or None, optional
        Filename to save the plot. If None, the plot will be shown instead of saved.
    """
    lims_in_wn = plot_options.pop("lims_in_wn", False)
    xlim = plot_options.get("xlim", (2.25, 4.25))
    ylim = plot_options.get("ylim", (2.25, 4.25))
    if lims_in_wn:
        xlim = np.array(xlim) / consts.eV_to_wn
        ylim = np.array(ylim) / consts.eV_to_wn

    # Plot the 2DES spectra for each model separately
    for i, loaded_dict in enumerate(loaded_dicts):
        fig = plot2DES(
            reference_data = loaded_dict["reference_data"],
            model = loaded_dict["model"],
            t2_values = t2_values,
            cfg = loaded_dict["cfg"],
            xlim = xlim,
            ylim = ylim,
            domain = domain,
            model_name = f"GMM {i+1}" if len(loaded_dicts) > 1 else "GMM",
        )
        # Replace save name with counter if multiple models are loaded
        if save_name is not None:
            if len(loaded_dicts) > 1:
                save_name = Path(save_name).stem + f"_model_{i}.png"
            else:
                save_name = save_name
            _save_or_show(fig, save_name)


def runPlotSpecDensLinAbs(
    loaded_dicts: list[dict],
    plot_options: dict,
    save_name: str | None = None,
    ) -> None:
    """
    Plot the spectral density and linear absorption spectra for the loaded models.

    Arguments
    ---------
    loaded_dicts : list of dict
        List of dictionaries containing loaded models and reference data.
    plot_options : dict
        Dictionary containing plotting options such as xlim, ylim, and lims_in_wn.
    save_name : str or None, optional
        Filename to save the plot. If None, the plot will be shown instead of saved.
    """

    # Grab reference data from the first loaded dict
    ref_spec_dens_x, ref_spec_dens_y = loaded_dicts[0]["ref_spec_dens"]
    ref_lin_x, ref_lin_y = loaded_dicts[0]["ref_linear_absorption"]
    # Get model data and convert to wavenumber units for plotting
    model_spec_dens_axes = [loaded_dict["model"].spectral_density_axis * consts.invfs_to_wn for loaded_dict in loaded_dicts]
    model_lins = [loaded_dict["mean_linear_absorption"] for loaded_dict in loaded_dicts]
    model_lin_xs, model_lin_ys = zip(*model_lins)
    model_lin_xs = [x * consts.invfs_to_wn * 1e-3 for x in model_lin_xs]

    fig = linearSpectrumPlotInset(
        xs = [ref_spec_dens_x] + model_spec_dens_axes,
        ys = [ref_spec_dens_y] + [loaded_dict["model"].spectral_density.detach() for loaded_dict in loaded_dicts],
        inset_xs = [ref_lin_x * consts.eV_to_kwn] + model_lin_xs,
        inset_ys = [ref_lin_y] + list(model_lin_ys),
        **plot_options,
    )
    _save_or_show(fig, save_name)


def runPlotIntensityTrace(
    loaded_dicts: list[dict],
    plot_options: dict,
    domain: str = "wtw",
    save_name: str | None = None,
    ) -> None:
    """
    Plot the intensity trace for the loaded models.

    Arguments
    ---------
    loaded_dicts : list of dict
        List of dictionaries containing loaded models and reference data.
    plot_options : dict
        Dictionary containing plotting options such as t2_values, trace_point, and batch_size.
    domain : str
        Spectral domain, either 'ttw' (t1, t2, w3) or 'wtw' (w1, t2, w3). Default is 'wtw'.
    save_name : str or None, optional
        Filename to save the plot. If None, the plot will be shown instead of saved.
    """
    trace_point = plot_options.pop("trace_point", None)
    t2_start, t2_stop, t2_step = plot_options.pop("t2_values")
    trace_t2_values = torch.arange(t2_start, t2_stop, t2_step)
    batch_size = plot_options.pop("batch_size", 32)
    reference_t2_values, reference_trace = getReferenceIntensityTrace(
        ref_spectra = loaded_dicts[0]["reference_data"],
        cfg = loaded_dicts[0]["cfg"],
        t2_values = trace_t2_values,
        domain = domain,
        trace_point = trace_point,
        batch_size = batch_size,
    )
    model_traces = [
        getModelIntensityTrace(
            model = loaded_dict["model"],
            cfg = loaded_dict["cfg"],
            t2_values = trace_t2_values,
            trace_point = trace_point,
            batch_size = batch_size,
            reference_data = loaded_dict["reference_data"],
        )
        for loaded_dict in loaded_dicts
    ]

    trace_line_options = copyPlotSettings(LINEAR_LINES)
    trace_line_options[1]["label"] = "GMM (One $t_2$)" if len(loaded_dicts) > 1 else "GMM"
    trace_line_options[2]["label"] = "GMM (Two $t_2$s)"

    first_t2 = int(trace_t2_values[0].item())
    _itmie = lambda t2: r"$I_{max}^{[t_2=" + str(t2) + r"]}$"
    trace_ylabel = f"{_itmie(first_t2)}$(t_2)$ / {_itmie(first_t2)}$({first_t2})$"

    fig = linearSpectrumPlotInset(
        xs = [reference_t2_values] + [trace_t2_values] * len(model_traces),
        ys = [reference_trace] + model_traces,
        line_options = trace_line_options,
        ax_options = {
            "xlabel": "$t_2$ (fs)",
            "ylabel": trace_ylabel,
            "xlim": (float(trace_t2_values.min()), float(trace_t2_values.max())),
            "ylim": (0, "max+10%"),
        },
        show_inset = False,
        **plot_options,
    )
    _save_or_show(fig, save_name)


def runPlotQBCTrace(
    loaded_dicts: list[dict],
    plot_options: dict,
    save_name: str | None = None,  
    ) -> None:
    """
    Plot the QbC trace for the loaded models.

    Arguments
    ---------
    loaded_dicts : list of dict
        List of dictionaries containing loaded models and reference data.
    plot_options : dict
        Dictionary containing plotting options such as t2_values, trace_point, and batch_size.
    save_name : str or None, optional
        Filename to save the plot. If None, the plot will be shown instead of saved.
    """
    trace_point = plot_options.pop("trace_point", None)
    t2_start, t2_stop, t2_step = plot_options.pop("t2_values")
    trace_t2_values = torch.arange(t2_start, t2_stop, t2_step)

    first_t2 = int(trace_t2_values[0].item())
    _itmie = lambda t2: r"$I_{max}^{[t_2=" + str(t2) + r"]}$"
    trace_ylabel = f"{_itmie(first_t2)}$(t_2)$ / {_itmie(first_t2)}$({first_t2})$"

    trace_mean, trace_std = queryByCommittee(
        loaded_dict = loaded_dicts[-1], # Use last loaded dict for QbC
        t2_values = trace_t2_values,
        trace_point = trace_point,
        batch_size = plot_options.pop("batch_size", 32),
    )
    upper_std = trace_mean + trace_std
    lower_std = trace_mean - trace_std

    trace_line_options = copyPlotSettings(LINEAR_LINES)
    trace_line_options[0]["label"] = "Trace Mean"
    trace_line_options[0]["style"] = "line"
    trace_line_options[0]["color"] = "C1"
    trace_line_options[1]["label"] = "$\pm$ 1 SD"
    trace_line_options[1]["style"] = "shaded"
    trace_line_options[1]["color"] = "C1"
    trace_line_options[1]["alpha"] = 0.3
    trace_line_options[1]["y2"] = lower_std

    fig = linearSpectrumPlotInset(
        xs = [trace_t2_values] * 2,
        ys = [trace_mean, upper_std],
        line_options = trace_line_options,
        ax_options = {
            "xlabel": "$t_2$ (fs)",
            "ylabel": trace_ylabel,
            "xlim": (float(trace_t2_values.min()), float(trace_t2_values.max())),
            "ylim": (0, "max+10%"),
        },
        show_inset = False,
        **plot_options,
    )
    # Add vertical line at max std value
    ax = fig.gca()
    max_std_t2_idx = np.argmax(trace_std)
    max_std_t2 = trace_t2_values[max_std_t2_idx].item()
    ax.axvline(x=max_std_t2, color="black", linestyle=":", label=f"Max SD ($t_2={max_std_t2:.0f}$ fs)")
    ax.legend()
    _save_or_show(fig, save_name)


# Entry point
@hydra.main(config_path="./", config_name="plot_cfg", version_base=None)
def main(cfg: OmegaConf) -> None:
    _configure_matplotlib()

    requested_device = cfg.get("device", "cuda")
    if requested_device in {"cuda", "gpu"} and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    run_info = cfg.load_info
    t2_values = torch.tensor(run_info.t2_values)
    filter_options = run_info.filter_options
    filter_options = [
        OmegaConf.to_container(filter_option, resolve=True)
        for filter_option in filter_options
    ]
    assert len(filter_options) == len(run_info.run_dirs), "Number of filter options must match number of run directories."

    # Grab options, save names, and domain
    linear_plot_options = OmegaConf.to_container(cfg.linear_plot_options, resolve=True)
    multidim_plot_options = OmegaConf.to_container(cfg.multidim_plot_options, resolve=True)
    linear_save_name = linear_plot_options.pop("save_name", None)
    multidim_save_name = multidim_plot_options.pop("save_name", None)
    intensity_trace_options = OmegaConf.to_container(cfg.intensity_trace_options, resolve=True)
    intensity_trace_save_name = intensity_trace_options.pop("save_name", None)
    qbc_trace_options = OmegaConf.to_container(cfg.qbc_trace_options, resolve=True)
    qbc_trace_save_name = qbc_trace_options.pop("save_name", None)
    domain = multidim_plot_options.pop("domain", "wtw")

    # Convert to list, since that is what is expected
    if isinstance(run_info.run_dirs, (str, Path)):
        run_info.run_dirs = [run_info.run_dirs]
    loaded_dicts = [
        loadMeanModel(run_dir, filter_options[i], domain=domain, device=device)
        for i, run_dir in enumerate(run_info.run_dirs)
    ]

    # 2DES
    if multidim_plot_options.pop("run"):
        runPlot2DES(
            loaded_dicts = loaded_dicts,
            t2_values = t2_values,
            plot_options = multidim_plot_options,
            domain = domain,
            save_name = multidim_save_name,
        )

    # Spectral density + linear absorption inset
    if linear_plot_options.pop("run"):
        runPlotSpecDensLinAbs(
            loaded_dicts = loaded_dicts,
            plot_options = linear_plot_options,
            save_name = linear_save_name,
        )

    # Intensity trace
    if intensity_trace_options.pop("run"):
        runPlotIntensityTrace(
            loaded_dicts = loaded_dicts,
            plot_options = intensity_trace_options,
            domain = domain,
            save_name = intensity_trace_save_name,
        )

    # QbC
    if qbc_trace_options.pop("run"):
        runPlotQBCTrace(
            loaded_dicts = loaded_dicts,
            plot_options = qbc_trace_options,
            save_name = qbc_trace_save_name,
        )
        

if __name__ == "__main__":
    main()
