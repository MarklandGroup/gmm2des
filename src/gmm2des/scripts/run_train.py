"""
Run the training for a specific model.
"""

import os
import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
import torch
import datetime
from gmm2des.training.train import train, CachedGPULoader
from gmm2des.training.logger import Logger
from gmm2des.utils.utils import seedAll, seedWorker
from gmm2des.utils.data.split_data import splitData
from loguru import logger as log
import time
from pathlib import Path
import subprocess
from torch.utils.data import DataLoader
from gmm2des.utils.training.parse_cfg import parseTrainConfig
from gmm2des.utils.model.build_model import buildModel
from gmm2des.utils.data.load_data import loadSystemData, loadLinearData
import traceback
from typing import Any
from torch.profiler import (
    profile,
    ProfilerActivity,
    schedule,
    tensorboard_trace_handler,
)
from contextlib import nullcontext


# Set the environment variable PROFILE_RUN to "1" to enable profiling, otherwise it will be disabled by default
ENABLE_PROFILER = os.getenv("PROFILE_RUN", "0") == "1"


def getProfilerContext(
    profiler_schedule: Any,
) -> torch.profiler.profile | nullcontext:
    """
    Returns a context manager for the profiler. If profiling is enabled, it returns the profiler context manager. Otherwise, it returns a null context manager that does nothing.

    Returns
    -------
    ContextManager
        A context manager for the profiler if profiling is enabled, otherwise a null context manager.
    """
    if ENABLE_PROFILER:
        return profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=profiler_schedule,
            on_trace_ready=tensorboard_trace_handler("logs/trace"),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        )
    else:
        return nullcontext()


@hydra.main(version_base=None, config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> None:
    # Keep track of time
    start_time = time.time()

    global_cfg: DictConfig = cfg.global_args
    model_cfg: DictConfig = cfg.model
    train_cfg: DictConfig = cfg.training
    data_cfg: DictConfig = cfg.data.train

    # Create version history
    current_directory = Path.cwd()
    version_directory = current_directory / "logs"
    if not version_directory.exists():
        version_directory.mkdir(parents=True, exist_ok=True)
    # Create a new version directory with an incremented version number
    existing_versions = [
        d for d in version_directory.iterdir() if d.is_dir() and d.name.startswith("version_")
    ]
    version_numbers = [
        int(d.name.split("_")[1]) for d in existing_versions if d.name.split("_")[1].isdigit()
    ]
    new_version_number = max(version_numbers) + 1 if version_numbers else 0
    new_version_directory = version_directory / f"version_{new_version_number}"
    new_version_directory.mkdir(parents=True, exist_ok=True)
    log.info(f"Created new version directory: {new_version_directory}")
    try:
        # Go to the new version directory to save logs and checkpoints
        os.chdir(new_version_directory)

        # Seed for reproducibility
        global_cfg.seed = seedAll(global_cfg.seed)

        # Get device and log info
        device = global_cfg.device
        if device in {"cuda", "gpu"} and torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        # Report CUDA information if using CUDA
        if device.type == "cuda":
            log.info(f"CUDA version: {torch.version.cuda}")  # ty: ignore
            log.info(f"Number of CUDA devices: {torch.cuda.device_count()}")
            log.info(f"Current CUDA device: {torch.cuda.current_device()}")
            log.info(f"CUDA device name: {torch.cuda.get_device_name(device)}")
            log.info(f"nvidia-smi output:\n{subprocess.getoutput('nvidia-smi')}")

        log.info(f"Requested device: {global_cfg.device}, using device: {device}")

        # Prepare data
        g = torch.Generator()
        g.manual_seed(0)  # Use a fixed seed for data generation to ensure reproducibility
        # Load reference data (system or linear) based on the data_cfg.type, then split into train/val/test sets and build dataloaders
        reference_data = (
            loadSystemData(data_cfg)
            if data_cfg.type in {"multidim", "system"}
            else loadLinearData(data_cfg)
        )
        train_data, val_data, test_data, norm_to_idx = splitData(
            reference_data, generator=g, **train_cfg.training_args.split_args
        )
        # Build dataloaders
        # Update batch size -- it's used in loss functions sometimes, so update to be min(specified batch size, training data size)
        dataloader_args: dict = OmegaConf.to_container(train_cfg.dataloader_args)  # ty: ignore
        dataloader_args["batch_size"] = min(dataloader_args["batch_size"], len(train_data))
        # Update the train_cfg with the dataloader_args so that they can be accessed in the loss functions if necessary
        with open_dict(train_cfg):
            train_cfg.dataloader_args = dataloader_args
            if train_cfg.logging._target_ == "wandb":
                cur_name = train_cfg.logging.name if train_cfg.logging.name is not None else ""
                # Add name if using wandb logger so that the logs are organized by version in the wandb dashboard
                train_cfg.logging.name = f"{cur_name}/version_{new_version_number}"
                # Add the model checkpoint path to the optimizer config so that it can be accessed in the optimizer for logging purposes
                train_cfg.load_ckpt = model_cfg.get("load_ckpt", None)
        log.debug(
            f"Updated dataloader batch size to {dataloader_args['batch_size']} based on training data size."
        )
        train_loader = DataLoader(
            train_data, worker_init_fn=seedWorker, generator=g, **dataloader_args
        )
        val_loader = (
            DataLoader(val_data, worker_init_fn=seedWorker, generator=g, **dataloader_args)
            if val_data is not None
            else None
        )
        test_loader = (
            DataLoader(test_data, worker_init_fn=seedWorker, generator=g, **dataloader_args)
            if test_data is not None
            else None
        )
        log.success(
            f"Data prepared: {len(train_data)} training samples, {len(val_data) if val_data is not None else 0} validation samples, {len(test_data) if test_data is not None else 0} testing samples."
        )

        # Build model (stays on CPU until after parseTrainConfig, which runs a forward pass
        # on CPU to compute alignment indices - model buffers must match reference data device
        model = buildModel(model_cfg, reference_data, norm_to_idx=norm_to_idx, device=device)
        log.success(f"Model initialized: {model.__class__.__name__}")

        # Build training components (loss function, optimizer, etc.)
        # parseTrainConfig runs a CPU forward pass inside parseMultiDimFwdArgs to determine
        # t1/w3 alignment indices - model must be on CPU at this point.
        train_components = parseTrainConfig(train_cfg, model, reference_data, device=device)
        log.success("Training components initialized")

        # Move model to GPU if using.
        model.to(device)

        # Refresh all tensor-valued model_forward_fn_args to the training device.
        # parseTrainConfig computed them while the model was on CPU; they must match GPU
        # tensors (lineshape, population_times) inside the compiled forward pass.
        if device.type == "cuda":
            fwd_args = train_components["model_forward_fn_args"]
            for k, v in fwd_args.items():
                if isinstance(v, torch.Tensor):
                    fwd_args[k] = v.to(device, non_blocking=True)
                elif isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
                    fwd_args[k] = [t.to(device, non_blocking=True) for t in v]

            # Pre-cache data on GPU to eliminate per-batch data transfers.
            # data_forward_fn is applied once here (FFT, .real, etc.), then replaced
            # with an identity so runEpoch never re-runs it. moveBatchToDevice inside
            # runEpoch always produces a fresh dict, so .pop("population_time") is safe.
            _fwd = train_components["data_forward_fn"]
            _fwd_args = train_components["data_forward_fn_args"]
            train_loader = CachedGPULoader(train_loader, _fwd, _fwd_args, device)
            if val_loader is not None:
                val_loader = CachedGPULoader(val_loader, _fwd, _fwd_args, device)
            if test_loader is not None:
                test_loader = CachedGPULoader(test_loader, _fwd, _fwd_args, device)
            train_components["data_forward_fn"] = lambda batch: batch
            train_components["data_forward_fn_args"] = dict()

        # Build logger
        logger = Logger(train_cfg.logging)

        # Save the configuration
        with open("full_config.yaml", "w") as f:
            OmegaConf.save(config=cfg, f=f.name)
        log.success(f"Configuration saved to {f.name}")

    except Exception as e:
        log.error(f"An error occurred during training: {e}")
        log.error(f"Traceback:\n{traceback.format_exc()}")
        raise e

    # Train the model
    profiling_schedule = {"wait": 1, "warmup": 1, "active": 3, "repeat": 2}
    if "profiling_schedule" in train_cfg:
        # Use dict union to update, and prioritize train_cfg.profiling_schedule if there are any overlapping keys
        profiling_schedule = profiling_schedule | OmegaConf.to_container(
            train_cfg.profiling_schedule
        )
    profiling_schedule = schedule(**profiling_schedule)

    with getProfilerContext(profiling_schedule) as profiler:
        training_args: DictConfig = train_cfg.training_args
        train_components["profiler"] = profiler  # Add profiler to train components
        train(
            model=model,
            train_data=train_loader,
            val_data=val_loader,
            test_data=test_loader,
            device=device,
            logger=logger,
            num_epochs=train_cfg.training_args.num_epochs,
            training_args=training_args,
            **train_components,
        )

    # Report total training time
    time_elapsed = datetime.timedelta(seconds=time.time() - start_time)
    log.success(f"Training completed in {time_elapsed} (hh:mm:ss).")


if __name__ == "__main__":
    main()
