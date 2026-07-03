"""
Scan the loss values when scanning over different t2s
"""

import hydra
from omegaconf import DictConfig, open_dict
from loguru import logger as log
from gmm2des.utils.utils import loadFile
from gmm2des.scripts import run_train


@hydra.main(version_base=None, config_path="../configs", config_name="loss_scan.yaml")
def main(cfg: DictConfig) -> None:
    # scan_population_times should be a list of lists corresponding to train t2s for each run,
    # or a path to a file containing such a list of lists
    scan_population_times = cfg.scan_population_times
    if isinstance(scan_population_times, str):
        scan_values = loadFile(scan_population_times)
    else:
        scan_values = scan_population_times

    # Validate scan values and convert to list of lists if necessary
    validated_scan_population_times = list()
    for t2 in scan_values:
        if isinstance(t2, (int, float)):
            t2 = [t2]  # Convert to list if it's a single value
        else:
            t2 = t2.tolist()  # Convert to list if it's a numpy array or other iterable
        # add some kind of assertion here
        validated_scan_population_times.append(t2)

    for t2 in validated_scan_population_times:
        log.info(f"Running training with t2 = {t2}...")
        # Update the splits dict with the new t2 values for the training split
        with open_dict(cfg):
            training_args = cfg.training.training_args
            training_args.split_args.splits_dict.train = t2
            cfg.training.training_args = training_args
        # Run the training script with the updated configuration
        run_train.main(cfg)


if __name__ == "__main__":
    main()
