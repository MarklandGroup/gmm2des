#!/bin/bash
# YOUR HEADER GOES HERE

data_dir="/path/to/data"
ref_spectra="nileblue_ethanol/data2d/nileblue_ethanol.h5"
spec_dens="${data_dir}/nileblue_ethanol/data1d/spec_dens_eVfs.pkl"
linear_absorption="${data_dir}/nileblue_ethanol/data1d/linear_absorption.pkl"
aux_specs={'linear_absorption':${linear_absorption},'spec_dens':${spec_dens}}
center_dist="${data_dir}/ir_prob_dist.npy"

name=NileBlue
export PYTHONUNBUFFERED=1
uv run gmm2des_train\
    "data.train.data_dir='${data_dir}'"\
    "data.train.filename='${ref_spectra}'"\
    "data.train.auxiliary_spectra=${aux_specs}"\
    "model.centers_from_distribution='${center_dist}'"\
    "training/logging=wandb"\
    "training.logging.name=${name}"