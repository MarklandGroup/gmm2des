#!/bin/bash
# YOUR HEADER GOES HERE

data_dir="/path/to/data"
ref_spectra="experiment/data2d/nileblue_ethanol.h5"
spec_dens="${data_dir}/experiment/data1d/spec_dens_eVfs.pkl"
linear_absorption="${data_dir}/experiment/data1d/linear_absorption.pkl"
pulse_spectral_profile="${data_dir}/experiment/data1d/pulse_spectral_profile.pkl"
pulse_profile={'filename':${pulse_spectral_profile}}
aux_specs={'linear_absorption':${linear_absorption},'spec_dens':${spec_dens},'pulse_profile':${pulse_profile}}
center_dist="${data_dir}/ir_prob_dist.npy"

name=Experiment_With_Linear
export PYTHONUNBUFFERED=1
uv run gmm2des_train\
    "data.train.data_dir='${data_dir}'"\
    "data.train.filename='${ref_spectra}'"\
    "data.train.auxiliary_spectra=${aux_specs}"\
    "model.centers_from_distribution=${center_dist}"\
    "training/loss=ssim_with_linear"\
    "training.training_args.model_forward.model_forward_fn=realMultidimSpectrumPulseProfileWithLinearAbsorption"\
    "training.training_args.data_forward.data_forward_fn=realMultidimSpectrumWithLinearAbsorption"\
    "training/logging=wandb"\
    "training.logging.name=${name}"