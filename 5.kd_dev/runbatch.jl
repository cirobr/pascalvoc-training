"""
Author: cirobr@GitHub
Date: 16-Dec-2026

Template for executing multiple scripts in series.
"""

### arguments
envpath     = "../"
cudadevice  = 1
epochs      = 500
# train_batch = 2
# accum_steps = 16
# valid_batch = min(train_batch * accum_steps, 16)
debugflag   = false


### projects
scripts = [
    # "unet5_fe.jl",
    "unet5_be_dice.jl",
    "unet5_be_gdl.jl",
    "unet5_be_ce.jl",
    "unet5_be_focal.jl",
    # "espnet_fe.jl",
]
scriptfolders = [s[1:end-3] for s in scripts]

# cleanup folders
models = @. "models/" * scriptfolders * "/"
tblogs = @. "tblogs/" * scriptfolders * "/"

@info "Batch started"
@. rm(models, force=true, recursive=true)
@. rm(tblogs, force=true, recursive=true)
@. include(scripts)
@info "Batch completed!"
