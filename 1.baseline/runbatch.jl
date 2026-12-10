"""
Author: cirobr@GitHub
Date: 29-Oct-2026

Template for executing multiple scripts in series.
"""

### arguments
envpath       = "../"
cudadevice    = 1
epochs        = 100
# train_batch   = 2
# accum_steps   = 8
# valid_batch   = train_batch * accum_steps
debugflag     = false


### projects
scripts = [
    # "deeplabv3.jl", # without class 0
    # "deeplabv3_upd.jl", # updated losses, sum reduction
    # "deeplabv3_m.jl", # updated losses, mean reduction
    # "unet5.jl",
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
