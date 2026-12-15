"""
Author: cirobr@GitHub
Date: 29-Oct-2026

Template for executing multiple scripts in series.
"""

### arguments
envpath       = "../"
cudadevice    = 1
# epochs        = 200
# train_batch   = 2
# accum_steps   = 8
# valid_batch   = train_batch * accum_steps
debugflag     = false


### projects
scripts = [
    "run-1.jl", # baseline
    "run-2.jl", # pre-trained, softened opt, weighted.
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
