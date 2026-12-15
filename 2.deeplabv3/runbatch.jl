"""
Author: cirobr@GitHub
Date: 29-Oct-2026

Template for executing multiple scripts in series.
"""

### arguments
envpath       = "../"
cudadevice    = 0
# epochs        = 100
# train_batch   = 2
# accum_steps   = 8
# valid_batch   = train_batch * accum_steps
debugflag     = false


### projects
scripts = [
    # "dice.jl",    # bl pretrained
    # "wdice.jl",   # bl pretrained
    # "ce.jl",      # not pretrained
    # "focal.jl",   # not pretrained
    # "dfl.jl",     # bl pretrained, focal=1.0, dice=1.0 ### rerun
    # "tversky.jl", # bl pretrained
    # "gdl.jl",     # bl pretrained
    # "gdl_bg.jl"   # same as above, background included in loss
    "ce_memo.jl",
    # "gdl_bg.jl",
    # "gdfl.jl",    # bl pretrained, gdl=1.0, focal=1.0 ### rerun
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
