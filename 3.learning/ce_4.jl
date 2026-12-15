"""
Author: cirobr@GitHub
Date: 06-Dec-2026

Template for training vision models.
"""

@info "*** Project $( basename(@__FILE__) ) started ***"
cd(@__DIR__)

### arguments
# envpath     = "../"
# cudadevice  = 1
# epochs      = 500
train_batch = 2
accum_steps = 8
valid_batch = train_batch * accum_steps
# debugflag   = false


### libs
using Pkg
Pkg.activate(expanduser(envpath))

using CUDA
using Flux, cuDNN
import Flux: gpu, cpu
dev = cpu
if CUDA.has_cuda_gpu()
      dev = gpu
      CUDA.device!(cudadevice)
      @info "gpu OK"
else
      @warn "gpu disabled: using cpu."
end

# setup mixed precision
include("../julia_libs/amp.jl")
const MP = set_model_precision(dev)
const TP = set_tensor_precision(MP)
@info "using $MP for model precision and $TP for tensor precision"

# using TinyMachines
using Metalhead
using Images
using DataAugmentation
using OffsetArrays
using DataFrames
using MLUtils
using ParameterSchedulers
import ParameterSchedulers: Sequence, CosAnneal
using Random
using CSV
using JLD2
using TensorBoardLogger
using Printf
using ProgressMeter
import Statistics: mean, minimum, maximum, norm, std, median
import StatsBase: countmap

# private libs
using DeepLab
using LibFluxML
using PreprocessingImages; const p=PreprocessingImages
import LibDataAug: apply_data_augmentation, wrap_data, unwrap_data
using PascalVocTools; const pv=PascalVocTools
using LibCUDA
include("../julia_libs/class_labels.jl")


# dataset constants
const imagesize  = (500, 500)  # original size
const framesize  = (512, 512)
const classnrs  = pv.class_numbers   # 0:20
const C_out      = length(classnrs)

C_in = 3
# C_in = 1
colorflag =  C_in == 3 ? true : false

# imagenet constants
const imagenet_means = [0.485, 0.456, 0.406] .|> Float32
const imagenet_stds  = [0.229, 0.224, 0.225] .|> Float32


# custom functions
function get_image(path::String; colorflag::Bool)
      img = Images.load(expanduser(path))
      return colorflag ? RGB{N0f8}.(img) : Gray{N0f8}.(img)
end

# Pascal VOC mask PNG to integers conversion
to_ids(mask) = mask.index

function get_mask(path::String)
      return Images.load(expanduser(path)) |> mask->to_ids(mask) .|> Int16
end

function normalize_tensor(x::AbstractArray; means::AbstractVector, stds::AbstractVector)
      n = size(means)[1]
      @assert n ∈ [1,3]
      @assert n == size(stds)[1]

      if n == 3
            means = reshape(means, (1,1,3))
            stds  = reshape(stds,  (1,1,3))
      end
      
      return (x .- means) ./ (stds)
end

function convert_image_to_tensor(img)
      return p.image2Float32(img) # HWC
end

function convert_mask_to_tensor(mask)
      m = Flux.onehotbatch(mask, (classnrs..., 255), 255) |> # CHW
            x->permutedims(x, (2,3,1)) .|>                   # HWC
            Bool
      return @view m[:,:,1:end-1] # remove void/255 class
end


# images augmentation
intensity_trainpipe =
    ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.15) |>
    Maybe(RandomGrayscale(0.1)) |>
    Maybe(Posterize(6), 0.1) |>
    Maybe(Solarize(0.5), 0.1) |>
    Maybe(AdjustSharpness(2.0), 0.3) |>
    Maybe(GaussianBlur((0.1, 2.0); kernel_size=(5, 9)), 0.5)

    intensity_validpipe = Identity()

geometric_trainpipe =
    Maybe(FlipX{2}(), 0.5) |>
    Maybe(Rotate(15), 0.5) |>
    Maybe(WarpAffine(0.1), 0.4) |>
    Maybe(RandomPerspective(0.2), 0.5) |>
    RandomResizedCrop(framesize;
                      scale = (0.4, 1.0),
                      ratio = (0.8, 1.2))

geometric_validpipe = CenterCrop(framesize)
@info "environment OK"


### folders
outputfolder  = basename(@__FILE__)[1:end-3] * "/"

datasetfolder = "../dataset/"

modelsfolder  = "./models/" * outputfolder
if isdir(modelsfolder)   rm(modelsfolder, force=true, recursive=true)   end
mkpath(expanduser(modelsfolder))

tblogsfolder  = "./tblogs/" * outputfolder
if isdir(tblogsfolder)   rm(tblogsfolder, force=true, recursive=true)   end
mkpath(expanduser(tblogsfolder))
@info "folders OK"


### data frames
df = CSV.read(expanduser(datasetfolder) * "dftrain.csv", DataFrame)
dftest = CSV.read(expanduser(datasetfolder) * "dftest.csv", DataFrame)

# split df into train and valid
Random.seed!(1234)
N = size(df, 1)
train_idx, val_idx = MLUtils.splitobs(1:N, at=0.7, shuffle=true)
dftrain = df[train_idx, :]
dfvalid = df[val_idx, :]
# dftrain = first(dftrain, 100)
# dfvalid = first(dfvalid, 50)
# @warn "train/valid split: $(size(dftrain,1)) train, $(size(dfvalid,1)) valid"
Ntrain = size(dftrain, 1)
Nvalid = size(dfvalid, 1)
@info "data frames OK"


# debug mode
if debugflag
      dftrain = first(dftrain, 3)
      dfvalid = first(dfvalid, 2)
      train_batch = 1
      accum_steps = 1
      valid_batch = 1
      epochs  = 2
      @warn "Debug mode is ON"
end
Ntrain = size(dftrain, 1)
Nvalid = size(dfvalid, 1)
# end debug mode


### normalization statistics (memory-lean, lock-protected)
# normalization statistics are calculated over immutable dataset,
# except for padding
# means_acc = zeros(Float32, C_in)
# sumsq_acc = zeros(Float32, C_in)
# n_acc     = Ref(0.0) # mutable scalar
# const stats_lock = ReentrantLock()
# @showprogress desc="norm stats" color=:white Threads.@threads for i in 1:Ntrain
#       img = get_image(expanduser(dftrain.X[i]); colorflag=colorflag)
#       img = apply_data_augmentation(img;
#                   intensity_tfm=Identity(),
#                   geometric_tfm=CenterCrop(imagesize))
#       x = convert_image_to_tensor(img) # one-hot HWC

#       # local moments for this image
#       local_sum   = zeros(Float32, C_in)
#       local_sumsq = zeros(Float32, C_in)
#       for c in 1:C_in
#             xc = @view x[:,:,c]
#             local_sum[c]   = sum(xc)
#             local_sumsq[c] = sum(abs2, xc)
#       end
#       npix = length(x) ÷ C_in

#       # protected update of the shared accumulators
#       lock(stats_lock) do
#             means_acc .+= local_sum
#             sumsq_acc .+= local_sumsq
#             n_acc[]    += npix
#       end
# end

# means = means_acc ./ n_acc
# stds  = sqrt.(max.(sumsq_acc ./ n_acc .- means.^2, 0))

# means = means |> x->trunc.(x,digits=4) .|> Float32
# stds  = stds  |> x->trunc.(x,digits=4) .|> Float32
means = imagenet_means
stds  = imagenet_stds
@info "normalization means: $means"
@info "normalization stds:  $stds"
@info "normalization statistics OK"


### (optional) re-sampling training set for regularization
# image_classes = [rarest_class(expanduser(p)) for p in dftrain.y]
# image_classes = Vector{Int}(undef, Ntrain)
# @showprogress desc="rarest classes" color=:white Threads.@threads for i in 1:Ntrain
#       image_classes[i] = rarest_class(expanduser(dftrain.y[i]))
# end

# dfview, _ = oversample(dftrain, image_classes; fraction=0.4, shuffle=true)
# dfview, _ = undersample(dftrain, image_classes; shuffle=true)
# dfbal = getobs(dfview)
# @info "Original size: $(nrow(dftrain)), balanced size: $(nrow(dfbal))"
# dftrain = dfbal
# dfbal = nothing
# @info "re-sampling OK"

Ntrain = size(dftrain, 1)
Nvalid = size(dfvalid, 1)
@info "data frames OK"


# class frequencies are calculated over re-sampled training set
cs  = zeros(Int, 256) # all counters are zeroed (0:255)
const cs_lock = ReentrantLock()
@showprogress desc="class freqs" color=:white Threads.@threads for i in 1:Ntrain
      mask = get_mask(expanduser(dftrain.y[i]))
      wrapped = wrap_data(mask)
      wrapped = apply(CenterCrop(imagesize), wrapped)
      mask = unwrap_data(wrapped)
      counts = MLUtils.group_counts(mask)

      # protected update of counters
      lock(cs_lock) do
            for (k,v) in counts   cs[k+1] += v   end
      end
end
cs = cs[1:C_out]
@assert length(cs) == C_out || error("classes are not matching")
# cs = cs[2:C_out]   # background class 0 removed
@info "class frequencies: $cs"


# loss weights are calculated over re-sampled training set
median_weights, inverse_weights, inverse_squared_weights, inverse_class_weights =
      LibFluxML.compute_class_weights(cs)
# @show minimum(median_weights), maximum(median_weights)
# @show minimum(inverse_weights), maximum(inverse_weights)
# @show minimum(inverse_squared_weights), maximum(inverse_squared_weights)
# @show minimum(inverse_class_weights), maximum(inverse_class_weights)

train_weights = median_weights |> MP |> dev
@info "min weights: $(minimum(cpu(train_weights))), max weights: $(maximum(cpu(train_weights)))"

ys = nothing
@info "loss weights OK"


# data loading
struct PascalVocDataset
    df::DataFrame
    intensity_tfm
    geometric_tfm
end

Flux.numobs(d::PascalVocDataset) = nrow(d.df)

function Flux.getobs(d::PascalVocDataset, i::Int)
      row = d.df[i, :]
      
      img  = get_image(expanduser(row.X); colorflag=colorflag)
      mask = get_mask(expanduser(row.y))
    
      img, mask = apply_data_augmentation(img, mask;
                        intensity_tfm = d.intensity_tfm,
                        geometric_tfm = d.geometric_tfm,
      )

      X = convert_image_to_tensor(img) |>
            x -> normalize_tensor(x; means=means, stds=stds) |> MP
      y = convert_mask_to_tensor(mask)
      
      return (X, y)
end

# Batch version
function Flux.getobs(d::PascalVocDataset, idx::AbstractVector{<:Integer})
    [Flux.getobs(d, i) for i in idx]
end

train_dataset = PascalVocDataset(dftrain,
                              intensity_trainpipe,
                              geometric_trainpipe,
)

valid_dataset = PascalVocDataset(dfvalid,
                              intensity_validpipe,
                              geometric_validpipe,
)

# data loaders
Random.seed!(1234)
train_loader = Flux.DataLoader(train_dataset,
                        batchsize=train_batch,
                        buffer=true,
                        collate=true,
                        parallel=true,
                        shuffle=true,
)

valid_loader = Flux.DataLoader(valid_dataset,
                        batchsize=valid_batch,
                        buffer=true,
                        collate=true,
                        parallel=true,
                        shuffle=false,
)
@info "data loaders OK"


### model
bb = Metalhead.create_model("timm/resnet50.tv2_in1k"; in_chans=3)
modelcpu = DeepLabV3(C_in, C_out;
    backbone=bb,
    use_aux=true,
    aspp_rates=(6,12,18),
)
# fpfn = "../1.baseline/models/deeplabv3_m/bestmodel.jld2"
# LibFluxML.loadModelState!(fpfn, modelcpu)
# @info "model loaded from $fpfn"
model = modelcpu |> MP |> dev
@info "model OK"


# model checkpoint
function testfn(model, X, y)   # loss function for testing purposes only
      yhat = model(X)
      return Flux.mse(yhat, y)
end

(X,y) = first(train_loader)
X = X |> dev
y = y |> dev
loss = testfn(model, X, y)   # arguments (model, X, y) - follows Flux.train! >= 0.13.9
@assert !isnan(loss) || error("model checkpoint failure")
@info "model checkpoint OK"


# loss functions
lossfn(yhat, y) = LibFluxML.ce_loss(yhat, y;
                        logits=true,
                        include_background=true,
                        exclude_voids=true,
                        reduction=:mean,
                        # weights=train_weights,
)

function trainfn(model, X, y)
      if isnothing(model.aux_classifier)
            yhat = model(X)
            return lossfn(yhat, y)
      else
            yhat, aux = model(X, Val(:aux))
            return lossfn(yhat, y) + 0.4f0 * lossfn(aux, y)
      end
end

validfn(yhat, y) = LibFluxML.iou_loss(yhat, y;
                        logits=true,
                        include_background=true,
                        exclude_voids=true,
                        reduction=:mean,
)
@info "loss functions OK"


### DeepLabV3(backbone, aspp, classifier, aux_classifier, main_idx, aux_idx)
### main_idx / aux_idx contain no parameters
# optimizer & scheduler
lr_backbone = 1e-4
lr_aspp     = 1e-3
lr_head     = 3e-3   # classifier + aux_classifier
β = (0.9, 0.999)
λ = 5e-5


opt = OptimiserChain(
      Flux.AccumGrad(accum_steps),
      Flux.AdamW(lr_backbone, β, λ),
)
opt_mp = Flux.MixedPrecision(opt)
optimizerState = Flux.setup(opt_mp, model)

Flux.adjust!(optimizerState.aspp, lr_aspp)
Flux.adjust!(optimizerState.classifier, lr_head)
Flux.adjust!(optimizerState.aux_classifier, lr_head)

T1 = 10
T2 = 60 - T1
T3 = 500 - (T1+T2)

# aspp scheduler
lraspp_1 = 5e-5
lraspp_2 = lr_aspp
lraspp_3 = 1e-5
raising_aspp   = Triangle(l0=lraspp_1, l1=lraspp_2, period=2*T1) # 1/2 period triangle
cosine_aspp    = CosAnneal(l0=lraspp_2, l1=lraspp_3, period=T2, restart=false)
constant_aspp  = lraspp_3
scheduler_aspp = Sequence(raising_aspp => T1, cosine_aspp => T2, constant_aspp => T3)

# head scheduler
lrhead_1 = 5e-5
lrhead_2 = lr_head
lrhead_3 = 1e-5
raising_head   = Triangle(l0=lrhead_1, l1=lrhead_2, period=2*T1) # 1/2 period triangle
cosine_head    = CosAnneal(l0=lrhead_2, l1=lrhead_3, period=T2, restart=false)
constant_head  = lrhead_3
scheduler_head = Sequence(raising_head => T1, cosine_head => T2, constant_head => T3)
@info "optimizer OK"


# one-number metrics
acc_score(yhat,y) = LibFluxML.acc_score(yhat, y; logits=true, exclude_voids=true)
f1_score(yhat,y)  = LibFluxML.f1_score(yhat, y; logits=true, exclude_voids=true)
iou_score(yhat,y) = LibFluxML.iou_score(yhat, y; logits=true, exclude_voids=true)
mean_iou(yhat,y)  = LibFluxML.per_class_iou(yhat, y; logits=true, exclude_voids=true, reduction=:mean)
validCE(yhat, y)  = LibFluxML.ce_loss(yhat, y; logits=true, include_background=true, exclude_voids=true,
                              weights=train_weights, reduction=:mean)
metrics = [
      acc_score,
      f1_score,
      iou_score,
      mean_iou,
      # validCE,
]

# per-class metrics
per_class_iou_score(yhat,y) = LibFluxML.per_class_iou(yhat, y; logits=true, exclude_voids=true)
@info "metrics OK"


# tensorboard logger
logger = TBLogger(expanduser(tblogsfolder))
@info "tensorboard logger OK"


# warmup training
@info "warmup training..."
LibCUDA.cleangpu()

loader = first(train_loader, 1) .|> dev
Flux.freeze!(optimizerState)
Flux.trainmode!(model)
Flux.train!(model, loader, optimizerState) do m, x, y
      trainfn(m, x, y)
end
Flux.thaw!(optimizerState)
loader = nothing
@info "warmup OK"


###########################################
### training
###########################################
@info "start training ..."
println()

# model checkpoint & early stopping
model_monitor = LibFluxML.EarlyStopper()    # used for model saving only
model_monitor.number_since_best = 10*epochs # not used
model_monitor.patience = 10*epochs          # not used

stop_monitor = LibFluxML.EarlyStopper()
stop_monitor.number_since_best = 20  # to bypass noise peaks
stop_monitor.patience = 5

# training loop
LibCUDA.cleangpu()
reset!(logger)
Flux.freeze!(optimizerState.backbone)

validlosses = []
# for epoch in 1:epochs
for (eta_head, eta_aspp, epoch) in zip(scheduler_head, scheduler_aspp, 1:epochs)
      # LibCUDA.garbage_collection()
      LibCUDA.cleangpu()
      if epoch == T1+1
            Flux.thaw!(optimizerState)
            Flux.adjust!(optimizerState.backbone, lr_backbone)
      end

      @printf "*** Epoch %d/%d ***\n" epoch epochs
      Flux.adjust!(optimizerState.classifier, eta_head)
      Flux.adjust!(optimizerState.aux_classifier, eta_head)
      Flux.adjust!(optimizerState.aspp, eta_aspp)
      @printf "Learning rate (head): %.3e \n" eta_head
      @printf "Learning rate (aspp): %.3e \n\n" eta_aspp

      # train epoch
      trainloss = 
            trainEpoch!(trainfn, model, train_loader, optimizerState; device=dev)
      @assert !isnan(trainloss) || error("training loss is NaN")
      @printf "Training loss: %.4f \n\n" trainloss

      # evaluate epoch
      validloss, validmetrics = 
            evaluateEpoch(validfn, model, valid_loader, metrics; device=dev)
      @assert !isnan(validloss) || error("validation loss is NaN")
      @printf "Validation loss: %.4f \n" validloss

      push!(validlosses, validloss)
      avg_valid_loss = LibFluxML.last_n_average(validlosses, 3)
      @assert !isnan(avg_valid_loss) || error("average validation loss is NaN")
      @printf "Avg validation loss: %.4f \n" avg_valid_loss

      for metric in zip(metrics, validmetrics)
            metric_name  = nameof(metric[1])
            metric_value = metric[2]
            @printf "   %s: %.4f \n" metric_name metric_value
      end
      println()

      # per-class IoU
      losses = 
            LibFluxML.evaluatePerClassMetric(model, valid_loader, per_class_iou_score; device=dev)
      println("Per-class IoU:")
      for (i, loss) in enumerate(losses)
            @printf "   IoU Class %d: %.4f \n" classnrs[i] loss
      end
      println()

      # log data
      Base.with_logger(logger) do
            @info "Loss/Training" train_loss=trainloss
            @info "Loss/Validation" valid_loss=validloss log_step_increment=0
            @info "Loss/Avg_Validation" avg_valid_loss=avg_valid_loss log_step_increment=0

            for (metric, value) in zip(metrics, validmetrics)   # log metrics
                  metric_name = nameof(metric)
                  @info "Metric/Validation/$metric_name" metric=value log_step_increment=0
            end
            
            for (i, loss) in enumerate(losses)   # log per-class IoU
                  class_name = "Class $(classnrs[i])"
                  @info "Metric/Validation/IoU/$class_name" metric=loss log_step_increment=0
            end
      end

      # model checkpoint & early stopping
      push!(model_monitor.validation_losses, validloss)
      _ = early_stop!(model_monitor)

      push!(stop_monitor.validation_losses, avg_valid_loss)
      earlystop = early_stop!(stop_monitor)

      if model_monitor.improved_validation
            LibFluxML.saveModelState(expanduser(modelsfolder) * "model.jld2", model)
      end
      if earlystop   break   end
end # epochs

close(logger)


# rename the best model state
mv(expanduser(modelsfolder) * "model.jld2", expanduser(modelsfolder) * "bestmodel.jld2", force=true)
@info "training OK"


# cleanup
modelcpu = nothing
model    = nothing
LibCUDA.cleangpu()
@info "*** Project $( basename(@__FILE__) ) finished ***"
println()