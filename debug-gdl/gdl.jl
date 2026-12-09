function generalized_dice_loss(
    yhat::AbstractArray, y_onehot::AbstractArray;
    logits::Bool = true,
    include_background::Bool = true,
    exclude_voids::Bool = true,
    reduction::Symbol = :mean,
    square::Bool = false,
    weight_smooth::Real = 1,
    weight_max::Real = 5,
    eps = Flux.epseltype(yhat),
    device = gpu,
)
    @assert size(yhat) == size(y_onehot) || error("yhat and y_onehot must have the same shape")
    @assert reduction in (:none, :mean, :sum) || error("reduction must be :none, :mean or :sum")

    probs  = logits ? Flux.softmax(yhat; dims=3) : clamp01.(yhat)
    target = y_onehot

    # Channel slice if the helper drops background; pixel mask is separate.
    probs, _, target = LibFluxML._include_background_mask(probs, nothing, target, include_background; device=device)

    # Exclude void pixels (all-zero one-hot) from the loss. Do not drop background pixels.
    mask = LibFluxML._exclude_void_pixels(target, exclude_voids=exclude_voids, device=device)

    # Per-class sums. Background pixels remain in these sums.
    intersection = sum(probs .* target .* mask; dims=(1, 2))
    sum_p        = sum(probs .* mask; dims=(1, 2))
    sum_gt       = sum(target .* mask; dims=(1, 2))  # ints

    # Drop background class once, before inverse-frequency weights, so a
    # zero-count background channel cannot dominate `1 / count^2`.
    intersection = LibFluxML._active_classes(intersection, include_background, size(yhat, 3))
    sum_p        = LibFluxML._active_classes(sum_p, include_background, size(yhat, 3))
    sum_gt       = LibFluxML._active_classes(sum_gt, include_background, size(yhat, 3))

    # Generalized weights (inverse frequency, squared) with smoothing + clamp
    # so missing/rare classes in a batch cannot explode the loss.
    smooth = LibFluxML.ofeltype(yhat, weight_smooth)
    w = one(eltype(yhat)) ./ (sum_gt .^ 2 .+ smooth)
    w = clamp.(w, zero(eltype(yhat)), LibFluxML.ofeltype(yhat, weight_max))

    weighted_inter = w .* intersection
    if square
        sum_p_sq  = sum(probs.^2 .* mask; dims=(1, 2))
        sum_gt_sq = sum(target.^2 .* mask; dims=(1, 2))
        sum_p_sq  = LibFluxML._active_classes(sum_p_sq, include_background, size(yhat, 3))
        sum_gt_sq = LibFluxML._active_classes(sum_gt_sq, include_background, size(yhat, 3))
        denom = w .* (sum_p_sq .+ sum_gt_sq)
    else
        denom = w .* (sum_p .+ sum_gt)
    end

    # Sum over classes for generalized dice
    gdl_per_sample = (2 .* sum(weighted_inter; dims=3)) ./ (sum(denom; dims=3) .+ eps)
    avg_per_sample = vec(gdl_per_sample)

    # Reduction
    if reduction === :none
        final_loss = 1 .- avg_per_sample
    elseif reduction === :sum
        final_loss = sum(1 .- avg_per_sample)
    else  # :mean (default)
        final_loss = mean(1 .- avg_per_sample)
    end

    return final_loss
end

# Alias
gdl = generalized_dice_loss
