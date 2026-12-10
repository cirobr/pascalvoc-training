function diceloss(yhat, y_onehot; exclude_voids=true, include_background=false)
    # 1. Void mask on the original tensor
    valid_pixels = LibFluxML._valid_pixel_mask(y_onehot; exclude_voids=exclude_voids)
    mask = valid_pixels === nothing ? nothing :
        reshape(valid_pixels, size(y_onehot, 1), size(y_onehot, 2), 1, size(y_onehot, 4))

    # 2. Probabilities, then active-class view
    probs = Flux.softmax(yhat, dims=3)
    probs  = LibFluxML._active_class_view(probs;  include_background=include_background)
    target = LibFluxML._active_class_view(y_onehot; include_background=include_background)

    # 3. Apply validity mask
    probs_valid  = mask === nothing ? probs  : probs  .* mask
    target_valid = mask === nothing ? target : target .* mask

    loss = [
        Flux.dice_coeff_loss(probs_valid[:, :, c, :], target_valid[:, :, c, :])
        for c in axes(target_valid, 3)
    ]
    return loss
end