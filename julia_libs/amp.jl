function set_model_precision(device)
      if device == cpu
            return f32
      else # device == gpu
            cap = CUDA.capability(CUDA.device())
            @show cap
            # Ampere (8.0) and later have BF16 Tensor Core support for convolutions
            return cap >= v"8.0.0" ? bf16 : f32 # use f32 instead of f16 to avoid NaNs
      end
end


function set_tensor_precision(model_precision)
      if model_precision == f32
            return Float32
      elseif model_precision == bf16
            return BFloat16
      elseif model_precision == f16
            return Float16
      else
            error("Unsupported model precision: $model_precision")
      end
end
