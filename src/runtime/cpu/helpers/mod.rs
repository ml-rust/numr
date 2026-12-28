//! Helper functions for CPU tensor operations
//!
//! This module contains shared helper functions used by operation implementations,
//! organized by functional category.

pub mod activation;
pub mod binary;
pub mod bincount;
pub mod color;
pub mod color_packed;
pub mod compare;
pub mod cumulative;
pub mod fused_elementwise;
pub mod fwht;
pub mod image;
pub mod image_resize;
pub mod indexing;
pub mod pad_reflect;
pub mod pad_replicate;
pub mod reduce;
pub mod scalar;
pub mod shape;
pub mod snake;
pub mod unary;

// Re-export all helper functions
pub(crate) use activation::{ActivationOp, FusedActivationMulOp};
pub use activation::{activation_op_impl, elu_impl, fused_activation_mul_impl, leaky_relu_impl};
pub use binary::{binary_op_impl, binary_op_into_impl};
pub use bincount::{bincount_impl, bincount_with_len_impl};
pub use color::{
    color_float_ok, float_to_rgb24_run, rgb_to_yuv_run, rgb24_to_float_run, yuv_to_rgb_run,
};
pub use color_packed::{float_to_packed_rgb24_run, packed_rgb24_to_float_run, pad_packed_luma_run};
pub use compare::compare_op_impl;
pub use cumulative::{cumprod_impl, cumsum_impl, logsumexp_impl};
pub use fused_elementwise::{fused_add_mul_impl, fused_mul_add_impl, fused_mul_add_scalar_impl};
pub use fwht::fwht_impl;
pub use image::image_run;
pub use image_resize::{resize_alloc, resize_into};
pub use indexing::{
    embedding_lookup_impl, gather_2d_impl, gather_impl, gather_nd_impl, index_put_impl,
    index_select_impl, masked_fill_impl, masked_select_impl, scatter_impl, scatter_reduce_impl,
    slice_assign_impl,
};
pub use pad_reflect::pad_reflect_impl;
pub use pad_replicate::pad_replicate_impl;
pub use reduce::{reduce_impl, reduce_impl_with_precision};
pub use scalar::scalar_op_impl;
pub use shape::{cat_impl, chunk_impl, pad_impl, repeat_impl, roll_impl, split_impl, stack_impl};
pub use snake::{snake_beta_bwd_impl, snake_beta_impl};
pub use unary::unary_op_impl;

// Re-export operation types used by callers
pub use crate::ops::{BinaryOp, UnaryOp};

// Re-export dispatch macro and shared helpers
pub use crate::dispatch_dtype;
pub(crate) use crate::runtime::ensure_contiguous;
