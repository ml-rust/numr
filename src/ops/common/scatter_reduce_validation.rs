//! Shared shape validation of `scatter`, `scatter_reduce` and `gather`.
//!
//! Source element `e` lands at its own coordinates, with the coordinate on the
//! scatter axis replaced by `index[e]`. Off that axis, a source coordinate is a
//! destination coordinate, so the source must not be longer than the
//! destination on any other axis. A longer axis would address past the
//! destination's end. A gather reads by the same rule: its index holds the
//! coordinates, and the input is what they must stay inside.

use crate::error::{Error, Result};

/// Checks that `src_shape` fits inside `dst_shape` on every axis but `dim`.
///
/// Both shapes must have the same rank; the caller checks that first.
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] naming the first axis where the source
/// is longer than the destination.
pub fn validate_scatter_extents(
    dst_shape: &[usize],
    src_shape: &[usize],
    dim: usize,
) -> Result<()> {
    let longer = dst_shape
        .iter()
        .zip(src_shape)
        .enumerate()
        .find(|&(axis, (dst, src))| axis != dim && src > dst);
    match longer {
        Some((axis, (dst, src))) => Err(Error::InvalidArgument {
            arg: "src",
            reason: format!(
                "src shape {src_shape:?} is longer than dst shape {dst_shape:?} on axis {axis} \
                 ({src} > {dst}); only the scatter axis {dim} may differ that way"
            ),
        }),
        None => Ok(()),
    }
}

/// Checks that `index_shape` fits inside `input_shape` on every axis but `dim`.
///
/// # Errors
///
/// Returns [`Error::ShapeMismatch`] when the ranks differ, and
/// [`Error::InvalidArgument`] naming the first axis where the index is longer
/// than the input.
pub fn validate_gather_extents(
    input_shape: &[usize],
    index_shape: &[usize],
    dim: usize,
) -> Result<()> {
    if input_shape.len() != index_shape.len() {
        return Err(Error::ShapeMismatch {
            expected: input_shape.to_vec(),
            got: index_shape.to_vec(),
        });
    }
    let longer = input_shape
        .iter()
        .zip(index_shape)
        .enumerate()
        .find(|&(axis, (input, index))| axis != dim && index > input);
    match longer {
        Some((axis, (input, index))) => Err(Error::InvalidArgument {
            arg: "index",
            reason: format!(
                "index shape {index_shape:?} is longer than input shape {input_shape:?} on axis \
                 {axis} ({index} > {input}); only the gather axis {dim} may differ that way"
            ),
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scatter_axis_may_be_longer() {
        assert!(validate_scatter_extents(&[2, 3], &[2, 9], 1).is_ok());
    }

    #[test]
    fn a_gather_index_may_be_longer_only_on_its_axis() {
        assert!(validate_gather_extents(&[2, 3], &[2, 9], 1).is_ok());
        assert!(validate_gather_extents(&[4, 3], &[2, 3], 1).is_ok());
        assert!(validate_gather_extents(&[2, 3], &[2], 1).is_err());
        let err = validate_gather_extents(&[2, 3], &[5, 3], 1).unwrap_err();
        assert!(err.to_string().contains("axis 0"), "{err}");
    }

    #[test]
    fn a_shorter_source_axis_is_accepted() {
        assert!(validate_scatter_extents(&[4, 3], &[2, 3], 1).is_ok());
    }

    #[test]
    fn a_longer_source_axis_is_rejected() {
        let err = validate_scatter_extents(&[2, 3], &[5, 3], 1).unwrap_err();
        assert!(err.to_string().contains("axis 0"), "{err}");
    }
}
