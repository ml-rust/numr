//! Walk shared by the kernels that take one index per element.

use smallvec::SmallVec;

/// Call `visit(element, position)` for every element of an index tensor.
///
/// `element` counts through the index in row-major order. `position` is the
/// offset it addresses in a row-major tensor of `shape`: the element's own
/// coordinates with the one on `dim` replaced by the index value. It is `None`
/// where the index value lies outside `shape[dim]`.
///
/// # Safety
///
/// `indices` must point to `index_shape.iter().product()` elements. For the
/// positions to stay inside `shape`, `index_shape` must have its rank and may
/// not be longer than it on any axis but `dim`.
#[inline(always)]
pub(in crate::runtime::cpu::kernels) unsafe fn for_each_indexed(
    indices: *const i64,
    shape: &[usize],
    index_shape: &[usize],
    dim: usize,
    mut visit: impl FnMut(usize, Option<usize>),
) {
    let ndim = shape.len();
    if ndim == 0 || index_shape.contains(&0) {
        return;
    }

    let mut strides: SmallVec<[usize; 8]> = SmallVec::from_elem(1, ndim);
    for i in (0..ndim - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    let (extent, dim_stride) = (shape[dim] as u64, strides[dim]);
    // The coordinate on `dim` comes from the index, so it adds no stride here.
    strides[dim] = 0;

    let last = ndim - 1;
    let (row_len, row_stride) = (index_shape[last], strides[last]);
    let mut coords: SmallVec<[usize; 8]> = SmallVec::from_elem(0, last);
    let mut element = 0;
    let mut base = 0;
    loop {
        for i in 0..row_len {
            // A negative value converts above every extent, so one unsigned
            // compare checks both ends.
            let value = *indices.add(element) as u64;
            let position =
                (value < extent).then(|| base + i * row_stride + value as usize * dim_stride);
            visit(element, position);
            element += 1;
        }

        // Step to the next row: the innermost outer axis that has room.
        let mut axis = last;
        loop {
            if axis == 0 {
                return;
            }
            axis -= 1;
            coords[axis] += 1;
            base += strides[axis];
            if coords[axis] < index_shape[axis] {
                break;
            }
            base -= coords[axis] * strides[axis];
            coords[axis] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every axis of a 3-D index, against positions worked out one by one.
    #[test]
    fn positions_replace_the_coordinate_on_the_axis() {
        let shape = [3usize, 4, 5];
        for dim in 0..3 {
            let mut index_shape = [2usize, 3, 4];
            index_shape[dim] = 6;
            let total: usize = index_shape.iter().product();
            let indices: Vec<i64> = (0..total as i64).map(|i| i * 7 % 6 - 1).collect();
            let mut seen = 0;
            unsafe {
                for_each_indexed(
                    indices.as_ptr(),
                    &shape,
                    &index_shape,
                    dim,
                    |element, position| {
                        assert_eq!(element, seen);
                        seen += 1;
                        let mut at = [
                            (element / (index_shape[1] * index_shape[2])) as i64,
                            (element / index_shape[2] % index_shape[1]) as i64,
                            (element % index_shape[2]) as i64,
                        ];
                        at[dim] = indices[element];
                        let inside = (0..shape[dim] as i64).contains(&at[dim]);
                        let want = inside.then(|| ((at[0] * 4 + at[1]) * 5 + at[2]) as usize);
                        assert_eq!(position, want, "dim {dim}, element {element}");
                    },
                );
            }
            assert_eq!(seen, total);
        }
    }

    #[test]
    fn an_empty_index_visits_nothing() {
        unsafe {
            for_each_indexed(std::ptr::null(), &[2, 3], &[0, 3], 1, |_, _| panic!());
            for_each_indexed(std::ptr::null(), &[2, 3], &[2, 0], 1, |_, _| panic!());
        }
    }
}
