//! Layout: shape, strides, and offset for tensor memory layout

pub use super::shape::Shape;
pub use super::strides::Strides;

use std::fmt;

/// Layout describes the memory layout of a tensor
///
/// A tensor's elements are stored in a contiguous buffer, but not necessarily
/// in row-major order. The layout specifies how to compute the memory address
/// of any element given its indices.
///
/// Address of element at indices `[i0, i1, ..., in]`:
///   offset + i0 * `strides[0]` + i1 * `strides[1]` + ... + in * `strides[n]`
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Layout {
    /// Shape: size along each dimension
    shape: Shape,
    /// Strides: offset (in elements) between consecutive elements along each dimension
    strides: Strides,
    /// Offset: starting element index in the underlying storage
    offset: usize,
}

impl Layout {
    /// Create a new contiguous (row-major/C-order) layout from a shape
    ///
    /// # Example
    /// ```
    /// use numr::tensor::Layout;
    /// let layout = Layout::contiguous(&[2, 3, 4]);
    /// assert_eq!(layout.shape(), &[2, 3, 4]);
    /// assert_eq!(layout.strides(), &[12, 4, 1]);
    /// ```
    pub fn contiguous(shape: &[usize]) -> Self {
        let shape = Shape::from(shape);
        let strides = Self::compute_contiguous_strides(&shape);
        Self {
            shape,
            strides,
            offset: 0,
        }
    }

    /// Create a layout with explicit shape, strides, and offset
    pub fn new(shape: impl Into<Shape>, strides: impl Into<Strides>, offset: usize) -> Self {
        let shape = shape.into();
        let strides = strides.into();
        debug_assert_eq!(shape.len(), strides.len());
        Self {
            shape,
            strides,
            offset,
        }
    }

    /// Create a scalar (0-dimensional) layout
    pub fn scalar() -> Self {
        Self {
            shape: Shape::new(),
            strides: Strides::new(),
            offset: 0,
        }
    }

    /// Compute contiguous strides for a given shape (row-major order)
    fn compute_contiguous_strides(shape: &[usize]) -> Strides {
        if shape.is_empty() {
            return Strides::new();
        }

        // Fill from the last dimension to the first, in place. The product
        // past the outermost dimension is never stored, so it is not computed.
        let mut strides = Strides::from(smallvec::SmallVec::from_elem(1isize, shape.len()));
        for i in (1..shape.len()).rev() {
            // Saturates only for an empty tensor, which has no element to reach.
            strides[i - 1] = strides[i].saturating_mul(shape[i] as isize);
        }
        strides
    }

    /// Get the shape
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Get the strides
    #[inline]
    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    /// Get the offset
    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Number of dimensions (rank)
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Total number of elements
    #[inline]
    pub fn elem_count(&self) -> usize {
        // The other extents of an empty tensor may be too large to multiply.
        if self.shape.contains(&0) {
            return 0;
        }
        self.shape.iter().product()
    }

    /// Check if the tensor is a scalar (0 dimensions)
    #[inline]
    pub fn is_scalar(&self) -> bool {
        self.shape.is_empty()
    }

    /// Check if memory is contiguous (row-major order)
    ///
    /// A layout is contiguous if its strides match row-major order.
    /// Size-1 dimensions are ignored since their stride doesn't affect
    /// memory layout (only one element along that axis).
    /// The offset does not affect contiguity (a narrowed view can still
    /// be contiguous in its stride pattern).
    pub fn is_contiguous(&self) -> bool {
        if self.is_scalar() {
            return true;
        }

        // Walk row-major strides without building them. Size-1 dims do not matter.
        let mut expected = 1isize;
        for (&dim, &actual) in self.shape.iter().zip(self.strides.iter()).rev() {
            if dim != 1 && actual != expected {
                return false;
            }
            expected = expected.wrapping_mul(dim as isize);
        }
        true
    }

    /// Get size along a specific dimension
    ///
    /// Supports negative indexing: -1 is the last dimension
    pub fn dim(&self, d: isize) -> Option<usize> {
        let idx = self.normalize_dim(d)?;
        Some(self.shape[idx])
    }

    /// Get stride along a specific dimension
    pub fn stride(&self, d: isize) -> Option<isize> {
        let idx = self.normalize_dim(d)?;
        Some(self.strides[idx])
    }

    /// Normalize a dimension index (handle negative indices)
    pub fn normalize_dim(&self, d: isize) -> Option<usize> {
        let ndim = self.ndim() as isize;
        let idx = if d < 0 { ndim + d } else { d };
        if idx >= 0 && idx < ndim {
            Some(idx as usize)
        } else {
            None
        }
    }

    /// Compute the linear index (element offset) for given indices
    pub fn index(&self, indices: &[usize]) -> Option<usize> {
        if indices.len() != self.ndim() {
            return None;
        }

        // Check bounds
        for (idx, &dim) in indices.iter().zip(self.shape.iter()) {
            if *idx >= dim {
                return None;
            }
        }

        let mut linear = self.offset as isize;
        for (&idx, &stride) in indices.iter().zip(self.strides.iter()) {
            linear += idx as isize * stride;
        }

        Some(linear as usize)
    }

    /// Create a transposed layout (swap two dimensions)
    pub fn transpose(&self, dim0: isize, dim1: isize) -> Option<Self> {
        let d0 = self.normalize_dim(dim0)?;
        let d1 = self.normalize_dim(dim1)?;

        let mut new_shape = self.shape.clone();
        let mut new_strides = self.strides.clone();

        new_shape.swap(d0, d1);
        new_strides.swap(d0, d1);

        Some(Self {
            shape: new_shape,
            strides: new_strides,
            offset: self.offset,
        })
    }

    /// Create a reshaped layout (if contiguous)
    ///
    /// Returns None if the tensor is not contiguous or shapes don't match
    pub fn reshape(&self, new_shape: &[usize]) -> Option<Self> {
        if !self.is_contiguous() {
            return None;
        }

        if checked_elem_count(new_shape)? != self.elem_count() {
            return None;
        }

        // Preserve offset for views (e.g., from narrow)
        let shape: Shape = new_shape.iter().copied().collect();
        let strides = Self::compute_contiguous_strides(&shape);
        Some(Self {
            shape,
            strides,
            offset: self.offset,
        })
    }

    /// Create a squeezed layout (remove dimensions of size 1)
    pub fn squeeze(&self, dim: Option<isize>) -> Self {
        match dim {
            Some(d) => {
                if let Some(idx) = self.normalize_dim(d).filter(|&i| self.shape[i] == 1) {
                    let mut new_shape = self.shape.clone();
                    let mut new_strides = self.strides.clone();
                    new_shape.remove(idx);
                    new_strides.remove(idx);
                    return Self::new(new_shape, new_strides, self.offset);
                }
                self.clone()
            }
            None => {
                let mut new_shape = Shape::new();
                let mut new_strides = Strides::new();
                for (&s, &st) in self.shape.iter().zip(self.strides.iter()) {
                    if s != 1 {
                        new_shape.push(s);
                        new_strides.push(st);
                    }
                }
                Self::new(new_shape, new_strides, self.offset)
            }
        }
    }

    /// Create an unsqueezed layout (add dimension of size 1)
    pub fn unsqueeze(&self, dim: isize) -> Option<Self> {
        let ndim = self.ndim();
        let idx = if dim < 0 {
            (ndim as isize + dim + 1) as usize
        } else {
            dim as usize
        };

        if idx > ndim {
            return None;
        }

        let mut new_shape = self.shape.clone();
        let mut new_strides = self.strides.clone();

        let new_stride = if idx < ndim {
            new_strides[idx] * new_shape[idx] as isize
        } else {
            1
        };

        new_shape.insert(idx, 1);
        new_strides.insert(idx, new_stride);

        Some(Self::new(new_shape, new_strides, self.offset))
    }

    /// Create a permuted layout by reordering dimensions
    ///
    /// # Arguments
    /// * `dims` - New order of dimensions (permutation of 0..ndim)
    ///
    /// # Returns
    /// None if dims is invalid (wrong length, duplicates, or out-of-range values)
    ///
    /// # Example
    /// ```
    /// use numr::tensor::Layout;
    /// let layout = Layout::contiguous(&[2, 3, 4]);
    /// let permuted = layout.permute(&[2, 0, 1]).unwrap();
    /// assert_eq!(permuted.shape(), &[4, 2, 3]);
    /// assert_eq!(permuted.strides(), &[1, 12, 4]);
    /// ```
    pub fn permute(&self, dims: &[usize]) -> Option<Self> {
        let ndim = self.ndim();

        if dims.len() != ndim {
            return None;
        }

        let mut seen = vec![false; ndim];
        for &d in dims {
            if d >= ndim || seen[d] {
                return None;
            }
            seen[d] = true;
        }

        let mut new_shape = Shape::with_capacity(ndim);
        let mut new_strides = Strides::with_capacity(ndim);

        for &d in dims {
            new_shape.push(self.shape[d]);
            new_strides.push(self.strides[d]);
        }

        Some(Self::new(new_shape, new_strides, self.offset))
    }

    /// Create a narrowed layout (slice along a dimension)
    ///
    /// # Arguments
    /// * `dim` - Dimension to narrow
    /// * `start` - Starting index
    /// * `length` - Number of elements to keep
    ///
    /// # Returns
    /// None if parameters are out of bounds
    ///
    /// # Example
    /// ```
    /// use numr::tensor::Layout;
    /// let layout = Layout::contiguous(&[4, 5, 6]);
    /// let narrowed = layout.narrow(1, 1, 3).unwrap();
    /// assert_eq!(narrowed.shape(), &[4, 3, 6]);
    /// assert_eq!(narrowed.offset(), 6); // Skip first row of dim 1
    /// ```
    pub fn narrow(&self, dim: usize, start: usize, length: usize) -> Option<Self> {
        if dim >= self.ndim() {
            return None;
        }

        let dim_size = self.shape[dim];
        if start >= dim_size || length > dim_size - start {
            return None;
        }

        if length == 0 {
            return None;
        }

        let mut new_shape = self.shape.clone();
        new_shape[dim] = length;

        let new_strides = self.strides.clone();

        let new_offset = self.offset as isize + start as isize * self.strides[dim];
        if new_offset < 0 {
            return None;
        }

        Some(Self::new(new_shape, new_strides, new_offset as usize))
    }

    /// Create a zero-copy diagonal view across two distinct dimensions.
    ///
    /// Matches PyTorch/NumPy semantics: removes `dim1` and `dim2` and appends
    /// the diagonal dimension at the end with stride `strides[dim1] + strides[dim2]`.
    /// Returns `None` if `dim1 == dim2`, either dimension is out of bounds, or
    /// the offset calculation overflows or becomes negative.
    pub fn diagonal(&self, offset: isize, dim1: usize, dim2: usize) -> Option<Self> {
        let ndim = self.ndim();
        if ndim < 2 || dim1 >= ndim || dim2 >= ndim || dim1 == dim2 {
            return None;
        }

        let n1 = self.shape[dim1];
        let n2 = self.shape[dim2];
        let s1 = self.strides[dim1];
        let s2 = self.strides[dim2];

        let (diag_len, new_offset) = if offset >= 0 {
            let off = offset as usize;
            let len = if off >= n2 { 0 } else { n1.min(n2 - off) };
            if len == 0 {
                (0, self.offset)
            } else {
                let delta = offset.checked_mul(s2)?;
                let off_i = (self.offset as isize).checked_add(delta)?;
                if off_i < 0 {
                    return None;
                }
                (len, off_i as usize)
            }
        } else {
            let off = offset.unsigned_abs();
            let len = if off >= n1 { 0 } else { (n1 - off).min(n2) };
            if len == 0 {
                (0, self.offset)
            } else {
                let neg_off = offset.checked_neg()?;
                let delta = neg_off.checked_mul(s1)?;
                let off_i = (self.offset as isize).checked_add(delta)?;
                if off_i < 0 {
                    return None;
                }
                (len, off_i as usize)
            }
        };

        let diag_stride = s1.checked_add(s2)?;

        let mut new_shape = Shape::with_capacity(ndim - 1);
        let mut new_strides = Strides::with_capacity(ndim - 1);
        for d in 0..ndim {
            if d != dim1 && d != dim2 {
                new_shape.push(self.shape[d]);
                new_strides.push(self.strides[d]);
            }
        }
        new_shape.push(diag_len);
        new_strides.push(diag_stride);

        Some(Self::new(new_shape, new_strides, new_offset))
    }

    /// Create a flipped layout along a dimension (zero-copy via negative stride)
    ///
    /// Reverses the order of elements along the specified dimension by:
    /// 1. Negating the stride for that dimension
    /// 2. Adjusting the offset to point to the last element along that dimension
    ///
    /// # Arguments
    /// * `dim` - Dimension to flip (supports negative indexing)
    ///
    /// # Returns
    /// None if dimension is out of bounds
    ///
    /// # Example
    /// ```
    /// use numr::tensor::Layout;
    /// let layout = Layout::contiguous(&[2, 3]); // strides [3, 1]
    /// let flipped = layout.flip(-1).unwrap();   // flip last dim
    /// assert_eq!(flipped.strides(), &[3, -1]);  // negative stride
    /// assert_eq!(flipped.offset(), 2);          // points to last element of row
    /// ```
    pub fn flip(&self, dim: isize) -> Option<Self> {
        let idx = self.normalize_dim(dim)?;

        if self.shape[idx] <= 1 {
            return Some(self.clone());
        }

        let mut new_strides = self.strides.clone();
        let old_stride = self.strides[idx];

        new_strides[idx] = -old_stride;

        let dim_size = self.shape[idx] as isize;
        let stride_factor = (dim_size - 1).checked_mul(old_stride)?;
        let new_offset = (self.offset as isize).checked_add(stride_factor)?;

        if new_offset < 0 {
            return None;
        }

        Some(Self::new(
            self.shape.clone(),
            new_strides,
            new_offset as usize,
        ))
    }

    /// Create a flipped layout along multiple dimensions (zero-copy)
    ///
    /// Equivalent to calling `flip` multiple times, but more efficient.
    ///
    /// # Arguments
    /// * `dims` - Dimensions to flip (supports negative indexing)
    ///
    /// # Returns
    /// None if any dimension is out of bounds
    pub fn flip_dims(&self, dims: &[isize]) -> Option<Self> {
        let mut result = self.clone();
        for &dim in dims {
            result = result.flip(dim)?;
        }
        Some(result)
    }

    /// Create layout from usize strides (convenience for existing code)
    ///
    /// Converts usize strides to isize. All values must fit in isize.
    #[inline]
    pub fn new_unsigned(shape: &[usize], strides: &[usize], offset: usize) -> Self {
        let strides_isize: Strides = strides.iter().map(|&s| s as isize).collect();
        Self {
            shape: shape.into(),
            strides: strides_isize,
            offset,
        }
    }

    /// Get the rank (number of dimensions) - alias for `ndim()`
    #[inline]
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Returns true if the tensor has zero elements
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.elem_count() == 0
    }

    /// Transpose last two dimensions (for matrix operations)
    ///
    /// Common operation for matmul: transpose(-2, -1)
    #[inline]
    pub fn t(&self) -> Option<Self> {
        if self.ndim() < 2 {
            return None;
        }
        let n = self.ndim();
        self.transpose_axes(n - 2, n - 1)
    }

    /// Transpose two dimensions by axis index (usize version)
    ///
    /// Unlike `transpose()` which takes isize for negative indexing support,
    /// this takes usize indices directly.
    pub fn transpose_axes(&self, dim0: usize, dim1: usize) -> Option<Self> {
        if dim0 >= self.ndim() || dim1 >= self.ndim() {
            return None;
        }

        let mut new_shape = self.shape.clone();
        let mut new_strides = self.strides.clone();
        new_shape.swap(dim0, dim1);
        new_strides.swap(dim0, dim1);

        Some(Self {
            shape: new_shape,
            strides: new_strides,
            offset: self.offset,
        })
    }

    /// Squeeze a specific dimension (remove if size is 1)
    ///
    /// Returns None if dim is out of bounds or dimension size is not 1.
    pub fn squeeze_dim(&self, dim: usize) -> Option<Self> {
        if dim >= self.ndim() || self.shape[dim] != 1 {
            return None;
        }

        let mut new_shape = self.shape.clone();
        let mut new_strides = self.strides.clone();
        new_shape.remove(dim);
        new_strides.remove(dim);

        Some(Self::new(new_shape, new_strides, self.offset))
    }

    /// Squeeze all dimensions of size 1
    pub fn squeeze_all(&self) -> Self {
        self.squeeze(None)
    }

    /// Unsqueeze (add dimension of size 1) at a usize index
    pub fn unsqueeze_at(&self, dim: usize) -> Option<Self> {
        if dim > self.ndim() {
            return None;
        }

        let mut new_shape = self.shape.clone();
        let mut new_strides = self.strides.clone();

        let new_stride = if dim < self.ndim() {
            new_strides[dim] * new_shape[dim] as isize
        } else {
            1
        };

        new_shape.insert(dim, 1);
        new_strides.insert(dim, new_stride);

        Some(Self::new(new_shape, new_strides, self.offset))
    }

    /// Permute dimensions according to the given order
    ///
    /// Alias provided for API compatibility. See `permute()`.
    #[inline]
    pub fn permute_dims(&self, dims: &[usize]) -> Option<Self> {
        self.permute(dims)
    }

    /// Flatten dimensions [start_dim, end_dim] into a single dimension
    pub fn flatten(&self, start_dim: usize, end_dim: usize) -> Option<Self> {
        if start_dim > end_dim || end_dim >= self.ndim() {
            return None;
        }

        // Must be contiguous in the flattened range
        for i in start_dim..end_dim {
            if self.strides[i] != self.strides[i + 1] * self.shape[i + 1] as isize {
                return None;
            }
        }

        let flat_size: usize = self.shape[start_dim..=end_dim].iter().product();
        let mut new_shape = Shape::new();
        let mut new_strides = Strides::new();

        for i in 0..start_dim {
            new_shape.push(self.shape[i]);
            new_strides.push(self.strides[i]);
        }

        new_shape.push(flat_size);
        new_strides.push(self.strides[end_dim]);

        for i in (end_dim + 1)..self.ndim() {
            new_shape.push(self.shape[i]);
            new_strides.push(self.strides[i]);
        }

        Some(Self::new(new_shape, new_strides, self.offset))
    }

    /// Create a strided view with arbitrary shape, strides, and offset
    ///
    /// Low-level operation for advanced indexing. The offset is relative
    /// to the current layout's offset.
    pub fn as_strided(&self, shape: &[usize], strides: &[isize], offset: usize) -> Self {
        Self {
            shape: shape.into(),
            strides: strides.into(),
            offset: self.offset + offset,
        }
    }

    /// Compute the minimum storage size required for this layout (in elements)
    ///
    /// For contiguous layouts: elem_count() + offset
    /// For strided layouts: max reachable offset + 1
    pub fn storage_size(&self) -> usize {
        if self.shape.is_empty() {
            return if self.offset > 0 { self.offset + 1 } else { 1 };
        }

        let mut max_offset = self.offset as isize;
        for (&dim, &stride) in self.shape.iter().zip(self.strides.iter()) {
            if dim > 0 && stride > 0 {
                max_offset += (dim as isize - 1) * stride;
            }
        }
        debug_assert!(
            max_offset >= 0,
            "storage_size: negative max_offset {}",
            max_offset
        );
        (max_offset as usize) + 1
    }

    /// Compute linear offset for a multi-dimensional index
    ///
    /// Alias for `index()` for API compatibility.
    #[inline]
    pub fn index_to_offset(&self, indices: &[usize]) -> Option<usize> {
        self.index(indices)
    }

    /// Compute linear offset without bounds checking
    ///
    /// # Safety
    /// Caller must ensure index is within bounds.
    #[inline]
    pub unsafe fn index_to_offset_unchecked(&self, index: &[usize]) -> usize {
        let mut offset = self.offset as isize;
        for (&i, &stride) in index.iter().zip(self.strides.iter()) {
            offset += i as isize * stride;
        }
        offset as usize
    }

    /// Convert linear offset back to multi-dimensional index
    ///
    /// Only works correctly for contiguous layouts.
    pub fn offset_to_index(&self, mut offset: usize) -> Option<Vec<usize>> {
        if !self.is_contiguous() || offset >= self.elem_count() {
            return None;
        }

        let mut index = Vec::with_capacity(self.ndim());
        for &stride in self.strides.iter() {
            if stride > 0 {
                let s = stride as usize;
                index.push(offset / s);
                offset %= s;
            } else {
                index.push(0);
            }
        }

        Some(index)
    }

    /// Compute broadcast shape between this layout and another
    pub fn broadcast_shape(&self, other: &Layout) -> Option<Vec<usize>> {
        Self::broadcast_shapes(self.shape(), other.shape())
    }

    /// Compute broadcast shape between two shapes
    pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
        let max_rank = a.len().max(b.len());
        let mut result = vec![0usize; max_rank];

        for i in 0..max_rank {
            let dim_a = if i < a.len() { a[a.len() - 1 - i] } else { 1 };
            let dim_b = if i < b.len() { b[b.len() - 1 - i] } else { 1 };

            if dim_a == dim_b {
                result[max_rank - 1 - i] = dim_a;
            } else if dim_a == 1 {
                result[max_rank - 1 - i] = dim_b;
            } else if dim_b == 1 {
                result[max_rank - 1 - i] = dim_a;
            } else {
                return None;
            }
        }

        Some(result)
    }

    /// Create a broadcast layout to a target shape
    ///
    /// Returns None if shapes are not broadcastable
    pub fn broadcast_to(&self, target: &[usize]) -> Option<Self> {
        if target.len() < self.ndim() {
            return None;
        }

        // The result's shape is `target` itself. Leading padded dims and
        // broadcast size-1 dims get stride 0; matching dims keep their stride.
        let pad = target.len() - self.ndim();
        let mut new_strides = Strides::from(smallvec::SmallVec::from_elem(0isize, target.len()));

        for (i, (&s, &st)) in self.shape.iter().zip(self.strides.iter()).enumerate() {
            let t = target[pad + i];
            if s == t {
                new_strides[pad + i] = st;
            } else if s != 1 {
                return None;
            }
        }

        // An element count past `usize` would wrap in every size taken from it.
        checked_elem_count(target)?;

        Some(Self::new(Shape::from(target), new_strides, self.offset))
    }
}

/// Element count of `shape`, or `None` when it does not fit `usize`. A shape
/// with a zero extent has none, however long the others are.
fn checked_elem_count(shape: &[usize]) -> Option<usize> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape
        .iter()
        .try_fold(1usize, |count, &extent| count.checked_mul(extent))
}

impl fmt::Debug for Layout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Layout {{ shape: {:?}, strides: {:?}, offset: {} }}",
            self.shape.as_slice(),
            self.strides.as_slice(),
            self.offset
        )
    }
}

impl fmt::Display for Layout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.shape.as_slice())
    }
}

// Convenient From implementations
impl From<Vec<usize>> for Layout {
    fn from(dims: Vec<usize>) -> Self {
        Layout::contiguous(&dims)
    }
}

impl From<&[usize]> for Layout {
    fn from(dims: &[usize]) -> Self {
        Layout::contiguous(dims)
    }
}

impl<const N: usize> From<[usize; N]> for Layout {
    fn from(dims: [usize; N]) -> Self {
        Layout::contiguous(&dims)
    }
}

impl From<usize> for Layout {
    fn from(dim: usize) -> Self {
        Layout::contiguous(&[dim])
    }
}

impl From<(usize,)> for Layout {
    fn from((d,): (usize,)) -> Self {
        Layout::contiguous(&[d])
    }
}

impl From<(usize, usize)> for Layout {
    fn from((d1, d2): (usize, usize)) -> Self {
        Layout::contiguous(&[d1, d2])
    }
}

impl From<(usize, usize, usize)> for Layout {
    fn from((d1, d2, d3): (usize, usize, usize)) -> Self {
        Layout::contiguous(&[d1, d2, d3])
    }
}

impl From<(usize, usize, usize, usize)> for Layout {
    fn from((d1, d2, d3, d4): (usize, usize, usize, usize)) -> Self {
        Layout::contiguous(&[d1, d2, d3, d4])
    }
}

impl From<(usize, usize, usize, usize, usize)> for Layout {
    fn from((d1, d2, d3, d4, d5): (usize, usize, usize, usize, usize)) -> Self {
        Layout::contiguous(&[d1, d2, d3, d4, d5])
    }
}

impl From<(usize, usize, usize, usize, usize, usize)> for Layout {
    fn from((d1, d2, d3, d4, d5, d6): (usize, usize, usize, usize, usize, usize)) -> Self {
        Layout::contiguous(&[d1, d2, d3, d4, d5, d6])
    }
}

// Note: broadcast_shape is implemented in crate::ops::arithmetic and is the canonical version.
// Use crate::ops::broadcast_shape for broadcasting logic.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_contiguous_layout() {
        let layout = Layout::contiguous(&[2, 3, 4]);
        assert_eq!(layout.shape(), &[2, 3, 4]);
        assert_eq!(layout.strides(), &[12, 4, 1]);
        assert_eq!(layout.elem_count(), 24);
        assert!(layout.is_contiguous());
    }

    #[test]
    fn test_contiguous_strides_edge_shapes() {
        assert_eq!(Layout::contiguous(&[]).strides(), &[] as &[isize]);
        assert_eq!(Layout::contiguous(&[5]).strides(), &[1]);
        assert_eq!(Layout::contiguous(&[2, 0, 3]).strides(), &[0, 3, 1]);
        assert_eq!(
            Layout::contiguous(&[2, 3, 1, 4, 5]).strides(),
            &[60, 20, 20, 5, 1]
        );
    }

    #[test]
    fn test_broadcast_to_layout() {
        let layout = Layout::new([3, 1], [1, 1], 7);
        let b = layout.broadcast_to(&[2, 3, 4]).expect("broadcastable");
        assert_eq!(b.shape(), &[2, 3, 4]);
        assert_eq!(b.strides(), &[0, 1, 0]);
        assert_eq!(b.offset(), 7);

        let same = Layout::contiguous(&[2, 3])
            .broadcast_to(&[2, 3])
            .expect("same shape");
        assert_eq!(same.strides(), &[3, 1]);

        assert!(Layout::contiguous(&[2, 3]).broadcast_to(&[2, 4]).is_none());
        assert!(Layout::contiguous(&[2, 3]).broadcast_to(&[3]).is_none());
    }

    #[test]
    fn test_scalar_layout() {
        let layout = Layout::scalar();
        assert!(layout.is_scalar());
        assert_eq!(layout.elem_count(), 1);
        assert!(layout.is_contiguous());
    }

    #[test]
    fn test_shape_and_strides_newtypes() {
        let mut shape = Shape::from([2, 3, 4]);
        assert_eq!(shape.len(), 3);
        assert_eq!(shape.ndim(), 3);
        assert!(!shape.is_empty());
        assert_eq!(shape.as_ref(), &[2, 3, 4]);
        shape.remove(1);
        assert_eq!(shape.as_slice(), &[2, 4]);

        let mut strides = Strides::from([12, 4, 1]);
        assert_eq!(strides.len(), 3);
        assert!(!strides.is_empty());
        assert_eq!(strides.as_ref(), &[12, 4, 1]);
        strides.reverse();
        assert_eq!(strides.as_slice(), &[1, 4, 12]);
    }

    #[test]
    fn test_transpose() {
        let layout = Layout::contiguous(&[2, 3, 4]);
        let transposed = layout.transpose(-1, -2).unwrap();
        assert_eq!(transposed.shape(), &[2, 4, 3]);
        assert_eq!(transposed.strides(), &[12, 1, 4]);
        assert!(!transposed.is_contiguous());
    }

    #[test]
    fn test_reshape() {
        let layout = Layout::contiguous(&[2, 3, 4]);
        let reshaped = layout.reshape(&[6, 4]).unwrap();
        assert_eq!(reshaped.shape(), &[6, 4]);
        assert!(reshaped.is_contiguous());
    }

    #[test]
    fn test_squeeze() {
        let layout = Layout::contiguous(&[1, 3, 1, 4]);
        let squeezed = layout.squeeze(None);
        assert_eq!(squeezed.shape(), &[3, 4]);
    }

    #[test]
    fn test_unsqueeze() {
        let layout = Layout::contiguous(&[3, 4]);
        let unsqueezed = layout.unsqueeze(0).unwrap();
        assert_eq!(unsqueezed.shape(), &[1, 3, 4]);
    }

    #[test]
    fn test_index() {
        let layout = Layout::contiguous(&[2, 3]);
        assert_eq!(layout.index(&[0, 0]), Some(0));
        assert_eq!(layout.index(&[0, 2]), Some(2));
        assert_eq!(layout.index(&[1, 0]), Some(3));
        assert_eq!(layout.index(&[1, 2]), Some(5));
        assert_eq!(layout.index(&[2, 0]), None);
    }

    #[test]
    fn test_permute() {
        let layout = Layout::contiguous(&[2, 3, 4]);

        let permuted = layout.permute(&[2, 0, 1]).unwrap();
        assert_eq!(permuted.shape(), &[4, 2, 3]);
        assert_eq!(permuted.strides(), &[1, 12, 4]);
        assert!(!permuted.is_contiguous());

        let identity = layout.permute(&[0, 1, 2]).unwrap();
        assert_eq!(identity.shape(), &[2, 3, 4]);
        assert!(identity.is_contiguous());

        assert!(layout.permute(&[0, 1]).is_none());
        assert!(layout.permute(&[0, 0, 1]).is_none());
        assert!(layout.permute(&[0, 1, 5]).is_none());
    }

    #[test]
    fn test_narrow() {
        let layout = Layout::contiguous(&[4, 5, 6]);

        let narrowed = layout.narrow(1, 1, 3).unwrap();
        assert_eq!(narrowed.shape(), &[4, 3, 6]);
        assert_eq!(narrowed.strides(), &[30, 6, 1]);
        assert_eq!(narrowed.offset(), 6);

        let narrowed2 = layout.narrow(0, 2, 2).unwrap();
        assert_eq!(narrowed2.shape(), &[2, 5, 6]);
        assert_eq!(narrowed2.offset(), 60);

        let narrowed3 = layout.narrow(2, 0, 3).unwrap();
        assert_eq!(narrowed3.shape(), &[4, 5, 3]);
        assert_eq!(narrowed3.offset(), 0);

        assert!(layout.narrow(3, 0, 1).is_none());
        assert!(layout.narrow(0, 5, 1).is_none());
        assert!(layout.narrow(0, 3, 3).is_none());
        assert!(layout.narrow(0, 0, 0).is_none());
    }

    #[test]
    fn test_flip() {
        let layout = Layout::contiguous(&[2, 3]);

        let flipped = layout.flip(-1).unwrap();
        assert_eq!(flipped.shape(), &[2, 3]);
        assert_eq!(flipped.strides(), &[3, -1]);
        assert_eq!(flipped.offset(), 2);

        let flipped2 = layout.flip(0).unwrap();
        assert_eq!(flipped2.shape(), &[2, 3]);
        assert_eq!(flipped2.strides(), &[-3, 1]);
        assert_eq!(flipped2.offset(), 3);

        let layout1d = Layout::contiguous(&[1, 5]);
        let flipped1 = layout1d.flip(0).unwrap();
        assert_eq!(flipped1.strides(), &[5, 1]);
        assert_eq!(flipped1.offset(), 0);

        assert!(layout.flip(5).is_none());
        assert!(layout.flip(-5).is_none());
    }

    #[test]
    fn test_flip_dims() {
        let layout = Layout::contiguous(&[2, 3, 4]);

        let flipped = layout.flip_dims(&[0, 2]).unwrap();
        assert_eq!(flipped.strides(), &[-12, 4, -1]);
        assert_eq!(flipped.offset(), 15);

        let flipped_empty = layout.flip_dims(&[]).unwrap();
        assert_eq!(flipped_empty.strides(), layout.strides());
        assert_eq!(flipped_empty.offset(), layout.offset());
    }

    #[test]
    fn test_flip_index() {
        let layout = Layout::contiguous(&[2, 3]);

        let flipped = layout.flip(-1).unwrap();
        assert_eq!(flipped.index(&[0, 0]), Some(2));
        assert_eq!(flipped.index(&[0, 1]), Some(1));
        assert_eq!(flipped.index(&[0, 2]), Some(0));
        assert_eq!(flipped.index(&[1, 0]), Some(5));
        assert_eq!(flipped.index(&[1, 2]), Some(3));
    }
}
