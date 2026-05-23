//! PyO3 bindings: `pip install eigenvec` → `from eigenvec import EigenVecIndex`.

use ::eigenvec::{EigenVecConfig, EigenVecIndex as RsIndex};
use ndarray::Array2;
use numpy::{PyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

#[pyclass(name = "EigenVecIndex")]
struct PyEigenVecIndex {
    inner: RsIndex,
}

#[pymethods]
impl PyEigenVecIndex {
    #[new]
    fn new(calibration: PyReadonlyArray2<f32>) -> PyResult<Self> {
        let view = calibration.as_array();
        let owned: Array2<f32> = view.to_owned();
        let dim = owned.ncols();
        let cfg = EigenVecConfig::default_for_dim(dim);
        let inner = RsIndex::build(&owned, cfg)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn add(&mut self, vectors: PyReadonlyArray2<f32>) -> PyResult<()> {
        let view = vectors.as_array();
        let owned: Array2<f32> = view.to_owned();
        self.inner
            .add(&owned)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    fn search<'py>(
        &self,
        py: Python<'py>,
        query: numpy::PyReadonlyArray1<f32>,
        k: usize,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<u64>>)> {
        let view = query.as_array();
        let owned = view.to_owned();
        let (scores, ids) = self.inner.search(&owned, k);
        Ok((
            PyArray1::from_vec_bound(py, scores),
            PyArray1::from_vec_bound(py, ids),
        ))
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

#[pymodule]
fn eigenvec(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEigenVecIndex>()?;
    m.add("__version__", ::eigenvec::VERSION)?;
    Ok(())
}
