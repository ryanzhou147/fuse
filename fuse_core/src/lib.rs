//! Rust core of Fuse: physics Bomberman rules, bots and data collection, called from Python.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)] // index loops read clearer on grids

pub mod bots;
pub mod game;
#[cfg(feature = "python")]
pub mod python;
pub mod rules;
pub mod state;

#[cfg(test)]
mod tests;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn fuse_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(python::play, m)?)?;
    m.add_function(wrap_pyfunction!(python::replay, m)?)?;
    m.add_function(wrap_pyfunction!(python::bots, m)?)
}
