//! Domain documents and generic file helpers shared by the pipeline, the
//! execution runner and project storage.

mod io;
mod model;

pub(crate) use self::io::{
    export_partial_path, hash_file, read_json, write_json, write_json_with_temporary,
};
pub use self::model::{Diarization, Hypothesis, Turn, WordSpan};
pub(crate) use self::model::{validate_diarization, validate_hypothesis};
