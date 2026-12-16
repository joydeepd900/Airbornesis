use std::path::Path;

use airbornesis_core::{ComputeConfig, ComputeProvider};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::value::{TensorElementType, ValueType};

use crate::error::VisionError;

#[derive(Clone, Copy)]
pub(crate) enum ModelSource<'a> {
    File(&'a Path),
    Memory(&'a [u8]),
}

fn commit_model(mut builder: SessionBuilder, source: ModelSource<'_>) -> ort::Result<Session> {
    match source {
        ModelSource::File(path) => builder.commit_from_file(path),
        ModelSource::Memory(bytes) => builder.commit_from_memory(bytes),
    }
}

pub(crate) fn build_session_with_ep(
    env: &Environment,
    source: ModelSource<'_>,
    config: &ComputeConfig,
) -> Result<(Session, String), VisionError> {
    let intra_threads = config.intra_threads.clamp(1, 16);

    if let Some((ep_name, session)) = try_accelerated_session(env, source, config, intra_threads) {
        return Ok((session, ep_name));
    }

    let cpu_builder = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(intra_threads)?;
    let cpu_session = commit_model(cpu_builder, source)?;

    let label = match config.provider {
        ComputeProvider::Cpu => "CPU".to_string(),
        other => format!("CPU (fallback from {other:?})"),
    };
    Ok((cpu_session, label))
}

fn try_accelerated_session(
    env: &Environment,
    source: ModelSource<'_>,
    config: &ComputeConfig,
    intra_threads: usize,
) -> Option<(String, Session)> {
    #[cfg(not(any(target_os = "windows", feature = "cuda", feature = "openvino")))]
    let _ = (env, source, intra_threads);

    match config.provider {
        ComputeProvider::Cpu => None,
        ComputeProvider::DirectMl => {
            #[cfg(target_os = "windows")]
            {
                use ort::ep::{DirectML, ExecutionProvider};
                if DirectML::is_available().unwrap_or(false)
                    && let Ok(builder) = Session::builder(env)
                    && let Ok(builder) =
                        builder.with_optimization_level(GraphOptimizationLevel::Level3)
                    && let Ok(builder) = builder.with_intra_threads(intra_threads)
                    && let Ok(builder) =
                        builder.with_execution_providers([DirectML::default().build()])
                    && let Ok(session) = commit_model(builder, source)
                {
                    return Some(("DirectML".to_string(), session));
                }
            }
            None
        }
        ComputeProvider::Cuda => {
            #[cfg(feature = "cuda")]
            {
                use ort::ep::{CUDA, ExecutionProvider};
                if CUDA::is_available().unwrap_or(false)
                    && let Ok(builder) = Session::builder(env)
                    && let Ok(builder) =
                        builder.with_optimization_level(GraphOptimizationLevel::Level3)
                    && let Ok(builder) = builder.with_intra_threads(intra_threads)
                    && let Ok(builder) = builder.with_execution_providers([CUDA::default().build()])
                    && let Ok(session) = commit_model(builder, source)
                {
                    return Some(("CUDA".to_string(), session));
                }
            }
            None
        }
        ComputeProvider::OpenVino => {
            #[cfg(feature = "openvino")]
            {
                use ort::ep::{ExecutionProvider, OpenVINO};
                if OpenVINO::is_available().unwrap_or(false)
                    && let Ok(builder) = Session::builder(env)
                    && let Ok(builder) =
                        builder.with_optimization_level(GraphOptimizationLevel::Level3)
                    && let Ok(builder) = builder.with_intra_threads(intra_threads)
                    && let Ok(builder) =
                        builder.with_execution_providers([OpenVINO::default().build()])
                    && let Ok(session) = commit_model(builder, source)
                {
                    return Some(("OpenVINO".to_string(), session));
                }
            }
            None
        }
    }
}

pub(crate) fn validate_nhwc_f32_input(
    session: &Session,
    model_name: &'static str,
    expected_hw: i64,
) -> Result<(), VisionError> {
    let inputs = session.inputs();
    let Some(first) = inputs.first() else {
        return Err(VisionError::InvalidModelIo {
            model: model_name,
            details: "model has zero input tensors".to_string(),
        });
    };

    match first.dtype() {
        ValueType::Tensor { ty, shape, .. } => {
            if *ty != TensorElementType::Float32 {
                return Err(VisionError::InvalidModelIo {
                    model: model_name,
                    details: format!("expected Float32 input tensor, got {ty:?}"),
                });
            }
            let dims: &[i64] = shape;
            let valid_dims = dims.len() == 4
                && (dims[0] == -1 || dims[0] == 1)
                && (dims[1] == -1 || dims[1] == expected_hw)
                && (dims[2] == -1 || dims[2] == expected_hw)
                && dims[3] == 3;
            if !valid_dims {
                return Err(VisionError::InvalidModelIo {
                    model: model_name,
                    details: format!(
                        "expected NHWC shape [1|?, {expected_hw}, {expected_hw}, 3], got {dims:?}"
                    ),
                });
            }
            Ok(())
        }
        other => Err(VisionError::InvalidModelIo {
            model: model_name,
            details: format!("expected Tensor input, got {other:?}"),
        }),
    }
}

/// Returns which compute providers are compiled/available at runtime on this platform.
#[must_use]
pub fn available_providers() -> Vec<ComputeProvider> {
    #[cfg_attr(
        not(any(target_os = "windows", feature = "cuda", feature = "openvino")),
        allow(unused_mut)
    )]
    let mut providers = vec![ComputeProvider::Cpu];
    #[cfg(target_os = "windows")]
    {
        use ort::ep::{DirectML, ExecutionProvider};
        if DirectML::is_available().unwrap_or(false) {
            providers.push(ComputeProvider::DirectMl);
        }
    }
    #[cfg(feature = "cuda")]
    {
        use ort::ep::{CUDA, ExecutionProvider};
        if CUDA::is_available().unwrap_or(false) {
            providers.push(ComputeProvider::Cuda);
        }
    }
    #[cfg(feature = "openvino")]
    {
        use ort::ep::{ExecutionProvider, OpenVINO};
        if OpenVINO::is_available().unwrap_or(false) {
            providers.push(ComputeProvider::OpenVino);
        }
    }
    providers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn available_providers_always_includes_cpu() {
        let providers = available_providers();
        assert!(providers.contains(&ComputeProvider::Cpu));
    }
}
