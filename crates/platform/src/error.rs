use thiserror::Error;

#[derive(Debug, Error)]
pub enum PlatformError {
    #[error("failed to open camera: {0}")]
    CameraOpen(String),

    #[error("camera capture error: {0}")]
    CameraCapture(String),

    #[error("no camera devices found")]
    NoCamerasAvailable,

    #[error("failed to initialize OS input injector: {0}")]
    InputInit(String),

    #[error("failed to inject OS input event: {0}")]
    InputSend(String),

    #[error(
        "permission denied opening /dev/uinput. Run once to grant access:\n\
         echo 'KERNEL==\"uinput\", MODE=\"0660\", GROUP=\"input\", OPTIONS+=\"static_node=uinput\"' | sudo tee /etc/udev/rules.d/99-airbornesis-uinput.rules\n\
         sudo usermod -aG input \"$USER\"\n\
         sudo udevadm control --reload-rules && sudo udevadm trigger"
    )]
    UinputPermissionDenied,

    #[error("unsupported platform: {0}")]
    UnsupportedPlatform(String),

    #[error("platform I/O error: {0}")]
    Io(#[from] std::io::Error),
}
