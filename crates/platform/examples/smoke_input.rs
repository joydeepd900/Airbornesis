use std::process::ExitCode;
use std::thread;
use std::time::Duration;

use airbornesis_platform::create_input_injector;

fn main() -> ExitCode {
    let mut injector = match create_input_injector() {
        Ok(inj) => inj,
        Err(err) => {
            eprintln!("Input injector init failed: {err}");
            return ExitCode::from(1);
        }
    };

    println!("Drawing a gentle 50 px square and scrolling slightly...");
    let steps = [(5, 0), (0, 5), (-5, 0), (0, -5)];
    for &(dx, dy) in &steps {
        for _ in 0..10 {
            if let Err(err) = injector.move_relative(dx, dy) {
                eprintln!("move_relative failed: {err}");
                injector.release_all();
                return ExitCode::from(1);
            }
            thread::sleep(Duration::from_millis(16));
        }
    }

    if let Err(err) = injector.scroll(0, -60) {
        eprintln!("scroll failed: {err}");
    }
    injector.release_all();
    println!("Done.");
    ExitCode::SUCCESS
}
