//! Work that must not hold up the thread that asks for it: jobs run by two threads of ours, below the title's own in
//! priority, in the order they were given.
//!
//! The first user is the analysis of what a shader's code stores ([`crate::pipeline::Shader::footprint_ready`]): it
//! takes a fraction of a second for most programs and more than half a minute for a few (a recording thread that made
//! it on first use stood there for 33 s while the title's frame waited for its list, and the title's own hang watchdog,
//! which ends the process after 30 s without a heartbeat, did what it is for).

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};

/// Threads that run jobs: one slow job leaves the other to the rest.
const WORKERS: usize = 2;

type Job = Box<dyn FnOnce() + Send>;

static JOBS: OnceLock<Sender<Job>> = OnceLock::new();

/// Has `job` run on a thread of ours, soon; never waits for it. A panic in a job is its own (the thread goes on).
pub(crate) fn run(job: impl FnOnce() + Send + 'static) {
    let sender = JOBS.get_or_init(|| {
        let (sender, receiver) = channel::<Job>();
        let receiver = Arc::new(Mutex::new(receiver));
        for n in 0..WORKERS {
            let receiver = receiver.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("victory-background-{n}"))
                .spawn(move || work(&receiver));
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no thread for background jobs: they wait for one that was made");
            }
        }
        sender
    });
    // (The receivers live as long as the process: a send fails only if both workers could not be made, and then the
    // job is dropped, which is what a caller that did not wait for it has to expect.)
    let _ = sender.send(Box::new(job));
}

fn work(receiver: &Mutex<Receiver<Job>>) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        // SAFETY: this thread's own priority.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
    loop {
        // (The lock is held while this thread waits for a job: the other takes its turn when this one has one.)
        let job = receiver.lock().unwrap_or_else(|e| e.into_inner()).recv();
        let Ok(job) = job else { return };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).is_err() {
            tracing::warn!("a background job panicked");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Condvar;
    use std::sync::mpsc;
    use std::time::Duration;

    /// A job that stays until it is let go does not hold the caller, and a second job runs beside it (two workers); a
    /// panic in a job leaves the workers as they were.
    #[test]
    fn a_slow_job_does_not_hold_the_caller_and_does_not_hold_the_next_either() {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let (done, finished) = mpsc::channel();
        let slow = {
            let gate = gate.clone();
            let done = done.clone();
            move || {
                let mut open = gate.0.lock().unwrap();
                while !*open {
                    open = gate.1.wait(open).unwrap();
                }
                done.send("slow").unwrap();
            }
        };
        run(slow);
        // The caller is here: the job is not done, nor could it be before the gate opens.
        assert!(finished.try_recv().is_err());
        run(|| panic!("a job that fails"));
        let quick = done.clone();
        run(move || quick.send("quick").unwrap());
        assert_eq!(finished.recv_timeout(Duration::from_secs(30)), Ok("quick"));
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        assert_eq!(finished.recv_timeout(Duration::from_secs(30)), Ok("slow"));
        // Still alive after the panic.
        let last = done.clone();
        run(move || last.send("last").unwrap());
        assert_eq!(finished.recv_timeout(Duration::from_secs(30)), Ok("last"));
    }
}
