// SPDX-License-Identifier: MIT
use super::{Scheduler, lock, progress, until_cancelled};
use enzimos_ai_ipc::{ErrorName, Failure, Frame, Job, Message, Phase, chat_body};
use std::os::fd::OwnedFd;
use std::time::Duration;
use tokio::net::unix::pipe::Sender;
use tokio::sync::{mpsc, watch};

impl Scheduler {
    pub(super) async fn complete_chat(
        &self,
        job: Job,
        fds: Vec<OwnedFd>,
        cancel: &mut watch::Receiver<bool>,
        out: &mpsc::UnboundedSender<Frame>,
    ) -> Result<(), Failure> {
        let invalid = || {
            Failure::new(
                ErrorName::InvalidInput,
                "expected chat data and an output pipe",
            )
        };
        let [body] = job.texts.as_slice() else {
            return Err(invalid());
        };
        let [fd] = <[OwnedFd; 1]>::try_from(fds).map_err(|_| invalid())?;
        if job.input.is_some() {
            return Err(invalid());
        }
        let body = chat_body(body)?;
        let output = Sender::from_owned_fd(fd).map_err(|_| invalid())?;
        let supervisor = lock(&self.writing_tools)
            .upgrade()
            .ok_or_else(|| Failure::new(ErrorName::NotInstalled, "no local chat model"))?;
        let id = job.id;
        let timeout = Duration::from_millis(u64::from(job.timeout_ms))
            .clamp(Duration::from_secs(1), Duration::from_secs(120));
        progress(out, id, Phase::Queued);
        let runtime = self
            .service_runtime("text")
            .unwrap_or_else(|| "auto".into());
        let choice = body.get("tools").is_none().then_some(runtime.as_str());
        let chat = supervisor.generate_app_text(
            self,
            job.capability,
            body,
            out,
            id,
            choice,
            |path, body| crate::supervisor::app_chat::stream(path, body, output),
        );
        let ((), model) = tokio::select! {
            biased;
            () = until_cancelled(cancel) => return Err(Failure::new(ErrorName::Cancelled, "cancelled")),
            () = tokio::time::sleep(timeout) => return Err(Failure::internal("timeout")),
            result = chat => result?,
        };
        let result =
            serde_json::Map::from_iter([("model".into(), serde_json::Value::String(model))]);
        let _ = out.send(Frame::new(Message::Done { id, result }));
        Ok(())
    }
}
