"""Kaggle runner for Maharashtra delimitation simulation and HF heartbeat."""

from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi
from kaggle_secrets import UserSecretsClient


HF_REPO_ID = "daarshnicsanjeev/mh-delimitation-checkpoints"
HEARTBEAT_LOCAL_PATH = Path("/kaggle/working/out/maharashtra_heartbeat.txt")
HEARTBEAT_REPO_PATH = "maharashtra/maharashtra_heartbeat.txt"


def main() -> None:
    """Write a UTC heartbeat file and upload it to Hugging Face."""
    user_secrets = UserSecretsClient()
    hf_token = user_secrets.get_secret("HF_TOKEN")

    HEARTBEAT_LOCAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    utc_now = datetime.now(timezone.utc).isoformat()
    HEARTBEAT_LOCAL_PATH.write_text(
        f"status=ready\nstate=maharashtra\ntimestamp_utc={utc_now}\n",
        encoding="utf-8",
    )

    api = HfApi(token=hf_token)
    api.upload_file(
        path_or_fileobj=str(HEARTBEAT_LOCAL_PATH),
        path_in_repo=HEARTBEAT_REPO_PATH,
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        commit_message=f"Update Maharashtra heartbeat ({utc_now})",
    )
    print(f"Uploaded heartbeat to {HF_REPO_ID}/{HEARTBEAT_REPO_PATH} at {utc_now}")


if __name__ == "__main__":
    main()
