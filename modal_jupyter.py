import secrets
import subprocess
import time

import modal

GPU = "H100"
HOURS = 4
VOLUME_NAME = "pretrain-tiny"
MOUNT = f"/mnt/{VOLUME_NAME}"

volume = modal.Volume.from_name(VOLUME_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_pyproject("pyproject.toml")
    .pip_install("jupyterlab", "matplotlib")
    .add_local_python_source("llm_from_scratch")
    .add_local_dir("out", "/root/out")
)

app = modal.App(f"{VOLUME_NAME}-jupyter")


@app.function(image=image, gpu=GPU, volumes={MOUNT: volume}, timeout=HOURS * 3600)
def jupyter(token: str):
    with modal.forward(8888) as tunnel:
        server = subprocess.Popen([
            "jupyter", "lab", "--no-browser", "--allow-root", "--ip=0.0.0.0", "--port=8888",
            f"--ServerApp.token={token}", "--ServerApp.allow_origin=*",
            f"--ServerApp.root_dir={MOUNT}",
        ])
        print(f"\nJupyter is ready on a {GPU}:\n  {tunnel.url}/?token={token}\n")
        try:
            while server.poll() is None:
                time.sleep(10)
        finally:
            volume.commit()
            server.terminate()


@app.local_entrypoint()
def main():
    jupyter.remote(secrets.token_urlsafe(16))
