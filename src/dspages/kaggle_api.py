"""The Kaggle API client, authenticated (one place for every tool that pushes datasets or kernels).

The client's uploads (requests PUT) have no timeout: a connection that stalls after the last byte hangs the push for ever. Every request gets
a timeout here; a timed-out upload is resumed by the client."""

import json
import shutil
import tempfile
from pathlib import Path

TIMEOUT = (30, 120)  # connect, read; the client retries an upload 10 times, so this is multiplied


def api():
    import requests
    from kaggle.api.kaggle_api_extended import KaggleApi

    if not getattr(requests.Session.request, "_timeout_set", False):
        send = requests.Session.request

        def request(self, *a, **kw):
            kw.setdefault("timeout", TIMEOUT)
            return send(self, *a, **kw)

        request._timeout_set = True
        requests.Session.request = request
    k = KaggleApi()
    k.authenticate()
    return k


USER = "pavel9860"


def dataset_dir(root, name, user=USER):
    """An empty staging folder for the private dataset `user/name`, with its metadata."""
    d = Path(root) / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "dataset-metadata.json").write_text(json.dumps({"title": name, "id": f"{user}/{name}", "licenses": [{"name": "CC0-1.0"}]}))
    return d


def publish(d, note, mode="skip"):
    """A new version of the dataset of the folder, or the dataset itself when it does not exist yet; mode "zip" keeps subfolders."""
    k = api()
    try:
        print(k.dataset_create_version(str(d), note, quiet=True, dir_mode=mode), flush=True)
    except Exception:
        print(k.dataset_create_new(str(d), public=False, quiet=True, dir_mode=mode), flush=True)


def kernel_output(ref):
    """The output of the kernel `user/name` in a new temporary folder."""
    tmp = Path(tempfile.mkdtemp())
    api().kernels_output(ref, path=str(tmp), force=True, quiet=True)
    return tmp


def kernel_status(ref):
    return str(api().kernels_status(ref).status)


DONE = ("complete", "error", "cancel")


def kernel_states(refs):
    """{ref: lower-case state} of kernels; a kernel that was never pushed is left out."""
    k, out = api(), {}
    for r in refs:
        try:
            out[r] = str(k.kernels_status(r).status).lower()
        except Exception:
            pass
    return out


def wait_kernels(refs, poll=60, hours=10):
    """Waits until every kernel is complete, failed or cancelled; -> the states. Stops the run after `hours`."""
    import time

    t0 = time.time()
    while True:
        st = kernel_states(refs)
        print(f"[{int((time.time() - t0) / 60)} min]", st, flush=True)
        if all(any(d in s for d in DONE) for s in st.values()):
            return st
        if time.time() - t0 > hours * 3600:
            raise SystemExit("time limit")
        time.sleep(poll)


def download_output(ref, out):
    """The output of a kernel into `out` with the CLI (the API download once returned an empty file)."""
    import subprocess
    import sys

    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "output", ref, "-p", str(out)], check=False, timeout=3600)
