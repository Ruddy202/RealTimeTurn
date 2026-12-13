"""Install and verify the three frozen demo artifacts before model loading."""

import hashlib
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
from time import monotonic
import urllib.parse
import urllib.request
from rtt.integrity import FROZEN_DEMO_ARTIFACTS

ARCHIVE_SHA256 = "00a8f008e705e56564efc86cc3fa6f3b1372d43a919e44d3141ff67269d72ad5"
ARCHIVE_BYTES = 84_439_501
HUB_ENDPOINT = "https://huggingface.co"
HUB_MODEL_REPO = "Ruddy/RealTimeTurn-Weights"
MEMBERS = FROZEN_DEMO_ARTIFACTS


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_url(url, hosts):
    parsed = urllib.parse.urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in hosts
        or parsed.port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("Unapproved artifact endpoint")


class RestrictedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, hosts):
        self.hosts = hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl, self.hosts)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            # Authorization is only sent on the initial request.
            redirected.remove_header("Authorization")
        return redirected


def copy_archive(target):
    local = os.environ.get("RTT_WEIGHTS_ARCHIVE")
    url = os.environ.get("RTT_WEIGHTS_URL")
    if bool(local) == bool(url):
        raise ValueError("Configure exactly one frozen archive source")
    if local:
        source = Path(local).open("rb")
    else:
        hosts = set(os.environ.get("RTT_WEIGHTS_HOSTS", "zenodo.org").split(","))
        check_url(url, hosts)
        request = urllib.request.Request(url)
        token = os.environ.get("RTT_WEIGHTS_TOKEN")
        if token:
            request.add_unredirected_header("Authorization", f"Bearer {token}")
        opener = urllib.request.build_opener(RestrictedRedirect(hosts))
        source = opener.open(request, timeout=15)
    with source, target.open("wb") as output:
        remaining = ARCHIVE_BYTES + 1
        deadline = monotonic() + 150
        read = getattr(source, "read1", source.read)
        while remaining:
            if monotonic() > deadline:
                raise ValueError("Frozen archive download timed out")
            block = read(min(remaining, 1 << 20))
            if not block:
                break
            remaining -= len(block)
            output.write(block)
    if target.stat().st_size != ARCHIVE_BYTES or sha256(target) != ARCHIVE_SHA256:
        raise ValueError("Frozen archive checksum mismatch")


class HubWeightsError(RuntimeError):
    """Startup diagnostic with no credential values or remote response text."""


def install_hub(directory):
    revision = os.environ.get("RTT_WEIGHTS_REVISION", "")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise HubWeightsError("RTT_WEIGHTS_REVISION must be the full model commit SHA.")
    token = os.environ.get("RTT_HF_WEIGHTS_TOKEN", "")
    if not token:
        raise HubWeightsError("Set the RTT_HF_WEIGHTS_TOKEN Space secret.")

    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError

    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staging = Path(temp)
        for name, (size, digest) in MEMBERS.items():
            try:
                source = hf_hub_download(
                    repo_id=HUB_MODEL_REPO,
                    repo_type="model",
                    filename=name,
                    revision=revision,
                    token=token,
                    endpoint=HUB_ENDPOINT,
                    cache_dir=staging / "hub-cache",
                )
            except HfHubHTTPError as error:
                raise HubWeightsError(f"Model artifact download failed (HTTP {error.response.status_code}).") from None
            except Exception:
                raise HubWeightsError("Model artifact download failed.") from None
            target = staging / name
            shutil.copyfile(source, target)
            target.chmod(0o600)
            if target.stat().st_size != size or sha256(target) != digest:
                raise HubWeightsError(f"Frozen artifact failed checksum verification: {name}.")
        for name in MEMBERS:
            (staging / name).replace(directory / name)


def install_archive(directory):
    with tempfile.TemporaryDirectory(dir=directory) as staging:
        archive = Path(staging) / "archive"
        copy_archive(archive)
        found = set()
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                if member.name not in MEMBERS:
                    continue
                size, checksum = MEMBERS[member.name]
                if not member.isreg() or member.name in found or member.size != size:
                    raise ValueError("Invalid frozen checkpoint member")
                target = directory / member.name
                with tar.extractfile(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                target.chmod(0o600)
                if sha256(target) != checksum:
                    raise ValueError("Frozen checkpoint checksum mismatch")
                found.add(member.name)
        if found != MEMBERS.keys():
            raise ValueError("Required frozen checkpoint missing")


def install_files(directory):
    """Copy bundled local artifacts into private staging and verify each one."""
    source_dir = Path(os.environ["RTT_WEIGHTS_FILES"])
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staging = Path(temp)
        for name, (size, checksum) in MEMBERS.items():
            source = source_dir / name
            target = staging / name
            shutil.copyfile(source, target)
            target.chmod(0o600)
            if target.stat().st_size != size or sha256(target) != checksum:
                raise ValueError(f"Frozen checkpoint checksum mismatch: {name}")
        for name in MEMBERS:
            (staging / name).replace(directory / name)


def install(directory):
    """Install into a process-private temporary directory before any model import."""
    if os.environ.get("RTT_WEIGHTS_FILES"):
        install_files(directory)
        return
    hub_configured = os.environ.get("RTT_WEIGHTS_REVISION") or os.environ.get("RTT_HF_WEIGHTS_TOKEN")
    archive_configured = os.environ.get("RTT_WEIGHTS_ARCHIVE") or os.environ.get("RTT_WEIGHTS_URL")
    if hub_configured or not archive_configured:
        install_hub(directory)
    else:
        install_archive(directory)
