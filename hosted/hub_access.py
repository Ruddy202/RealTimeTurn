"""Check the privilege of runtime credentials without logging them."""

from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError


def verify_read_token(token, repo, kind):
    api = HfApi(endpoint="https://huggingface.co", token=token)
    access = api.whoami()["auth"]["accessToken"]
    fine = access.get("fineGrained", {})
    scoped = [row for row in fine.get("scoped", []) if row.get("permissions")]
    if access.get("role") != "fineGrained" or fine.get("global") or fine.get("canReadGatedRepos") or len(scoped) != 1:
        raise ValueError("Unexpected runtime credential scope")
    entry = scoped[0]
    entity = entry.get("entity", {})
    permissions = set(entry["permissions"])
    if (
        entity.get("name") != repo
        or entity.get("type") != kind
        or "repo.content.read" not in permissions
        or permissions - {"repo.content.read", "repo.access.read"}
    ):
        raise ValueError("Unexpected runtime repository permission")
    api.auth_check(repo, repo_type=kind)
    try:
        api.auth_check(repo, repo_type=kind, write=True)
    except HfHubHTTPError as error:
        if error.response.status_code not in (403, 404):
            raise
    else:
        raise ValueError("Runtime credential has write access")
