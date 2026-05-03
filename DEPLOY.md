# Deploying to Streamlit Cloud

The deployed app pulls `data/diamond.db` from a GitHub release at
startup — the DB is too big and changes too often to commit. This
file walks through the one-time setup.

## One-time setup

### 1. Authenticate `gh` locally

The snapshot uploader uses the GitHub CLI to create releases on the
repo. You only need to do this once on the machine that runs
`refresh.sh --offseason`.

```sh
gh auth login
```

Pick **GitHub.com**, **HTTPS**, **authenticate via web browser**.
Confirm with `gh auth status` — should show your account with
`repo` scope.

### 2. Publish the first DB snapshot

```sh
python scripts/snapshot_db.py
```

This:
- gzips `data/diamond.db` (~60 MB → ~20 MB)
- creates a GitHub release tagged `db-YYYY-MM-DD`
- uploads the gz as a release asset
- marks it as the `--latest` release

Verify at <https://github.com/yonibecker/diamond-projections/releases>.

### 3. Generate a fine-grained PAT for Streamlit Cloud

Streamlit Cloud needs a token to fetch the release from a private
repo:

1. Go to <https://github.com/settings/personal-access-tokens>
2. **Generate new token** → **Fine-grained**
3. Name: `streamlit-cloud-diamond-projections`
4. Expiration: 90 days (rotate then)
5. Repository access: **Only select repositories** → `diamond-projections`
6. Permissions: **Contents → Read-only**
7. Generate, copy the `github_pat_…` value

### 4. Create the Streamlit Cloud app

1. Go to <https://share.streamlit.io>
2. **New app** → **From existing repo**
3. Repository: `yonibecker/diamond-projections`
4. Branch: `main`
5. **Main file path:** `app.py`
6. **Python version:** 3.11 or 3.12
7. **Advanced settings → Secrets:** paste this with your token:

   ```toml
   GITHUB_TOKEN = "github_pat_xxx_paste_here"
   ```

8. Deploy

First boot will take 2-3 minutes (pip install) plus 30-60 seconds for
the DB download. Subsequent reloads are fast — the bootstrap
fast-paths if `data/diamond.db` already exists in the runner.

## Recurring (after each `--offseason` refresh)

```sh
./scripts/refresh.sh --offseason
python scripts/snapshot_db.py        # pushes a new db-YYYY-MM-DD release
```

The Streamlit Cloud app picks up the new snapshot the next time its
container restarts. To force-restart, use the **Manage app → Reboot**
button on share.streamlit.io.

## Local dev

The bootstrap is a no-op when `data/diamond.db` exists locally, so
`streamlit run app.py` keeps working as before. Only fresh clones
need the token.

If you want to test the bootstrap path locally:

```sh
mv data/diamond.db /tmp/diamond.db.bak
GITHUB_TOKEN=ghp_xxx PYTHONPATH=src streamlit run app.py
# verify it downloads and decompresses correctly
mv /tmp/diamond.db.bak data/diamond.db   # restore
```

## Troubleshooting

**App boots but shows "Could not bootstrap the database"**

- Token missing or wrong scope — double-check **Contents: Read** on
  the fine-grained PAT.
- No `db-*` release exists — run `python scripts/snapshot_db.py`
  locally and verify on the Releases page.

**Token expired**

- Fine-grained PATs default to 90-day expiry. Rotate via the same
  flow in step 3 and update the Streamlit Cloud secret.

**Refresh stamp warning shows in deployed app's sidebar**

- That's expected — `data/refresh_stamp.txt` is gitignored too. The
  warning fires on a fresh runner. Bundle the stamp into the snapshot
  if surfacing it matters; otherwise ignore.
