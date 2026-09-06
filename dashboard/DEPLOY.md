# Hosting the dashboard remotely

## ⚠️ About Vercel — it is the wrong platform for this app

Vercel hosts **static front-ends and short-lived serverless/edge functions**
(Next.js-style). Streamlit is the opposite shape: a **long-running Python process**
that holds a **persistent WebSocket** to each browser. Vercel functions are
stateless and time-boxed (10–300 s) with no persistent socket, so there is **no
supported way to run a Streamlit server on Vercel.** The hacks that exist are
brittle and will not work reliably for a research dashboard. Don't use Vercel here.

If you specifically want Vercel, the only real option is to **rewrite the UI** as a
Next.js front-end calling a separate Python API — a different project, not worth it
for internal research results.

## ✅ Recommended: Streamlit Community Cloud (free, deploys from GitHub)

This is the closest match to "push to GitHub, view results remotely."

1. Push this repo to GitHub (see `../GITHUB_SETUP.md`).
2. Go to <https://share.streamlit.io> → sign in with GitHub → **New app**.
3. Pick the repo/branch, set **Main file path** = `dashboard/app.py`.
4. Under **Advanced settings**, Python ≥ 3.11 and point dependencies at
   `dashboard/requirements.txt`.
5. Deploy. You get a public `https://<app>.streamlit.app` URL.

### Public access and optional login

The `streamlit-cloud-deploy` branch starts without a custom login so a new Community
Cloud deployment works without additional secrets. To add the dashboard's simple
password gate and separate saved-file workspaces, put this in **Advanced settings
→ Secrets** (use a unique, long password for every user):

```toml
DASHBOARD_REQUIRE_AUTH = true

[dashboard_auth]
users = { analyst = "replace-with-a-long-random-password" }
```

If `DASHBOARD_REQUIRE_AUTH` is enabled but no users are configured, the app fails
closed and explains which secret is missing. Logged-in users get separate on-disk
workspaces for saved uploads, views, and interactive Plotly HTML/JSON exports.
Without authentication, all visitors use the shared `local` workspace. On Streamlit
Community Cloud that disk is ephemeral, so it can be cleared on a reboot or redeploy.
If saved work must survive those events, set `DASHBOARD_WORKSPACE_DIR` to a mounted
persistent volume on a host such as Render, Railway, Fly, or your VM. For a
production private app, prefer Streamlit's access controls or your organisation's
authenticated reverse proxy/SSO over this lightweight password gate.

Other one-command-from-GitHub hosts that run Streamlit natively (use any if you
want private/more RAM): **Hugging Face Spaces** (pick the *Streamlit* SDK),
**Render**, **Railway**, **Fly.io**.

### The data problem (read this — it affects every cloud host)

The datasets are **gitignored** (`hmc_data/` ≈ 700 MB, `curatedMetagenomicData_output/`
≈ 19 MB) and free tiers cap RAM at ~1 GB, so a cloud deploy has **no data** unless
you provide it. Pick one:

- **Ship a small sample (simplest).** Commit a reduced parquet (a few thousand rows
  + the prevalent taxa) into the repo and point the loaders at it. Best for a demo.
- **Download at startup from object storage.** Put the files in S3 / GCS / a
  Hugging Face dataset and fetch them in `dashboard/lib/io.py` on first load (cache
  with `@st.cache_data`). Use a secret for credentials via the host's secrets UI.
- **Local only.** If the data can't leave your machine, keep the dashboard local
  (`./dashboard/run_dashboard.sh`) and expose it temporarily with a tunnel:
  `ngrok http 8501` or `cloudflared tunnel --url http://localhost:8501`.

For the full 700 MB HMC table, prefer a pre-reduced parquet — loading the raw gzip
on a 1 GB instance is unreliable.

### Model overlays + Run control are local-only

The Alpha/Beta "Real vs models" tabs and the **Run control** page need `torch`, the
model package, and the `outputs/*/best_model.pt` checkpoints, and Run control
launches real training/eval subprocesses on the host. None of that belongs on a free
cloud tier (no GPU, ~1 GB RAM, ephemeral disk), and the features **hide themselves**
when torch/checkpoints are absent — so a cloud deploy degrades cleanly to Data +
trees + curves + (committed) eval plots. Use these features on a workstation/VM with
the project env and `outputs/` present.

## Containerised deploy (Render / Railway / Fly / any VM)

A `Dockerfile` is provided at the repo root:

```bash
docker build -t cmd_eda .
docker run -p 8501:8501 -v "$PWD/curatedMetagenomicData_output:/app/curatedMetagenomicData_output" \
                        -v "$PWD/hmc_data:/app/hmc_data" cmd_eda
```

The volume mounts supply the (gitignored) data at runtime.
