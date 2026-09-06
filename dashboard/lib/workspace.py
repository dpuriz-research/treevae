"""Small, filesystem-backed workspaces for dashboard uploads and saved views.

When authentication is enabled, the dashboard uses the authenticated username
as the workspace owner. Without it, the dashboard stores everything under the
``local`` workspace. This keeps custom cohorts and Plotly snapshots out of the
shared project data and can give each configured user an isolated area.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from .paths import ROOT

_OWNER_KEY = "_dashboard_workspace_owner"
_AUTH_KEY = "_dashboard_authenticated_user"
_CONTEXT_KEY = "_dashboard_workspace_context"
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _safe(value: str, fallback: str) -> str:
    value = _SAFE.sub("_", str(value).strip()).strip("._")
    return value or fallback


def _secret(name: str, default: Any = None) -> Any:
    """Read a Streamlit secret without making local development depend on it."""
    try:
        return st.secrets.get(name, default)
    except Exception:  # no secrets.toml is the normal local case
        return default


def _credentials() -> dict[str, str]:
    """Configured simple username/password pairs.

    Preferred Streamlit secrets format::

        [dashboard_auth]
        users = { alice = "long-random-password", bob = "another-password" }

    ``DASHBOARD_AUTH_USERS`` accepts the equivalent JSON mapping for hosts that
    expose secrets as environment variables.  The single-user
    ``DASHBOARD_AUTH_USERNAME`` / ``DASHBOARD_AUTH_PASSWORD`` pair is useful
    for a very small private deployment.
    """
    users: Any = None
    section = _secret("dashboard_auth", {})
    if hasattr(section, "get"):
        users = section.get("users")
    users = users or _secret("DASHBOARD_AUTH_USERS") or os.environ.get(
        "DASHBOARD_AUTH_USERS")
    if isinstance(users, str):
        try:
            users = json.loads(users)
        except json.JSONDecodeError:
            users = None
    if isinstance(users, dict):
        return {str(user): str(password) for user, password in users.items()
                if str(user).strip() and password is not None}

    username = (_secret("DASHBOARD_AUTH_USERNAME")
                or os.environ.get("DASHBOARD_AUTH_USERNAME"))
    password = (_secret("DASHBOARD_AUTH_PASSWORD")
                or os.environ.get("DASHBOARD_AUTH_PASSWORD"))
    if username and password:
        return {str(username): str(password)}
    return {}


def require_auth(public_default: bool) -> str:
    """Optionally gate a deployment and return the current workspace owner.

    Authentication is intentionally simple (a server-side password gate), not
    a substitute for SSO. If authentication is enabled without configured
    credentials, fail closed rather than accidentally becoming open.
    """
    required = _flag("DASHBOARD_REQUIRE_AUTH", public_default)
    if not required:
        st.session_state.setdefault(_OWNER_KEY, "local")
        return str(st.session_state[_OWNER_KEY])

    users = _credentials()
    if not users:
        st.error("This dashboard is locked: configure dashboard_auth.users in "
                 "Streamlit secrets before allowing public access.")
        st.code('[dashboard_auth]\nusers = { analyst = "choose-a-long-password" }',
                language="toml")
        st.stop()

    current = st.session_state.get(_AUTH_KEY)
    if current in users:
        st.session_state[_OWNER_KEY] = _safe(str(current), "user")
        return str(st.session_state[_OWNER_KEY])

    st.title("cmd_eda")
    st.caption("Sign in to access your private dashboard workspace.")
    with st.form("dashboard_login", clear_on_submit=False):
        username = st.text_input("Username", autocomplete="username")
        password = st.text_input("Password", type="password",
                                 autocomplete="current-password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        expected = users.get(username)
        if expected is not None and hmac.compare_digest(password, expected):
            st.session_state[_AUTH_KEY] = username
            st.session_state[_OWNER_KEY] = _safe(username, "user")
            st.rerun()
        st.error("Invalid username or password.")
    st.stop()


def render_account_controls(auth_required: bool) -> None:
    """Show the active workspace and, for public mode, a logout control."""
    owner = str(st.session_state.get(_OWNER_KEY, "local"))
    with st.sidebar:
        st.caption(f"Workspace: **{owner}**" if auth_required
                   else "Workspace: **local disk**")
        if auth_required and st.button("Sign out", key="dashboard_sign_out"):
            st.session_state.pop(_AUTH_KEY, None)
            st.session_state.pop(_OWNER_KEY, None)
            st.rerun()


def storage_root() -> Path:
    configured = os.environ.get("DASHBOARD_WORKSPACE_DIR")
    return Path(configured).expanduser() if configured else ROOT / ".dashboard_workspace"


def _owner_root() -> Path:
    owner = _safe(str(st.session_state.get(_OWNER_KEY, "local")), "local")
    root = storage_root() / owner
    root.mkdir(parents=True, exist_ok=True)
    return root


def history_dir() -> Path:
    """Account/local-disk location for C2ST and MMD run histories."""
    path = _owner_root() / "history"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _cohort_dir(source: str, cohort_id: str) -> Path:
    return _owner_root() / "cohorts" / _safe(source, "source") / _safe(cohort_id, "cohort")


def _read_manifest(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def list_cohorts(source: str) -> list[dict]:
    base = _owner_root() / "cohorts" / _safe(source, "source")
    if not base.exists():
        return []
    rows = []
    for child in base.iterdir():
        manifest = _read_manifest(child / "manifest.json") if child.is_dir() else None
        if manifest and manifest.get("id") and (child / "props.parquet").exists():
            rows.append(manifest)
    return sorted(rows, key=lambda row: row.get("saved_at", ""), reverse=True)


def save_cohort(source: str, label: str, props: pd.DataFrame,
                meta: pd.DataFrame, kind: str = "comparison") -> dict:
    """Persist an already-normalised uploaded cohort, atomically where possible."""
    if props.empty:
        raise ValueError("Cannot save an empty uploaded cohort.")
    source = _safe(source, "source")
    cohort_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    target = _cohort_dir(source, cohort_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{cohort_id}.tmp"
    tmp.mkdir(parents=True, exist_ok=False)
    try:
        props.to_parquet(tmp / "props.parquet")
        meta.reindex(props.index).to_parquet(tmp / "meta.parquet")
        manifest = {
            "id": cohort_id,
            "label": str(label).strip() or "uploaded cohort",
            "kind": "generated" if kind == "generated" else "comparison",
            "source": source,
            "rows": int(len(props)),
            "taxa": int(props.shape[1]),
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2))
        os.replace(tmp, target)
        return manifest
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def load_cohort(source: str, cohort_id: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    path = _cohort_dir(source, cohort_id)
    manifest = _read_manifest(path / "manifest.json")
    if not manifest:
        raise FileNotFoundError("Saved cohort was not found.")
    props = pd.read_parquet(path / "props.parquet")
    meta_path = path / "meta.parquet"
    meta = pd.read_parquet(meta_path) if meta_path.exists() else pd.DataFrame(index=props.index)
    return props, meta.reindex(props.index), manifest


def delete_cohort(source: str, cohort_id: str) -> None:
    """Remove one user-selected cohort; path components are sanitised above."""
    path = _cohort_dir(source, cohort_id)
    if path.exists():
        shutil.rmtree(path)


def cohort_picker(source: str, key: str) -> tuple[pd.DataFrame, pd.DataFrame, dict] | None:
    """Offer account/local-disk cohorts as an alternative to a fresh upload."""
    rows = list_cohorts(source)
    if not rows:
        return None
    labels = {f"{row['label']} · {row.get('kind', 'comparison')} "
              f"· {row['rows']:,} samples · {row['saved_at']} "
              f"· {row['id'][-8:]}": row
              for row in rows}
    pending = st.session_state.pop("_dashboard_pending_cohort", None)
    if (isinstance(pending, dict) and pending.get("source") == source
            and pending.get("id")):
        for display, row in labels.items():
            if row["id"] == pending["id"]:
                st.session_state[f"{key}_saved_cohort"] = display
                break
    selected = st.selectbox("Saved uploaded cohort", ["(none)"] + list(labels),
                            key=f"{key}_saved_cohort")
    if selected == "(none)":
        return None
    row = labels[selected]
    c1, c2 = st.columns([3, 1])
    c1.caption("Loaded from this workspace; it is appended to the selected cMD/HMC cohort.")
    if c2.button("Delete", key=f"{key}_delete_saved_cohort"):
        delete_cohort(source, row["id"])
        st.rerun()
    try:
        return load_cohort(source, row["id"])
    except Exception as exc:  # pragma: no cover - corrupt/manual file edits
        st.error(f"Could not load saved cohort: {exc}")
        return None


def set_context(source: str, options: dict, cohort: dict | None = None) -> None:
    """Register the active dataset so plot/view saves include reproducible context."""
    st.session_state[_CONTEXT_KEY] = {
        "source": source,
        "options": _json_value(options),
        "cohort_id": cohort.get("id") if cohort else None,
        "cohort_label": cohort.get("label") if cohort else None,
    }


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        vals = [_json_value(item) for item in value]
        return vals if all(item is not _UNSERIALISABLE for item in vals) else _UNSERIALISABLE
    if isinstance(value, dict):
        out = {str(k): _json_value(v) for k, v in value.items()}
        return out if all(v is not _UNSERIALISABLE for v in out.values()) else _UNSERIALISABLE
    return _UNSERIALISABLE


_UNSERIALISABLE = object()


def snapshot_state() -> dict[str, Any]:
    """Keep simple widget values only; uploaded file handles and auth never persist."""
    out: dict[str, Any] = {}
    for key, value in st.session_state.items():
        if key.startswith("_") or key.startswith("dashboard_") or "auth" in key.lower():
            continue
        encoded = _json_value(value)
        if encoded is not _UNSERIALISABLE:
            out[key] = encoded
    return out


def _views_dir() -> Path:
    path = _owner_root() / "views"
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_views() -> list[dict]:
    rows = []
    for path in _views_dir().glob("*.json"):
        row = _read_manifest(path)
        if row and row.get("id"):
            rows.append(row)
    return sorted(rows, key=lambda row: row.get("saved_at", ""), reverse=True)


def save_view(name: str, page: str) -> dict:
    view_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    row = {
        "id": view_id,
        "name": str(name).strip() or page,
        "page": page,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "context": st.session_state.get(_CONTEXT_KEY, {}),
        "state": snapshot_state(),
    }
    (_views_dir() / f"{view_id}.json").write_text(json.dumps(row, indent=2))
    return row


def delete_view(view_id: str) -> None:
    path = _views_dir() / f"{_safe(view_id, 'missing')}.json"
    if path.exists():
        path.unlink()


def render_view_loader() -> None:
    """Sidebar controls placed before normal widgets so a restore can set state."""
    rows = list_views()
    with st.sidebar.expander("Saved views", expanded=False):
        if not rows:
            st.caption("Save a view from any data page to find it here.")
            return
        labels = {f"{row['name']} · {row['page']} · {row['saved_at']}": row for row in rows}
        selected = st.selectbox("Open saved view", list(labels), key="workspace_view_picker")
        c1, c2 = st.columns(2)
        if c1.button("Open", key="workspace_view_open"):
            row = labels[selected]
            for key, value in row.get("state", {}).items():
                st.session_state[key] = value
            context = row.get("context", {})
            if context.get("cohort_id"):
                st.session_state["_dashboard_pending_cohort"] = {
                    "source": context.get("source"),
                    "id": context["cohort_id"],
                }
            page = row.get("page", "Data")
            # Saved views created before the concise section name are still valid.
            st.session_state["dashboard_section"] = (
                "Data" if page == "Data EDA" else page)
            st.rerun()
        if c2.button("Delete", key="workspace_view_delete"):
            delete_view(labels[selected]["id"])
            st.rerun()


def render_view_save(page: str) -> None:
    """Persist the current widget configuration as an account/local-disk view.

    Renders on EVERY page. It used to return early when no dataset context was
    registered, and since ``set_context`` is only called from the Data page's
    ``dataset_controls``, the control silently vanished everywhere else -- you
    could save plots off the Latent page but not the view itself, with no
    indication why. The dataset context is genuinely optional: a view is a
    snapshot of widget state, which is worth saving on a model page too. When a
    context IS present it is stored alongside so the cohort can be re-selected
    on restore; when it is not, we say so rather than disappearing.
    """
    context = st.session_state.get(_CONTEXT_KEY)
    with st.sidebar.expander("Save current view", expanded=False):
        name = st.text_input("View name", value=page, key="workspace_view_name")
        if context:
            label = context.get("cohort_label") or context.get("source") or "active dataset"
            st.caption(f"Saves this page's controls and filters, plus the "
                       f"dataset context (**{label}**) so it can be reopened.")
        else:
            st.caption("Saves this page's controls and filters. No dataset context "
                       "is registered — visit **Data** first if you also want the "
                       "cohort selection restored with this view.")
        if st.button("Save view", key="workspace_view_save"):
            row = save_view(name, page)
            st.success(f"Saved {row['name']} to this workspace.")


def save_plot(figure, page: str) -> dict:
    """Write an interactive Plotly HTML file plus its JSON specification."""
    context = st.session_state.get(_CONTEXT_KEY, {})
    plots = _owner_root() / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    title = getattr(getattr(figure, "layout", None), "title", None)
    text = getattr(title, "text", None) or page
    stem = f"{_safe(page, 'view')}-{_safe(str(text), 'plot')[:60]}-{stamp}"
    html = plots / f"{stem}.html"
    spec = plots / f"{stem}.json"
    figure.write_html(str(html), include_plotlyjs="cdn", full_html=True)
    spec.write_text(figure.to_json())
    row = {"html": html.name, "json": spec.name, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "page": page, "context": context}
    (plots / f"{stem}.meta.json").write_text(json.dumps(row, indent=2))
    return row


def plot_save_button(figure, page: str) -> None:
    """A low-friction export that keeps an interactive Plotly file on disk."""
    try:
        token = uuid.uuid5(uuid.NAMESPACE_URL, figure.to_json()).hex[:12]
    except Exception:  # pragma: no cover - only guards unusual figure objects
        token = uuid.uuid4().hex[:12]
    if st.button("Save interactive plot", key=f"workspace_plot_save_{token}"):
        try:
            row = save_plot(figure, page)
        except Exception as exc:  # e.g. read-only managed deployment disk
            st.error(f"Could not save plot: {exc}")
        else:
            st.success(f"Saved `{row['html']}` to this workspace.")
