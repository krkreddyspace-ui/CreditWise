# Deploy CreditWise on Render

1. In [Render](https://dashboard.render.com/), choose **New → Blueprint**. Connect `krkreddyspace-ui/CreditWise`, select the **work** branch and use `render.yaml`.
2. Review the proposed web service and PostgreSQL database before applying. The blueprint requests free plans in Oregon. Free web services can sleep, and free databases expire. Check Render's expiry date and export or upgrade before it expires.
3. Apply the blueprint. Render supplies the internal database connection through `CREDITWISE_DATABASE_URL`. The Docker entrypoint downloads the pinned model archive, checks its SHA-256 digest and runs a sample prediction.
4. Open the assigned web service URL at `/health`. Verify `pipeline_ready` is true, `model_version` is `kaggle-2026`, and `is_demo_model` is false. The landing page is at `/` and the React application is at `/app/`.
5. Open `/app/#/monitoring` and log a sample assessment in a second tab. The count should increase automatically. Public visitors share these aggregate monitoring totals. A new deployment starts with an empty database.

## Operations

The model archive is pinned to a commit on the repository's `model-bundle` branch. For updates, package the approved model with `python -m src.package_bundle`, publish the archive, then update both the HTTPS download URL and checksum in `render.yaml`. Keep the database and raw CSV outside the archive.

PostgreSQL uses a direct connection for live notifications. Avoid transaction pooling for that connection. Set the database URL only through the hosting platform. Local runs without this variable use SQLite. The optional Streamlit analyst interface remains available through Docker Compose.
