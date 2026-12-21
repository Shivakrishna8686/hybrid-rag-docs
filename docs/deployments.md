# Deployments
Production deployments run automatically on pushes to main after CI passes.
Database migrations execute before traffic shifts to new containers.
If health checks at /healthz fail for 60 seconds, the platform rolls back to the previous image automatically.