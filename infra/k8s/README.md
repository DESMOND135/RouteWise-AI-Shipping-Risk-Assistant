# Future AWS EKS Kubernetes Manifests (Prepared — Not Deployed)

> **Status:** Prepared for future AWS EKS deployment and architecture interviews. **Not deployed to AWS** ($0 cloud spend). The live application continues running on Streamlit Community Cloud, Render Free, and Neon PostgreSQL Free.

## Included Manifests

- [`deployment.yaml`](deployment.yaml) — `Namespace`, `Deployment` (FastAPI `routewise-api` + Streamlit `routewise-ui`), immutable ECR image tag placeholders (`<GIT_SHA>`), CPU/memory `requests` and `limits`, `readinessProbe`/`livenessProbe` (`/health`, `/_stcore/health`), zero-downtime `RollingUpdate` (`maxSurge: 1`, `maxUnavailable: 0`), and internal `ClusterIP` services.
- [`hpa-ingress.yaml`](hpa-ingress.yaml) — `HorizontalPodAutoscaler` (`2..6` replicas on 70% CPU / 75% memory), `PodDisruptionBudget` (`minAvailable: 1`), and AWS Load Balancer Controller `Ingress` (ALB routing `/api` and `/health` to FastAPI and `/` to Streamlit).

## Rolling Update and Rollback Commands (When Deployed to EKS)

```bash
# Deploy a versioned image tag (Git SHA from CI)
kubectl set image deployment/routewise-api api=<ECR_REGISTRY>/routewise-prod-api:<GIT_SHA> -n routewise
kubectl rollout status deployment/routewise-api -n routewise

# Roll back immediately if health checks or SLOs degrade
kubectl rollout undo deployment/routewise-api -n routewise
kubectl rollout status deployment/routewise-api -n routewise
```
