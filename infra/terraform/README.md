# RouteWise AI — Proposed AWS Production Infrastructure (Terraform)

> **DEPLOYMENT STATUS:** **NOT DEPLOYED.** No AWS account has been touched, no cloud resources have been created, and no charges have been incurred. This Terraform codebase is provided as production-oriented Infrastructure-as-Code (IaC) for architecture design, study, and technical interview walkthroughs.

---

## Architecture & Module Breakdown

| Module | Directory | Resources Modeled |
| :--- | :--- | :--- |
| **Network** | `modules/network/` | VPC (`10.20.0.0/16`), 2 AZs, 3 subnet tiers (`public` for ALB/NAT, `private` for EKS workers, isolated `data` for RDS/Redis), Internet Gateway, optional NAT Gateway, route tables, and least-privilege security groups (`ALB -> EKS -> RDS/Redis`). |
| **IAM** | `modules/iam/` | EKS control-plane role, EKS worker node role (`AmazonEKSWorkerNodePolicy`, `AmazonEKS_CNI_Policy`, `AmazonEC2ContainerRegistryReadOnly`), and least-privilege app runtime policy scoped to RouteWise Secrets Manager ARNs + CloudWatch Logs (intended for IRSA). |
| **ECR** | `modules/ecr/` | Two immutable, AES-256 encrypted, scan-on-push Amazon ECR repositories (`routewise-ai-<env>-api` and `routewise-ai-<env>-ui`) with lifecycle cleanup retaining the latest 10 images. |
| **EKS** | `modules/eks/` | Amazon EKS cluster (`1.31`) with control-plane audit/API logs enabled + managed worker node group in private subnets. |
| **Data Stores** | `modules/data_stores/` | Encrypted Amazon RDS PostgreSQL 16 in isolated data subnets (`publicly_accessible = false`, AWS-managed Secrets Manager master password via `manage_master_user_password = true`) + optional encrypted Amazon ElastiCache Redis 7.1 (`enable_elasticache_redis`). |
| **Observability & Secrets** | `modules/observability_secrets/` | AWS Secrets Manager secret containers (zero secret values stored in Terraform!), CloudWatch Log Group, and CloudWatch Dashboard querying structured JSON logs. |

### Vector Store & Redis Stack Notes for EKS
- **Weaviate:** Recommended as a StatefulSet via the official Weaviate Helm chart inside EKS private subnets (or Weaviate Cloud) so embeddings and hybrid BM25+vector indexes stay close to the API pods.
- **Redis Semantic Cache Options:**
  - `enable_elasticache_redis = true` provisions managed Amazon ElastiCache Redis (RouteWise's `SemanticCache` automatically uses Redis Hash cosine similarity when RediSearch is not present).
  - `enable_elasticache_redis = false` lets you deploy `redis/redis-stack-server` (with native RediSearch vector KNN) as an EKS StatefulSet instead.
- **Grafana / Prometheus:** In production, deploy `kube-prometheus-stack` (or Amazon Managed Prometheus + Amazon Managed Grafana) alongside CloudWatch Logs to visualize LangGraph latency percentiles, tool error rates, and semantic cache hit ratios.

---

## Prerequisites (If Deploying in the Future)
1. An AWS account with IAM permissions for VPC, IAM, ECR, EKS, RDS, ElastiCache, Secrets Manager, and CloudWatch.
2. Terraform `>= 1.6.0` and AWS CLI v2 configured (`aws sts get-caller-identity`).
3. Remote state S3 bucket + DynamoDB lock table (see commented `backend "s3"` block in `versions.tf`).
4. Copy `terraform.tfvars.example` to `terraform.tfvars` (gitignored) and populate secret values out-of-band in AWS Secrets Manager after `apply`.

---

## Rough Estimated Monthly AWS Cost (US East `us-east-1`, Dev Baseline)

> Estimates are approximate on-demand prices and vary by region, data transfer, and usage. **Nothing is currently deployed (\$0 actual spend).**

| Component | Dev Example Sizing | Approx. Monthly Cost (USD) |
| :--- | :--- | :--- |
| Amazon EKS Control Plane | 1 cluster | ~\$73 / mo |
| EKS Worker Nodes | 2 × `t3.medium` (24/7) | ~\$60 / mo |
| NAT Gateway (1 AZ) | 1 gateway + light traffic | ~\$33–\$40 / mo |
| Amazon RDS PostgreSQL 16 | 1 × `db.t4g.micro`, 20 GB gp3, Single-AZ | ~\$14–\$18 / mo |
| Amazon ElastiCache Redis | 1 × `cache.t4g.micro` | ~\$12–\$15 / mo |
| ECR + Secrets Manager + CloudWatch | Baseline low-volume traffic | ~\$5–\$10 / mo |
| **Estimated Total (24/7 Dev)** | | **~\$200–\$220 / month** |

*Cost-saving alternative:* For a lower-cost small deployment (~$45–$75/mo), replace EKS + NAT Gateway with **AWS App Runner / ECS Fargate** in public subnets with a managed RDS `db.t4g.micro` and optional free-tier external LLM APIs.

---

## Local Validation vs. AWS Verification

**What CAN be validated locally & in CI (zero AWS credentials, \$0):**
```bash
cd infra/terraform
terraform fmt -check -recursive
terraform init -backend=false
terraform validate
```
These verify HCL formatting, module wiring, variable types, provider schemas, and resource syntax offline.

**What requires real AWS credentials / deployment to verify (NOT executed):**
- `terraform plan` (queries live AWS account quotas, AZ mappings, IAM permissions, and existing state)
- `terraform apply` (provisions actual billable AWS resources)
- End-to-end EKS pod scheduling, ALB Ingress TLS, IRSA Secrets Manager injection, and RDS `routewise_readonly` role initialization.
