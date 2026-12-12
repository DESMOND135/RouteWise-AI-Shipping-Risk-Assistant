output "vpc_id" {
  description = "ID of the proposed RouteWise VPC."
  value       = module.network.vpc_id
}

output "private_subnet_ids" {
  description = "Private application subnet IDs hosting EKS nodes."
  value       = module.network.private_subnet_ids
}

output "data_subnet_ids" {
  description = "Isolated data subnet IDs hosting RDS PostgreSQL and ElastiCache Redis."
  value       = module.network.data_subnet_ids
}

output "ecr_repository_urls" {
  description = "Amazon ECR image repository URLs for RouteWise API and UI containers."
  value       = module.ecr.repository_urls
}

output "eks_cluster_name" {
  description = "Amazon EKS cluster name."
  value       = module.eks.cluster_name
}

output "eks_cluster_endpoint" {
  description = "Amazon EKS API server endpoint."
  value       = module.eks.cluster_endpoint
}

output "rds_endpoint" {
  description = "Private Amazon RDS PostgreSQL endpoint (populated upon deployment)."
  value       = module.data_stores.rds_endpoint
}

output "redis_primary_endpoint" {
  description = "Private Amazon ElastiCache Redis endpoint (null if disabled in favor of in-cluster Redis Stack)."
  value       = module.data_stores.redis_primary_endpoint
}

output "secrets_manager_arns" {
  description = "AWS Secrets Manager secret container ARNs (populate values out-of-band; never commit secrets)."
  value       = module.observability_secrets.secret_arns
}

output "cloudwatch_log_group_name" {
  description = "CloudWatch log group name for RouteWise FastAPI & LangGraph structured JSON logs."
  value       = module.observability_secrets.app_log_group_name
}
