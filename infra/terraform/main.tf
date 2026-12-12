# ==============================================================================
# RouteWise AI — Proposed AWS Production Infrastructure (Terraform IaC)
# ==============================================================================
# NOTE: This configuration is provided for architecture study, review, and
# future deployment planning. NO AWS resources have been provisioned.
# ==============================================================================

locals {
  name_prefix = "${var.project_name}-${var.environment}"
}

module "network" {
  source = "./modules/network"

  name_prefix        = local.name_prefix
  vpc_cidr           = var.vpc_cidr
  availability_zones = var.availability_zones
  enable_nat_gateway = var.enable_nat_gateway
}

module "iam" {
  source = "./modules/iam"

  name_prefix          = local.name_prefix
  secrets_manager_arns = module.observability_secrets.secret_arns
}

module "ecr" {
  source = "./modules/ecr"

  name_prefix      = local.name_prefix
  repository_names = ["api", "ui"]
}

module "eks" {
  source = "./modules/eks"

  name_prefix            = local.name_prefix
  kubernetes_version     = var.eks_kubernetes_version
  cluster_role_arn       = module.iam.eks_cluster_role_arn
  node_role_arn          = module.iam.eks_node_role_arn
  private_subnet_ids     = module.network.private_subnet_ids
  cluster_security_group = module.network.eks_security_group_id
  node_instance_types    = var.eks_node_instance_types
  node_desired_size      = var.eks_node_desired_size
  node_min_size          = var.eks_node_min_size
  node_max_size          = var.eks_node_max_size
  depends_on             = [module.iam]
}

module "data_stores" {
  source = "./modules/data_stores"

  name_prefix              = local.name_prefix
  data_subnet_ids          = module.network.data_subnet_ids
  rds_security_group_id    = module.network.rds_security_group_id
  redis_security_group_id  = module.network.redis_security_group_id
  rds_instance_class       = var.rds_instance_class
  rds_allocated_storage_gb = var.rds_allocated_storage_gb
  rds_multi_az             = var.rds_multi_az
  enable_elasticache_redis = var.enable_elasticache_redis
  redis_node_type          = var.redis_node_type
}

module "observability_secrets" {
  source = "./modules/observability_secrets"

  name_prefix        = local.name_prefix
  aws_region         = var.aws_region
  log_retention_days = var.log_retention_days
  eks_cluster_name   = "${local.name_prefix}-eks"
}
