# ==============================================================================
# Data Stores Module: Amazon RDS PostgreSQL 16 + Optional ElastiCache Redis
# ==============================================================================
# Security highlights:
# - Deployed strictly in isolated `data` subnets (`publicly_accessible = false`).
# - Storage encrypted at rest (`storage_encrypted = true`).
# - RDS master password managed automatically by AWS Secrets Manager
#   (`manage_master_user_password = true`) so zero DB passwords live in Terraform
#   variables or Terraform state!
# - Application should still create the dedicated read-only PostgreSQL role
#   (`routewise_readonly`, see `docker/postgres/init.sql`) for the Shipment Tool.
# ==============================================================================

resource "aws_db_subnet_group" "postgres" {
  name       = "${var.name_prefix}-pg-subnets"
  subnet_ids = var.data_subnet_ids
}

resource "aws_db_instance" "postgres" {
  identifier                  = "${var.name_prefix}-postgres"
  engine                      = "postgres"
  engine_version              = "16.4"
  instance_class              = var.rds_instance_class
  allocated_storage           = var.rds_allocated_storage_gb
  storage_type                = "gp3"
  storage_encrypted           = true
  db_name                     = "routewise"
  username                    = "routewise_admin"
  manage_master_user_password = true
  db_subnet_group_name        = aws_db_subnet_group.postgres.name
  vpc_security_group_ids      = [var.rds_security_group_id]
  multi_az                    = var.rds_multi_az
  publicly_accessible         = false
  backup_retention_period     = 7
  skip_final_snapshot         = true
  deletion_protection         = false
}

# Optional managed ElastiCache Redis for semantic cache.
# Note: Standard ElastiCache Redis OSS does not include the RediSearch module;
# RouteWise's SemanticCache automatically falls back to Redis Hash cosine search
# OR you can set `enable_elasticache_redis = false` and deploy Redis Stack
# (with RediSearch) as a StatefulSet in EKS.
resource "aws_elasticache_subnet_group" "redis" {
  count      = var.enable_elasticache_redis ? 1 : 0
  name       = "${var.name_prefix}-redis-subnets"
  subnet_ids = var.data_subnet_ids
}

resource "aws_elasticache_replication_group" "redis" {
  count = var.enable_elasticache_redis ? 1 : 0

  replication_group_id       = "${var.name_prefix}-redis"
  description                = "RouteWise semantic cache Redis cluster (encryption in transit and at rest)"
  engine                     = "redis"
  engine_version             = "7.1"
  node_type                  = var.redis_node_type
  num_cache_clusters         = 1
  port                       = 6379
  subnet_group_name          = aws_elasticache_subnet_group.redis[0].name
  security_group_ids         = [var.redis_security_group_id]
  at_rest_encryption_enabled = true
  transit_encryption_enabled = true
}
