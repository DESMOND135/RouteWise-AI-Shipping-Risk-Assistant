output "rds_endpoint" {
  value = aws_db_instance.postgres.endpoint
}

output "rds_master_secret_arn" {
  value = try(aws_db_instance.postgres.master_user_secret[0].secret_arn, "")
}

output "redis_primary_endpoint" {
  value = var.enable_elasticache_redis ? aws_elasticache_replication_group.redis[0].primary_endpoint_address : null
}
