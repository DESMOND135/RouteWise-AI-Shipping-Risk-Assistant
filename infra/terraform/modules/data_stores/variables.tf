variable "name_prefix" {
  type = string
}

variable "data_subnet_ids" {
  type = list(string)
}

variable "rds_security_group_id" {
  type = string
}

variable "redis_security_group_id" {
  type = string
}

variable "rds_instance_class" {
  type = string
}

variable "rds_allocated_storage_gb" {
  type = number
}

variable "rds_multi_az" {
  type = bool
}

variable "enable_elasticache_redis" {
  type = bool
}

variable "redis_node_type" {
  type = string
}
