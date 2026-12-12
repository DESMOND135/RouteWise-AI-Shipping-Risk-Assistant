variable "project_name" {
  description = "Short project identifier used as a resource naming prefix."
  type        = string
  default     = "routewise-ai"
}

variable "environment" {
  description = "Target deployment environment (e.g., dev, staging, prod)."
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be one of: dev, staging, prod."
  }
}

variable "aws_region" {
  description = "AWS region for the proposed deployment."
  type        = string
  default     = "us-east-1"
}

variable "vpc_cidr" {
  description = "Primary CIDR block for the RouteWise VPC."
  type        = string
  default     = "10.20.0.0/16"
}

variable "availability_zones" {
  description = "Two AWS availability zones for multi-AZ resilience."
  type        = list(string)
  default     = ["us-east-1a", "us-east-1b"]
}

variable "enable_nat_gateway" {
  description = "Provision a NAT Gateway so private EKS nodes can reach hosted APIs (Groq, LangSmith, ECR) securely."
  type        = bool
  default     = true
}

variable "eks_kubernetes_version" {
  description = "Amazon EKS Kubernetes control-plane version."
  type        = string
  default     = "1.31"
}

variable "eks_node_instance_types" {
  description = "EC2 instance types for the EKS managed node group."
  type        = list(string)
  default     = ["t3.medium"]
}

variable "eks_node_desired_size" {
  description = "Desired worker node count in the EKS managed node group."
  type        = number
  default     = 2
}

variable "eks_node_min_size" {
  description = "Minimum worker node count."
  type        = number
  default     = 1
}

variable "eks_node_max_size" {
  description = "Maximum worker node count."
  type        = number
  default     = 4
}

variable "rds_instance_class" {
  description = "Amazon RDS PostgreSQL 16 instance class."
  type        = string
  default     = "db.t4g.micro"
}

variable "rds_allocated_storage_gb" {
  description = "Initial encrypted gp3 storage size (GB) for PostgreSQL."
  type        = number
  default     = 20
}

variable "rds_multi_az" {
  description = "Enable Multi-AZ standby for PostgreSQL (recommended true for prod, false for dev cost control)."
  type        = bool
  default     = false
}

variable "enable_elasticache_redis" {
  description = "Provision managed Amazon ElastiCache Redis (set false if running Redis Stack with RediSearch inside EKS)."
  type        = bool
  default     = true
}

variable "redis_node_type" {
  description = "Amazon ElastiCache Redis node type."
  type        = string
  default     = "cache.t4g.micro"
}

variable "log_retention_days" {
  description = "CloudWatch Logs retention period in days."
  type        = number
  default     = 30
}
