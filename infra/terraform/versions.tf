terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.70"
    }
  }

  # Production remote state backend (uncomment and supply your own S3 bucket + DynamoDB lock table
  # before running `terraform init` against a real AWS account):
  # backend "s3" {
  #   bucket         = "replace-with-your-tfstate-bucket"
  #   key            = "routewise-ai/prod/terraform.tfstate"
  #   region         = "us-east-1"
  #   dynamodb_table = "replace-with-your-tflock-table"
  #   encrypt        = true
  # }
}
