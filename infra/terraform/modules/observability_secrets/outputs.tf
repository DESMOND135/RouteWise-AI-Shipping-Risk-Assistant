output "secret_arns" {
  value = { for k, s in aws_secretsmanager_secret.this : k => s.arn }
}

output "app_log_group_name" {
  value = aws_cloudwatch_log_group.app.name
}
