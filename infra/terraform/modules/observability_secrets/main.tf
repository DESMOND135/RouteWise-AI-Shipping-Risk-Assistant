# ==============================================================================
# Secrets Manager Containers (NO Secret Values Stored in Terraform!) & CloudWatch
# ==============================================================================
# Secret values (e.g., GROQ_API_KEY, LANGSMITH_API_KEY, TAVILY_API_KEY,
# SHIPMENT_READONLY_DATABASE_URL) must be populated out-of-band via AWS CLI or
# Console after provisioning and mounted into EKS pods via External Secrets
# Operator or AWS Secrets Store CSI Driver.
# ==============================================================================

locals {
  secret_names = {
    llm_api_keys      = "${var.name_prefix}/llm-api-keys"
    langsmith_api_key = "${var.name_prefix}/langsmith-api-key"
    db_readonly_url   = "${var.name_prefix}/shipment-readonly-db-url"
  }
}

resource "aws_secretsmanager_secret" "this" {
  for_each                = local.secret_names
  name                    = each.value
  description             = "RouteWise AI secret container (${each.key}) — populate value out-of-band"
  recovery_window_in_days = 7
}

resource "aws_cloudwatch_log_group" "app" {
  name              = "/aws/eks/${var.eks_cluster_name}/routewise-app"
  retention_in_days = var.log_retention_days
}

resource "aws_cloudwatch_dashboard" "routewise" {
  dashboard_name = "${var.name_prefix}-overview"

  dashboard_body = jsonencode({
    widgets = [
      {
        type   = "text"
        x      = 0
        y      = 0
        width  = 24
        height = 3
        properties = {
          markdown = "# RouteWise AI — Production Telemetry Overview\nLogs shipped to `${aws_cloudwatch_log_group.app.name}`. Pair with Prometheus + Grafana (or Amazon Managed Grafana) for LangGraph latency histograms, semantic cache hit rate, and tool error rates."
        }
      },
      {
        type   = "log"
        x      = 0
        y      = 3
        width  = 24
        height = 8
        properties = {
          query  = "SOURCE '${aws_cloudwatch_log_group.app.name}' | fields @timestamp, level, event, tool_name, cache_status, latency_ms | sort @timestamp desc | limit 50"
          region = var.aws_region
          title  = "Recent RouteWise Structured Logs (PII-Scrubbed)"
        }
      }
    ]
  })
}
