output "ecr_repository_url" {
  description = "Push the image here before increasing desired_count above zero."
  value       = aws_ecr_repository.app.repository_url
}

output "load_balancer_dns_name" {
  description = "Create a DNS A/AAAA alias for base_url pointing at this ALB."
  value       = aws_lb.app.dns_name
}

output "app_url" {
  value = var.base_url
}

output "database_endpoint" {
  description = "Private PostgreSQL endpoint."
  value       = aws_db_instance.app.address
}

output "initial_admin_secret_arn" {
  description = "Use AWS Secrets Manager to retrieve the generated first-admin password, then change it after sign-in."
  value       = aws_secretsmanager_secret.initial_admin.arn
}
