variable "aws_region" {
  description = "AWS region for the DermAI stack."
  type        = string
  default     = "ap-south-1"
}

variable "app_name" {
  description = "Short, lowercase stack name."
  type        = string
  default     = "dermai"
  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{2,18}$", var.app_name))
    error_message = "Use 3-19 lowercase letters, digits, and hyphens, starting with a letter."
  }
}

variable "base_url" {
  description = "Public HTTPS origin for the app; must match the ACM certificate and the DNS record you point to the ALB."
  type        = string
  validation {
    condition     = can(regex("^https://", var.base_url))
    error_message = "base_url must be an HTTPS URL such as https://dermai.example.com."
  }
}

variable "certificate_arn" {
  description = "ACM certificate ARN in the same region, covering base_url's hostname."
  type        = string
}

variable "initial_admin_email" {
  description = "Email address for the first administrator created by the app on startup."
  type        = string
  validation {
    condition     = can(regex("^[^@ ]+@[^@ ]+\\.[^@ ]+$", var.initial_admin_email))
    error_message = "Provide a valid administrator email address."
  }
}

variable "image_tag" {
  description = "Tag pushed to the ECR repository before setting desired_count above zero."
  type        = string
  default     = "latest"
}

variable "desired_count" {
  description = "ECS tasks to run. Keep at zero for the first Terraform apply, push the image, then apply with one or more tasks."
  type        = number
  default     = 0
  validation {
    condition     = var.desired_count >= 0 && var.desired_count <= 4
    error_message = "desired_count must be between 0 and 4."
  }
}

variable "task_cpu" {
  description = "Fargate CPU units. 2048 is 2 vCPU and supports the default memory size."
  type        = number
  default     = 2048
}

variable "task_memory" {
  description = "Fargate task memory in MiB. The ensemble needs headroom for CPU inference."
  type        = number
  default     = 8192
}

variable "database_instance_class" {
  description = "RDS PostgreSQL instance class. Choose a class appropriate for model metadata and expected traffic."
  type        = string
  default     = "db.t4g.medium"
}

variable "database_deletion_protection" {
  description = "Protect the database from accidental Terraform deletion."
  type        = bool
  default     = true
}

variable "chat_api_base_url" {
  description = "Optional OpenAI-compatible chat service base URL. Leave empty for guided answers."
  type        = string
  default     = ""
}

variable "chat_model" {
  description = "Optional model name for the chat provider. Leave empty for guided answers."
  type        = string
  default     = ""
}

variable "chat_api_key_secret_arn" {
  description = "Optional Secrets Manager ARN containing the chat provider API key."
  type        = string
  default     = ""
}
