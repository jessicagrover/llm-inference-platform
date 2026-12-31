variable "project_name" {
  description = "Name of the personal project"
  type        = string
  default     = "llm-inference-platform"
}

variable "aws_region" {
  description = "AWS deployment region"
  type        = string
  default     = "us-west-2"
}

variable "aws_profile" {
  description = "Personal AWS CLI profile"
  type        = string
  default     = "personal-llm"
}

variable "aws_account_id" {
  description = "Personal AWS account ID"
  type        = string

  validation {
    condition     = can(regex("^[0-9]{12}$", var.aws_account_id))
    error_message = "Enter your 12-digit personal AWS account ID."
  }
}

variable "vpc_cidr" {
  description = "IP address range for the VPC"
  type        = string
  default     = "10.0.0.0/16"
}

variable "subnet_cidr" {
  description = "IP address range for the public subnet"
  type        = string
  default     = "10.0.1.0/24"
}

variable "instance_type" {
  description = "EC2 CPU instance type"
  type        = string
  default     = "m7i-flex.large"
}

variable "volume_size" {
  description = "EC2 root disk size in GB"
  type        = number
  default     = 25
}