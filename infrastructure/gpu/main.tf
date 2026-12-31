terraform {
  required_version = ">= 1.5.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region              = var.aws_region
  allowed_account_ids = [var.aws_account_id]
}

data "aws_subnet" "existing" {
  id = var.subnet_id
}

# GPU security group: no inbound internet access
resource "aws_security_group" "gpu" {
  name_prefix = "llm-gpu-"
  description = "GPU inference experiment"
  vpc_id      = data.aws_subnet.existing.vpc_id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name    = "llm-gpu-security-group"
    Project = "llm-inference-platform"
  }
}

# IAM role for AWS Systems Manager
resource "aws_iam_role" "gpu" {
  name = "llm-gpu-ssm-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"

    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"

      Principal = {
        Service = "ec2.amazonaws.com"
      }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "ssm" {
  role = aws_iam_role.gpu.name

  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "gpu" {
  name = "llm-gpu-instance-profile"
  role = aws_iam_role.gpu.name
}

# NVIDIA GPU instance
resource "aws_instance" "gpu" {
  ami           = var.gpu_ami_id
  instance_type = var.instance_type
  subnet_id     = var.subnet_id

  associate_public_ip_address = true

  vpc_security_group_ids = [
    aws_security_group.gpu.id
  ]

  iam_instance_profile = aws_iam_instance_profile.gpu.name

  root_block_device {
    volume_size           = var.root_volume_size
    volume_type           = "gp3"
    encrypted             = true
    delete_on_termination = true
  }

  metadata_options {
    http_endpoint = "enabled"
    http_tokens   = "required"
  }

  depends_on = [
    aws_iam_role_policy_attachment.ssm
  ]

  tags = {
    Name        = "llm-gpu-inference"
    Project     = "llm-inference-platform"
    Environment = "experiment"
  }
}