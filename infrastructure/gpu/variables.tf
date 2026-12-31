variable "aws_region" {
  type    = string
  default = "us-east-2"
}

variable "aws_account_id" {
  type = string
}

variable "subnet_id" {
  type = string
}

variable "gpu_ami_id" {
  type = string
}

variable "instance_type" {
  type    = string
  default = "g5.xlarge"
}

variable "root_volume_size" {
  type    = number
  default = 120
}