output "vpc_id" {
  description = "ID of the VPC"
  value       = aws_vpc.main.id
}

output "subnet_id" {
  description = "ID of the public subnet"
  value       = aws_subnet.public.id
}

output "instance_id" {
  description = "EC2 instance ID"
  value       = aws_instance.inference.id
}

output "private_ip" {
  description = "Private IP address"
  value       = aws_instance.inference.private_ip
}

output "public_ip" {
  description = "Public IP address"
  value       = aws_instance.inference.public_ip
}

output "aws_region" {
  description = "AWS deployment region"
  value       = var.aws_region
}

output "ssm_connect_command" {
  description = "Command to connect through AWS Systems Manager"
  value       = "aws ssm start-session --target ${aws_instance.inference.id} --region ${var.aws_region} --profile ${var.aws_profile}"
}