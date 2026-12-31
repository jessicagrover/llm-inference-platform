output "gpu_instance_id" {
  value = aws_instance.gpu.id
}

output "gpu_private_ip" {
  value = aws_instance.gpu.private_ip
}

output "gpu_instance_type" {
  value = aws_instance.gpu.instance_type
}