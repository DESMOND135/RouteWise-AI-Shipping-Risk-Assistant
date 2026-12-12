variable "name_prefix" {
  type = string
}

variable "secrets_manager_arns" {
  type = map(string)
}
