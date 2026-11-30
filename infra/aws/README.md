# AWS deployment

This Terraform stack is a starting point for a single-region DermAI deployment. It provisions an HTTPS Application Load Balancer, ECR, ECS/Fargate, private PostgreSQL RDS, encrypted EFS uploads, Secrets Manager secrets, CloudWatch logs/alarms, and CPU autoscaling. It does not create a domain, certificate, external chat-provider key, or an AWS account.

## Before provisioning

Install Terraform 1.8 or newer, AWS CLI v2, and Docker. Configure an AWS profile with permissions to create the listed resources. Create an ACM certificate for the hostname you intend to use in the same region as this stack, and complete its DNS validation before applying Terraform.

The load balancer, database, EFS, logging, and networking incur AWS charges even while `desired_count` is zero. Review the Terraform plan and your account's cost estimate before applying. The database is deletion-protected by default.

Terraform state contains generated database, session-signing, and initial-admin secrets. Keep state encrypted and access-controlled; use an approved remote state backend with locking for shared or production work. Do not commit state, `.tfvars`, or plan files.

## Configure and create infrastructure

From this directory, copy the sample values and replace them with your domain, matching ACM certificate ARN, and administrator email:

```powershell
Copy-Item terraform.tfvars.example terraform.tfvars
```

Then initialize and review the proposed resources:

```powershell
terraform init
terraform fmt -check
terraform validate
terraform plan
```

The first apply leaves the ECS service at zero tasks so ECR can be created before the application image is pushed:

```powershell
terraform apply
terraform output -raw load_balancer_dns_name
terraform output -raw ecr_repository_url
```

Create a DNS alias for your hostname to the returned load balancer DNS name. The DNS record must match `base_url` and the ACM certificate.

## Build and start the application

Use a unique image tag because the ECR repository rejects tag replacement. The image build includes the repository checkpoints and installs CPU-only PyTorch inference:

```powershell
$region = "ap-south-1"
$repository = terraform output -raw ecr_repository_url
$tag = Get-Date -Format "yyyyMMddHHmmss"
$registry = $repository.Split("/")[0]
aws ecr get-login-password --region $region | docker login --username AWS --password-stdin $registry
docker build --build-arg WITH_TORCH=1 -f ../../backend/Dockerfile -t "${repository}:$tag" ../../
docker push "${repository}:$tag"
terraform apply -var="image_tag=$tag" -var="desired_count=1"
```

The first ECS task initializes the database and creates the configured administrator account. Retrieve its one-time initial password from Secrets Manager using the ARN printed by Terraform:

```powershell
$secretArn = terraform output -raw initial_admin_secret_arn
aws secretsmanager get-secret-value --region $region --secret-id $secretArn --query SecretString --output text
```

Sign in at `base_url`, change the initial administrator password, and set the native client's `EXPO_PUBLIC_API_URL` to `base_url/api`. The web UI is served by the same API host. Analysis requires a compatible checkpoint in the built image; this repository's Dockerfile copies `backend/models/` and the `WITH_TORCH=1` build argument installs inference dependencies.

For later releases, build and push a new unique tag, then apply Terraform with that `image_tag`. To scale beyond one task, set `desired_count` up to four; CPU-based autoscaling can then scale within the configured range.

## Optional chat provider

The app works with guided responses without an external provider. To enable AI-backed general app help, create a Secrets Manager secret containing the provider API key, then set `chat_api_base_url`, `chat_model`, and `chat_api_key_secret_arn` in `terraform.tfvars`. The assistant sends only the user's text message to the configured OpenAI-compatible endpoint; do not enter patient identifiers or images.

## Operations and teardown

Use CloudWatch Logs at `/ecs/dermai`, review the unhealthy-target and CPU alarms, and monitor RDS backups. The task security group accepts API traffic only from the load balancer; PostgreSQL accepts connections only from the tasks. Persistent uploads are mounted from encrypted EFS.

Teardown is intentionally guarded by RDS deletion protection. If the deployment is no longer needed, first back up required data and deliberately disable `database_deletion_protection`; Terraform will still create a final database snapshot when the instance is removed.
