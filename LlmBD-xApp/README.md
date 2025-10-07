# LM-BD-XAPP (LLM-based Blind DoS Detection xApp)

This repository contains the source code of **LM-BD-XAPP**, an xApp that leverages Large Language Models (LLMs) for **Layer-3 anomaly detection**, specifically targeting **Blind DoS (Denial-of-Service) attacks**. The detection logic can be easily extended to other types of network attacks.

This xApp is designed to run on the **Open Source Community (OSC) Near-Real-Time RIC Platform**, with the 5G Core, gNB, and UE components simulated via **OpenAirInterface (OAI)**.

---

## 🚀 Features

- Uses LLMs for blind DoS detection at Layer-3
- Runs as an xApp on the Near-RT RIC platform
- Compatible with simulated 5G networks (OAI)
- GPU-enabled for LLM inference

---

## 🧰 Prerequisites

Ensure the following tools are installed on your system: Step 1 will install these. 

- Kubernetes
- Kubernetes CNI plugins
- Docker
- Helm
- Python3 & pip
- NVIDIA GPU & driver (for LLM inference)

---

## 🛠️ How to Run

### Step 1: Deploy OSC's Near-RT RIC Platform

```bash
git clone https://gerrit.o-ran-sc.org/r/ric-plt/ric-dep
cd ric-dep/bin

# Install Kubernetes, Helm, Docker
sudo ./install_k8s_and_helm.sh

# Install ChartMuseum and add common RIC templates
sudo ./install_common_templates_to_helm.sh
```

Edit the recipe file:

File: ``RECIPE_EXAMPLE/example_recipe_latest_stable.yaml``

```yaml
extsvcplt:
  ricip: <YOUR_MACHINE_IP>
  auxip: <YOUR_MACHINE_IP>

e2mgr:
  mcc: "208"
  mnc: "99"
```

Then deploy the platform:

```bash
cd ric-dep/bin
sudo ./install -f ../RECIPE_EXAMPLE/example_recipe_latest_stable.yaml
```

### Step 2: Install xApp Onboarding CLI (dms_cli)
```bash
# Create a local Helm repository on a non-default port
docker run --rm -u 0 -it -d -p 8090:8080 \
  -e DEBUG=1 -e STORAGE=local \
  -e STORAGE_LOCAL_ROOTDIR=/charts \
  -v $(pwd)/charts:/charts \
  chartmuseum/chartmuseum:latest

# Set environment variable
export CHART_REPO_URL=http://0.0.0.0:8090

# Clone xApp onboarding tools
git clone https://gerrit.o-ran-sc.org/r/ric-plt/appmgr
cd appmgr/xapp_orchestrater/dev/xapp_onboarder

# Install pip if not present
sudo apt install python3-pip

# Uninstall existing xapp_onboarder (if any)
pip3 uninstall xapp_onboarder

# Install onboarding CLI
sudo pip3 install ./
sudo chmod 755 /usr/local/bin/dms_cli
```

### Step 3: Enable GPU Support (for LLM Inference)
```bash
# Install NVIDIA container toolkit
sudo apt-get install -y nvidia-container-toolkit

# Add NVIDIA Helm repo
sudo helm repo add nvidia https://helm.ngc.nvidia.com/nvidia
sudo helm repo update

# Install GPU operator
sudo helm install --wait --generate-name \
  -n gpu-operator --create-namespace \
  nvidia/gpu-operator
```

### Step 4: Build and Deploy the xApp

```bash
# Go to dir
cd LlmBD-xApp

# Build and push Docker image to local registry
sudo ./build.sh

# Deploy the xApp to the Near-RT RIC
./deploy.sh

# To undeploy
sudo ./undeploy.sh
```
