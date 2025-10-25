#!/bin/bash

# Check if the number of replicas is provided
if [ $# -ne 1 ]; then
    echo "Usage: $0 <number_of_replicas>"
    echo "Example: $0 3"
    exit 1
fi

# Get the number of replicas
REPLICAS=$1

# Validate input is a positive integer
if ! [[ "$REPLICAS" =~ ^[0-9]+$ ]]; then
    echo "Error: Replicas must be a positive integer"
    exit 1
fi

# Array of services to scale
SERVICES=("auth" "user" "post" "cmt")

# Directory containing Kubernetes YAML files
DIR="$(dirname "$0")"

echo "Scaling all microservices to $REPLICAS replicas..."

for service in "${SERVICES[@]}"
do
    YAML_FILE="$DIR/k8s-$service.yaml"
    
    # Check if file exists
    if [ ! -f "$YAML_FILE" ]; then
        echo "Error: File $YAML_FILE not found"
        continue
    fi
    
    # Create backup of the file
    cp "$YAML_FILE" "$YAML_FILE.bak"
    
    # Use sed to replace the replicas value
    # This finds the line "  replicas: X" after "spec:" and replaces X with the new value
    sed -i "s/^  replicas: [0-9][0-9]*/  replicas: $REPLICAS/" "$YAML_FILE"
    
    echo "Updated $service deployment to $REPLICAS replicas"
    
    # Apply the changes
    minikube kubectl -- apply -f "$YAML_FILE"
    
    echo "Applied changes to $service deployment"
done

echo "All microservices have been scaled to $REPLICAS replicas"

# Optional: Display the current state of deployments
echo -e "\nCurrent deployment status:"
minikube kubectl -- get deployments 