#!/bin/bash

for name in auth user post cmt
do
   minikube kubectl -- apply -f "k8s-$name.yaml"
   echo "Restarted deployment: $name"
done
