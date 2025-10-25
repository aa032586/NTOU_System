#!/bin/bash

for name in auth user post cmt
do
   minikube kubectl -- rollout restart deployment/$name
   echo "Restarted deployment: $name"
done
