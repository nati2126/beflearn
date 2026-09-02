#!/bin/bash
for s in 42 123 2024; do
  python run_resnet_study.py one HeteroFL $s
  python run_resnet_study.py one Random   $s
done
echo "BASELINES DONE"
