#!/bin/bash
python solve_and_run_v2.py admm 42   --arch vgg --run-only
python solve_and_run_v2.py admm 123  --arch vgg --run-only
python solve_and_run_v2.py admm 2024 --arch vgg --run-only
echo "VGG ADMM DONE"
