#!/bin/bash
sudo kubectl logs $(sudo kubectl get pods -o name -n ricxapp | grep "llm-bd-xapp") -n ricxapp -f
