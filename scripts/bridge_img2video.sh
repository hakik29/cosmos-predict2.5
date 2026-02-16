#!/bin/bash
# Text-conditioned inferebce with Bridge format data

python examples/inference.py \
 -i assets/text_conditioned/bridge/0/0_chunk.json \
 -o outputs/image2world/0 \
 --inference-type=image2world

python examples/inference.py \
 -i assets/text_conditioned/bridge/1/1_chunk.json \
 -o outputs/image2world/1 \
 --inference-type=image2world

python examples/inference.py \
 -i assets/text_conditioned/bridge/3/3_chunk.json \
 -o outputs/image2world/3 \
 --inference-type=image2world

python examples/inference.py \
 -i assets/text_conditioned/bridge/6/6_chunk.json \
 -o outputs/image2world/6 \
 --inference-type=image2world

python examples/inference.py \
 -i assets/text_conditioned/bridge/11/11_chunk.json \
 -o outputs/image2world/11 \
 --inference-type=image2world

python examples/inference.py \
 -i assets/text_conditioned/bridge/12/12_chunk.json \
 -o outputs/image2world/12 \
 --inference-type=image2world
