#!/bin/sh
timnow=$(date +"%Y-%m-%d_%H-%M-%S")
filename="./history/$timnow"
mkdir $filename
cp *.py $filename
mv *.log ./history/
touch "$timnow.log"
for flod in $(seq 1 5)
do
    echo flod$flod
    mkdir $filename/$flod
    python3 main.py --timnow $timnow
    mkdir $filename/$flod
    mv *.npy *.csv $filename/$flod
    mv ./result $filename/$flod
    cp -r ./pysave $filename/$flod/
done