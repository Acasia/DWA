for trial in 0; do
    for d in cifar10; do
        for p in 0.9 0.995; do
            python3 main.py ${d} --datapath data/CIFAR -a resnet --layers 56 -C -g 0 -P --prune-freq 16 --prune-rate ${p} --prune-imp L2 \
            --epochs 200 --batch-size 128 --lr 0.1 --wd 5e-4 --nesterov --scheduler multistep --milestones 90 180 --gamma 0.1 \
            --alpha 20.0 --beta 25.0 --warmup_epoch 130 --target_epoch 160 --freeze_epoch 170 --DWA --exp resnet56_${d}_DWA_p${p}_trial${trial}
        done
    done
done
